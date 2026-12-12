package flow

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

const (
	OK      = 0
	REFUSED = 2
)

var slugRunRe = regexp.MustCompile(`[^a-z0-9]+`)

// Refusal is the CLI's exit-2 error: line 1 of stderr is Code, optional line 2
// is Hint.
type Refusal struct {
	Code string
	Hint string
}

func (r *Refusal) Error() string { return r.Code }

// Refuse builds a refusal error with an optional hint.
func Refuse(code string, hint ...string) *Refusal {
	r := &Refusal{Code: code}
	if len(hint) > 0 {
		r.Hint = hint[0]
	}
	return r
}

func asRefusal(err error) (*Refusal, bool) {
	var r *Refusal
	if errors.As(err, &r) {
		return r, true
	}
	return nil, false
}

// HubRejected mirrors the Python HubRejected: a real HTTP response that was not
// acknowledged.
type HubRejected struct {
	Status int
	Detail string
}

func (h *HubRejected) Error() string {
	if h.Detail != "" {
		return fmt.Sprintf("%d %s", h.Status, h.Detail)
	}
	return strconv.Itoa(h.Status)
}

// RunResult is the captured outcome of an external command.
type RunResult struct {
	Stdout string
	Stderr string
	Code   int
}

// Env carries every external dependency of the flow package so tests can run in
// t.TempDir() with zero host mutations.
type Env struct {
	LookupEnv     func(string) string
	Run           func(argv []string, cwd string) RunResult
	RunWithEnv    func(argv []string, cwd string, extraEnv []string, stdin []byte) RunResult
	Post          func(url string, payload any) (int, map[string]any, error)
	Get           func(url string) (int, map[string]any, error)
	Now           func() time.Time
	Sleep         func(time.Duration)
	Stdout        io.Writer
	Stderr        io.Writer
	Cwd           func() (string, error)
	UserHome      string
	JaxosHome     string
	AllowlistRoot string
	DBPath        string
	APIBaseURL    string
	EventsURL     string
	CallbacksRoot string
	AgySocketPath string
	RepoRoot      string
	ReadSettings  func() (core.GeneralSettings, error)
	Which         func(string) string
	Executable    func() (string, error)
	LookPath      func(string) (string, error)

	WaitPoll   time.Duration
	CancelWait time.Duration
	CancelPoll time.Duration

	// Jev integration (diagnosis/tally). Empty JevURL uses the production endpoint;
	// tests point it at an httptest server.
	JevURL      string
	JevChoice   func(window, base string) string
	ScoreChunks func(chunks []string) map[int]float64
	NoulBatch   func(newIDs []string, newFindings map[string]string, prevIDs []string, prevFindings map[string]string) (map[string]float64, error)

	// Worker knobs, configurable in tests.
	WorkerLockRetry   time.Duration
	WorkerLockBackoff time.Duration
	SignalGrace       time.Duration
	NewRunID          func() string
	ChildPIDWrite     func(path string, pid int) error
	BeforeLogFinalize func()
}

func envOr(lookup func(string) string, key, fallback string) string {
	if lookup != nil {
		if v := lookup(key); v != "" {
			return v
		}
	}
	return fallback
}

// DefaultEnv builds the production environment. Tests copy and override fields.
func DefaultEnv() *Env {
	lookup := func(key string) string { return os.Getenv(key) }
	userHome, _ := os.UserHomeDir()
	jaxosHome := core.JaxosHome("", lookup("JAXOS_HOME"), userHome)
	apiBase := envOr(lookup, "JAXOS_API_URL", "http://127.0.0.1:"+envOr(lookup, "PORT", "3100"))
	events := envOr(lookup, "JAXFLOW_EVENTS_URL", apiBase+"/api/workflow/events")
	e := &Env{
		LookupEnv:     lookup,
		Run:           defaultRun,
		RunWithEnv:    defaultRunWithEnv,
		Post:          defaultPost,
		Get:           defaultGet,
		Now:           time.Now,
		Sleep:         time.Sleep,
		Stdout:        os.Stdout,
		Stderr:        os.Stderr,
		Cwd:           os.Getwd,
		UserHome:      userHome,
		JaxosHome:     jaxosHome,
		DBPath:        filepath.Join(jaxosHome, "jaxos.db"),
		APIBaseURL:    apiBase,
		EventsURL:     events,
		CallbacksRoot: filepath.Join(jaxosHome, "callbacks"),
		ReadSettings:  func() (core.GeneralSettings, error) { return core.ReadGeneralSettings(jaxosHome, userHome) },
		Which:         func(name string) string { p, _ := exec.LookPath(name); return p },
		Executable:    os.Executable,
		LookPath:      exec.LookPath,
		WaitPoll:      time.Second,
		CancelWait:    15 * time.Second,
		CancelPoll:    time.Second,
	}
	settings, err := e.ReadSettings()
	if err == nil && settings.ReposRoot != "" {
		e.AllowlistRoot = settings.ReposRoot
	} else {
		e.AllowlistRoot = filepath.Join(userHome, "repos")
	}
	if root := detectRepoRoot(e); root != "" {
		e.RepoRoot = root
	}
	return e
}

func detectRepoRoot(e *Env) string {
	exe, err := e.Executable()
	if err != nil || exe == "" {
		return ""
	}
	if resolved, err := filepath.EvalSymlinks(exe); err == nil {
		exe = resolved
	}
	dir := filepath.Dir(exe)
	if filepath.Base(dir) == "bin" {
		return filepath.Dir(dir)
	}
	return dir
}

// agySocketPath resolves the private agy callback socket for this environment.
func (e *Env) agySocketPath() string {
	if e.AgySocketPath != "" {
		return e.AgySocketPath
	}
	return filepath.Join(e.JaxosHome, workflow.AgySocketName)
}

func (e *Env) get(key string) string {
	if e.LookupEnv == nil {
		return ""
	}
	return e.LookupEnv(key)
}

func (e *Env) run(argv []string, cwd string) RunResult {
	if e.Run == nil {
		return RunResult{Code: -1}
	}
	return e.Run(argv, cwd)
}

func (e *Env) runWithEnv(argv []string, cwd string, extraEnv []string, stdin []byte) RunResult {
	if e.RunWithEnv != nil {
		return e.RunWithEnv(argv, cwd, extraEnv, stdin)
	}
	return defaultRunWithEnv(argv, cwd, extraEnv, stdin)
}

func (e *Env) now() time.Time {
	if e.Now == nil {
		return time.Now()
	}
	return e.Now()
}

func (e *Env) printLine(format string, args ...any) {
	if e.Stdout == nil {
		return
	}
	_, _ = fmt.Fprintf(e.Stdout, format, args...)
}

func (e *Env) printErr(format string, args ...any) {
	if e.Stderr == nil {
		return
	}
	_, _ = fmt.Fprintf(e.Stderr, format, args...)
}

func filterEnvPrefix(environ []string, prefix string) []string {
	out := make([]string, 0, len(environ))
	for _, entry := range environ {
		key := entry
		if idx := strings.IndexByte(entry, '='); idx >= 0 {
			key = entry[:idx]
		}
		if strings.HasPrefix(key, prefix) {
			continue
		}
		out = append(out, entry)
	}
	return out
}

func defaultRun(argv []string, cwd string) RunResult {
	if len(argv) == 0 {
		return RunResult{Code: -1}
	}
	cmd := exec.Command(argv[0], argv[1:]...)
	if cwd != "" {
		cmd.Dir = cwd
	}
	cmd.Env = filterEnvPrefix(os.Environ(), "ANTIGRAVITY_")
	var out, errb bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &errb
	err := cmd.Run()
	code := 0
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			code = exitErr.ExitCode()
		} else {
			code = -1
		}
	}
	return RunResult{Stdout: out.String(), Stderr: errb.String(), Code: code}
}

func defaultRunWithEnv(argv []string, cwd string, extraEnv []string, stdin []byte) RunResult {
	if len(argv) == 0 {
		return RunResult{Code: -1, Stderr: "empty command"}
	}
	cmd := exec.Command(argv[0], argv[1:]...)
	if cwd != "" {
		cmd.Dir = cwd
	}
	cmd.Env = append(filterEnvPrefix(os.Environ(), "ANTIGRAVITY_"), extraEnv...)
	if stdin != nil {
		cmd.Stdin = bytes.NewReader(stdin)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	code := 0
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			code = exitErr.ExitCode()
		} else {
			code = -1
			if stderr.Len() == 0 {
				stderr.WriteString(err.Error())
			}
		}
	}
	return RunResult{Stdout: stdout.String(), Stderr: stderr.String(), Code: code}
}

func bound(s string, limit int) string {
	r := []rune(s)
	if len(r) <= limit {
		return s
	}
	return string(r[:limit])
}

// --- caller detection -------------------------------------------------------

// ResolveCaller mirrors resolve_caller: --from wins, else exactly one detected
// harness, else caller-unknown.
// RequireCallerSession returns the caller's session id, refusing a missing or
// (for agy) non-UUID value before anything else happens.
// CheckHubCaps refuses any over-cap string field using UTF-16 code units.
// SlugifyProject mirrors slugify_project (cap 40 so session names stay <= 80).
func SlugifyProject(basename string) string {
	collapsed := strings.Trim(slugRunRe.ReplaceAllString(strings.ToLower(basename), "-"), "-")
	if len(collapsed) > 40 {
		collapsed = strings.TrimRight(collapsed[:40], "-")
	}
	if collapsed == "" {
		return "repo"
	}
	return collapsed
}

// SessionName mirrors jaxflow_run._alloc_run's `jax-<project>-<role>-<run_id>`.
func SessionName(project, role, runID string) string {
	return "jax-" + project + "-" + role + "-" + runID
}

// FormatCallbackLine is the ONE [JAXFLOW] line formatter shared by wait and the
// worker's callback.
func FormatCallbackLine(kind, runID, outcome string, stage, diagnostic, contractStatus, reportPath *string, ledgerPending bool, fallback string) string {
	line := fmt.Sprintf("[JAXFLOW] %s %s finished — %s", kind, runID, outcome)
	if stage != nil {
		diagnosticText := ""
		if diagnostic != nil {
			diagnosticText = *diagnostic
		}
		line += " · " + *stage + " — " + diagnosticText
	}
	if contractStatus != nil && (*contractStatus == "missing" || *contractStatus == "invalid") {
		line += " [report " + *contractStatus + "]"
	}
	if reportPath != nil {
		line += " — " + *reportPath
	} else {
		line += " — no report"
	}
	if ledgerPending {
		line += " · ledger pending"
	}
	if fallback != "" {
		line += " (fallback: " + fallback + ")"
	}
	return line
}

// --- path safety ------------------------------------------------------------

// ResolveLoose mimics pathlib.Path.resolve(strict=False): resolve every existing
// symlink and keep the missing remainder appended.
