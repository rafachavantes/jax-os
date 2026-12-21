package flow

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

func testEnv(t *testing.T) (*Env, *bytes.Buffer, *bytes.Buffer) {
	t.Helper()
	root := t.TempDir()
	var out, errb bytes.Buffer
	e := &Env{
		LookupEnv: func(string) string { return "" },
		Run: func(argv []string, cwd string) RunResult {
			if len(argv) > 0 && argv[0] == "tmux" {
				t.Errorf("unexpected host tmux call in testEnv: %v", argv)
				return RunResult{Code: 1, Stderr: "blocked host tmux call in testEnv"}
			}
			return defaultRun(argv, cwd)
		},
		Now:           func() time.Time { return time.Date(2026, 12, 4, 12, 0, 0, 0, time.FixedZone("-03", -3*3600)) },
		Sleep:         func(time.Duration) {},
		Stdout:        &out,
		Stderr:        &errb,
		UserHome:      root,
		JaxosHome:     filepath.Join(root, ".jax-os"),
		AllowlistRoot: root,
		DBPath:        filepath.Join(root, ".jax-os", "jaxos.db"),
		APIBaseURL:    "http://127.0.0.1:3100",
		EventsURL:     "http://127.0.0.1:3100/api/workflow/events",
		CallbacksRoot: filepath.Join(root, ".jax-os", "callbacks"),
		ReadSettings: func() (core.GeneralSettings, error) {
			return core.GeneralSettings{ReposRoot: root}, nil
		},
		Which:      func(string) string { return "" },
		WaitPoll:   time.Millisecond,
		CancelWait: 20 * time.Millisecond,
		CancelPoll: time.Millisecond,
	}
	return e, &out, &errb
}

func TestResolveCallerDetection(t *testing.T) {
	cases := []struct {
		name string
		env  map[string]string
		from string
		want string
		code string
	}{
		{"flag wins", map[string]string{"CLAUDECODE": "1"}, "codex", "codex", ""},
		{"claude", map[string]string{"CLAUDECODE": "1"}, "", "claude", ""},
		{"codex", map[string]string{"CODEX_THREAD_ID": "x"}, "", "codex", ""},
		{"agy agent", map[string]string{"ANTIGRAVITY_AGENT": "1"}, "", "agy", ""},
		{"ambiguous", map[string]string{"CLAUDECODE": "1", "CODEX_THREAD_ID": "x"}, "", "", "caller-unknown"},
		{"none", map[string]string{}, "", "", "caller-unknown"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ResolveCaller(func(k string) string { return tc.env[k] }, tc.from)
			if tc.code != "" {
				r, ok := asRefusal(err)
				if !ok || r.Code != tc.code {
					t.Fatalf("err = %v, want refusal %q", err, tc.code)
				}
				return
			}
			if err != nil || got != tc.want {
				t.Fatalf("got %q, %v; want %q", got, err, tc.want)
			}
		})
	}
}

func TestRequireCallerSession(t *testing.T) {
	if _, err := RequireCallerSession(func(string) string { return "" }, "claude"); err == nil {
		t.Fatal("missing session accepted")
	} else if r, _ := asRefusal(err); r.Code != "caller-session-missing" {
		t.Fatalf("code = %s", r.Code)
	}
	if _, err := RequireCallerSession(func(k string) string {
		if k == "ANTIGRAVITY_CONVERSATION_ID" {
			return "not-a-uuid"
		}
		return ""
	}, "agy"); err == nil {
		t.Fatal("invalid agy uuid accepted")
	} else if r, _ := asRefusal(err); r.Code != "caller-session-invalid" {
		t.Fatalf("code = %s", r.Code)
	}
	valid := "00000000-0000-4000-8000-000000000001"
	got, err := RequireCallerSession(func(k string) string {
		if k == "ANTIGRAVITY_CONVERSATION_ID" {
			return valid
		}
		return ""
	}, "agy")
	if err != nil || got != valid {
		t.Fatalf("got %q, %v", got, err)
	}
}

func TestCheckHubCaps(t *testing.T) {
	err := CheckHubCaps(map[string]any{"verify": strings.Repeat("x", 501)})
	r, ok := asRefusal(err)
	if !ok || r.Code != "verify-too-long (501 > 500)" || !strings.Contains(r.Hint, "package.json") {
		t.Fatalf("err = %#v", err)
	}
	if _, ok := asRefusal(CheckHubCaps(map[string]any{"verify": "ok"})); ok {
		t.Fatal("under-cap refused")
	}
	// UTF-16: each emoji is two code units.
	emoji := strings.Repeat("🦊", 251)
	if _, ok := asRefusal(CheckHubCaps(map[string]any{"verify": emoji})); !ok {
		t.Fatal("utf-16 cap not enforced")
	}
}

func TestSlugifyProject(t *testing.T) {
	cases := map[string]string{
		"My Repo!!":             "my-repo",
		"---":                   "repo",
		strings.Repeat("a", 50): strings.Repeat("a", 40),
	}
	for in, want := range cases {
		if got := SlugifyProject(in); got != want {
			t.Fatalf("SlugifyProject(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestSessionNameAndCallbackLine(t *testing.T) {
	if SessionName("p", "builder", "abc") != "jax-p-builder-abc" {
		t.Fatal("session name")
	}
	stage := "verify"
	diag := "boom"
	status := "missing"
	report := "/r/x.md"
	line := FormatCallbackLine("build", "abc", "failure", &stage, &diag, &status, &report, true)
	want := "[JAXFLOW] build abc finished — failure · verify — boom [report missing] — /r/x.md · ledger pending"
	if line != want {
		t.Fatalf("line = %q", line)
	}
	if strings.Contains(line, "(fallback") {
		t.Fatalf("line must not print fallback suffix: %q", line)
	}
}

func writeStatus(t *testing.T, dir, body string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, ".jax-os"), 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, ".jax-os", "status.md")
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestUpdateStatusMDPreservesUnmanagedAndReplacesNow(t *testing.T) {
	e, out, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	path := writeStatus(t, repo, "---\r\nproject: Card\r\nstage: spec\r\nflag: hot\r\nupdated: 2026-12-01T10:00:00-03:00\r\n---\r\n\r\n## Now\r\nold text\r\nwith two lines\r\n\r\n## Later\r\nkeep me\r\n")
	UpdateStatusMD(e, StatusManifest{
		Repo: repo, Kind: "build", Runtime: "claude", Branch: "feat/x",
		DispatchStart: time.Date(2026, 12, 1, 11, 0, 0, 0, time.FixedZone("-03", -3*3600)),
		WorkerSummary: "new summary",
	})
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	got := string(data)
	for _, want := range []string{
		"project: Card\r\n", "flag: hot\r\n", "stage: build\r\n", "builder: claude\r\n",
		"branch: feat/x\r\n", "updated: 2026-12-04T12:00:00-03:00\r\n",
		"## Now\r\nnew summary\r\n", "## Later\r\nkeep me\r\n",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("missing %q in:\n%q", want, got)
		}
	}
	if strings.Contains(strings.ReplaceAll(got, "\r\n", ""), "\n") {
		t.Fatalf("CRLF status.md contains bare LF:\n%q", got)
	}
	if strings.Contains(got, "old text") {
		t.Fatal("old Now not replaced")
	}
	if out.String() != "" {
		t.Fatalf("unexpected output: %q", out.String())
	}

	// Also verify appending a missing ## Now section to a CRLF file introduces zero bare LF.
	repoNoNow := filepath.Join(e.AllowlistRoot, "repo-no-now")
	pathNoNow := writeStatus(t, repoNoNow, "---\r\nproject: Card\r\nstage: spec\r\nupdated: 2026-12-01T10:00:00-03:00\r\n---\r\n\r\n## Later\r\nkeep me\r\n")
	UpdateStatusMD(e, StatusManifest{
		Repo: repoNoNow, Kind: "build", Runtime: "claude", Branch: "feat/y",
		DispatchStart: time.Date(2026, 12, 1, 11, 0, 0, 0, time.FixedZone("-03", -3*3600)),
		WorkerSummary: "appended summary",
	})
	dataNoNow, err := os.ReadFile(pathNoNow)
	if err != nil {
		t.Fatal(err)
	}
	gotNoNow := string(dataNoNow)
	if !strings.Contains(gotNoNow, "## Now\r\nappended summary\r\n") {
		t.Fatalf("missing appended Now section:\n%q", gotNoNow)
	}
	if strings.Contains(strings.ReplaceAll(gotNoNow, "\r\n", ""), "\n") {
		t.Fatalf("CRLF status.md (appended Now) contains bare LF:\n%q", gotNoNow)
	}
}

func TestUpdateStatusMDStaleSkip(t *testing.T) {
	e, _, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	original := "---\nproject: P\nstage: spec\nupdated: 2026-12-05T10:00:00-03:00\n---\n\n## Now\nnewer\n"
	path := writeStatus(t, repo, original)
	UpdateStatusMD(e, StatusManifest{
		Repo: repo, Kind: "build", Branch: "b",
		DispatchStart: time.Date(2026, 12, 4, 12, 0, 0, 0, time.FixedZone("-03", -3*3600)),
		WorkerSummary: "must not win",
	})
	data, _ := os.ReadFile(path)
	if string(data) != original {
		t.Fatalf("stale write happened:\n%s", data)
	}
}

func TestUpdateStatusMDRefusesSymlinks(t *testing.T) {
	e, _, _ := testEnv(t)
	outside := t.TempDir()
	outsideStatus := filepath.Join(outside, "status.md")
	if err := os.WriteFile(outsideStatus, []byte("do not touch"), 0o644); err != nil {
		t.Fatal(err)
	}

	repoA := filepath.Join(e.AllowlistRoot, "repo-a")
	if err := os.MkdirAll(repoA, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(repoA, ".jax-os")); err != nil {
		t.Fatal(err)
	}
	UpdateStatusMD(e, StatusManifest{Repo: repoA, Kind: "build", Branch: "b", WorkerSummary: "x"})
	if data, _ := os.ReadFile(outsideStatus); string(data) != "do not touch" {
		t.Fatalf("symlinked .jax-os was written: %s", data)
	}

	repoB := filepath.Join(e.AllowlistRoot, "repo-b")
	if err := os.MkdirAll(filepath.Join(repoB, ".jax-os"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outsideStatus, filepath.Join(repoB, ".jax-os", "status.md")); err != nil {
		t.Fatal(err)
	}
	UpdateStatusMD(e, StatusManifest{Repo: repoB, Kind: "build", Branch: "b", WorkerSummary: "y"})
	if data, _ := os.ReadFile(outsideStatus); string(data) != "do not touch" {
		t.Fatalf("symlinked status.md was written: %s", data)
	}
}

func TestUpdateStatusMDSkipsFIFO(t *testing.T) {
	e, out, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "repo-fifo")
	statusDir := filepath.Join(repo, ".jax-os")
	if err := os.MkdirAll(statusDir, 0o755); err != nil {
		t.Fatal(err)
	}
	fifoPath := filepath.Join(statusDir, "status.md")
	if err := unix.Mkfifo(fifoPath, 0o600); err != nil {
		t.Fatal(err)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		UpdateStatusMD(e, StatusManifest{Repo: repo, Kind: "build", Branch: "feat/fifo", WorkerSummary: "should skip"})
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("UpdateStatusMD blocked on FIFO status.md")
	}

	info, err := os.Lstat(fifoPath)
	if err != nil {
		t.Fatalf("FIFO missing after UpdateStatusMD: %v", err)
	}
	if info.Mode()&os.ModeNamedPipe == 0 {
		t.Fatalf("status.md mode = %v, expected FIFO to remain untouched", info.Mode())
	}
	if !strings.Contains(out.String(), "status.md: skipped") {
		t.Fatalf("expected skip notice, got %q", out.String())
	}
	lockPath := filepath.Join(repo, ".local", "runs", "locks", "status.lock")
	claim, err := configedit.ClaimLock(lockPath)
	if err != nil {
		t.Fatalf("status.lock was not released: %v", err)
	}
	_ = claim.Close()
}

func TestUpdateStatusMDConcurrentReadersNeverSeePartialFile(t *testing.T) {
	e, out, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.FixedZone("-03", -3*3600))
	now := base
	e.Now = func() time.Time { return now }
	writeStatus(t, repo, "---\nproject: P\nstage: spec\nupdated: "+ISO8601(base)+"\n---\n\n## Now\nstart\n")
	path := filepath.Join(repo, ".jax-os", "status.md")

	const totalUpdates = 100
	stop := make(chan struct{})
	var wg sync.WaitGroup
	var bad error
	var reads int
	var mu sync.Mutex
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
			}
			data, err := os.ReadFile(path)
			if err != nil {
				mu.Lock()
				bad = err
				mu.Unlock()
				return
			}
			if err := validateStatusSnapshot(string(data), base, totalUpdates); err != nil {
				mu.Lock()
				bad = err
				mu.Unlock()
				return
			}
			mu.Lock()
			reads++
			mu.Unlock()
		}
	}()

	for i := 1; i <= totalUpdates; i++ {
		now = base.Add(time.Duration(2*i) * time.Second)
		UpdateStatusMD(e, StatusManifest{
			Repo:          repo,
			Kind:          "build",
			Branch:        fmt.Sprintf("feat/gen-%03d", i),
			DispatchStart: base.Add(time.Duration(2*i-1) * time.Second),
			WorkerSummary: fmt.Sprintf("summary-gen-%03d", i),
		})
	}
	close(stop)
	wg.Wait()
	if bad != nil {
		t.Fatalf("reader saw invalid or torn status.md: %v", bad)
	}
	if reads == 0 {
		t.Fatal("concurrent reader performed zero reads")
	}
	if out.String() != "" {
		t.Fatalf("updates were skipped or warned:\n%s", out.String())
	}
	finalRaw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	finalText := string(finalRaw)
	wantUpdated := "updated: " + ISO8601(base.Add(time.Duration(2*totalUpdates)*time.Second)) + "\n"
	for _, want := range []string{
		"stage: build\n",
		fmt.Sprintf("branch: feat/gen-%03d\n", totalUpdates),
		wantUpdated,
		fmt.Sprintf("## Now\nsummary-gen-%03d\n", totalUpdates),
	} {
		if !strings.Contains(finalText, want) {
			t.Fatalf("final status.md missing %q:\n%s", want, finalText)
		}
	}
}

func validateStatusSnapshot(text string, base time.Time, maxGen int) error {
	if text == "" || !strings.HasPrefix(text, "---\n") {
		return &partialFileError{data: text}
	}
	fields, _, body, ok := parseStatusFrontmatter(text)
	if !ok {
		return &partialFileError{data: text}
	}
	const heading = "## Now\n"
	idx := strings.Index(body, heading)
	if idx < 0 || !strings.HasSuffix(body, "\n") {
		return &partialFileError{data: text}
	}
	summary := strings.TrimSuffix(body[idx+len(heading):], "\n")
	if fields["stage"] == "spec" {
		if fields["updated"] != ISO8601(base) || summary != "start" {
			return &partialFileError{data: text}
		}
		return nil
	}
	if fields["stage"] != "build" || !strings.HasPrefix(summary, "summary-gen-") {
		return &partialFileError{data: text}
	}
	gen, err := strconv.Atoi(strings.TrimPrefix(summary, "summary-gen-"))
	if err != nil || gen < 1 || gen > maxGen {
		return &partialFileError{data: text}
	}
	wantBranch := fmt.Sprintf("feat/gen-%03d", gen)
	wantUpdated := ISO8601(base.Add(time.Duration(2*gen) * time.Second))
	if fields["branch"] != wantBranch || fields["updated"] != wantUpdated {
		return &partialFileError{data: text}
	}
	return nil
}

type partialFileError struct{ data string }

func (p *partialFileError) Error() string { return "partial status.md: " + p.data }
