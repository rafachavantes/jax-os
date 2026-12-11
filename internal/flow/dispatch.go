package flow

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

var startedToCap = map[string]string{"caller_session": "callerSession", "caller_pane": "callerPane"}

func capsFromStarted(payload map[string]any) map[string]any {
	out := map[string]any{}
	for key, value := range payload {
		if mapped, ok := startedToCap[key]; ok {
			out[mapped] = value
		} else {
			out[key] = value
		}
	}
	return out
}

func writeManifestFile(path string, data map[string]any) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	raw, err := json.Marshal(data)
	if err != nil {
		return err
	}
	if existing, err := os.Lstat(path); err == nil && existing.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("manifest path is a symlink")
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		return err
	}
	return os.Chmod(path, 0o644)
}

type dispatchParams struct {
	Repo           string
	Project        string
	Phase          string
	Kind           string
	Role           string
	RunID          string
	Session        string
	Manifest       map[string]any
	ManifestDir    string
	StartedPayload map[string]any
	CleanupPaths   []string
	BeforeLaunch   func() error
}

func workerCommand(exe, manifestPath, jaxosHome string) string {
	prefix := "env -u ANTIGRAVITY_CSRF_TOKEN -u ANTIGRAVITY_LS_ADDRESS JAXFLOW_ONESHOT=1 "
	if jaxosHome != "" {
		prefix += "JAXOS_HOME=" + shellQuote(jaxosHome) + " "
	}
	if filepath.Base(exe) == "jaxflow" {
		return prefix + shellQuote(exe) + " --run-worker " + shellQuote(manifestPath)
	}
	return prefix + shellQuote(exe) + " flow --run-worker " + shellQuote(manifestPath)
}

// registerAgyEndpoint publishes the caller's live Antigravity LS credentials to
// jaxos.service RAM over the private Unix socket. Best-effort: any failure
// leaves the .line fallback active and never blocks the dispatch.
func registerAgyEndpoint(e *Env, manifest map[string]any) {
	if strValue(manifest, "caller") != "agy" {
		return
	}
	if noCallbackFlag, _ := manifest["no_callback"].(bool); noCallbackFlag {
		return
	}
	address := strings.TrimSpace(e.get("ANTIGRAVITY_LS_ADDRESS"))
	token := strings.TrimSpace(e.get("ANTIGRAVITY_CSRF_TOKEN"))
	convID := strValue(manifest, "caller_session")
	if address == "" || token == "" || !core.UUIDRe.MatchString(convID) {
		return
	}
	if err := workflow.RegisterAgyEndpoint(context.Background(), e.agySocketPath(), convID, address, token); err != nil {
		reason := sanitizeAgyRegistrationReason(err)
		e.printErr("agy callback registration skipped: %s; .line fallback active\n", reason)
	}
}

func sanitizeAgyRegistrationReason(err error) string {
	switch err.Error() {
	case "invalid-conversation-id", "invalid-address", "invalid-token", "invalid-payload", "method-not-allowed":
		return err.Error()
	default:
		return "socket-unavailable"
	}
}

// dispatchRun writes the manifest, POSTs run-started, releases any pre-launch hold,
// and launches the worker in tmux. Every failure cleans up and refuses.
func dispatchRun(e *Env, params dispatchParams) (string, error) {
	if err := CheckHubCaps(capsFromStarted(params.StartedPayload)); err != nil {
		return "", err
	}
	exe, err := core.ResolveJaxosExecutable("", e.Executable, e.LookPath)
	if err != nil {
		for _, path := range params.CleanupPaths {
			_ = os.Remove(path)
		}
		return "", Refuse("dispatch-failed", "hint: "+bound(err.Error(), 200))
	}
	manifestPath := filepath.Join(params.ManifestDir, "manifest.json")
	if err := os.MkdirAll(params.ManifestDir, 0o700); err != nil {
		return "", Refuse("dispatch-failed", "hint: "+bound(err.Error(), 200))
	}
	if err := writeManifestFile(manifestPath, params.Manifest); err != nil {
		_ = os.RemoveAll(params.ManifestDir)
		return "", Refuse("dispatch-failed", "hint: "+bound(err.Error(), 200))
	}
	warnIfClaudeCallbackHookMissing(e, params.Manifest)

	startedEvent := map[string]any{
		"run_id": params.RunID, "project": params.Project, "role": params.Role,
		"type": "run-started", "source": "deterministic", "emitter": "wrapper",
		"payload": params.StartedPayload,
	}
	if _, err := e.PostEvent(startedEvent); err != nil {
		_ = os.RemoveAll(params.ManifestDir)
		for _, path := range params.CleanupPaths {
			_ = os.Remove(path)
		}
		return "", e.hubRefusal(err)
	}

	registerAgyEndpoint(e, params.Manifest)

	if params.BeforeLaunch != nil {
		if err := params.BeforeLaunch(); err != nil {
			_ = os.RemoveAll(params.ManifestDir)
			for _, path := range params.CleanupPaths {
				_ = os.Remove(path)
			}
			return "", err
		}
	}

	command := workerCommand(exe, manifestPath, e.JaxosHome)
	tmuxArgs := []string{
		"tmux", "new-session", "-d", "-s", params.Session, "-c", params.Repo,
		"-e", "ANTIGRAVITY_CSRF_TOKEN=", "-e", "ANTIGRAVITY_LS_ADDRESS=",
	}
	if e.JaxosHome != "" {
		tmuxArgs = append(tmuxArgs, "-e", "JAXOS_HOME="+e.JaxosHome)
	}
	tmuxArgs = append(tmuxArgs, command)
	result := e.run(tmuxArgs, "")
	if result.Code != 0 {
		cancelled := map[string]any{
			"phase": params.Phase, "exit_code": nil, "contract_status": "cancelled",
			"report_path": nil, "summary": "tmux new-session failed at dispatch",
		}
		if params.Role == "builder" {
			cancelled["head_sha"] = nil
		}
		_, _ = e.PostEvent(map[string]any{
			"run_id": params.RunID, "project": params.Project, "role": params.Role,
			"type": "run-finished", "source": "deterministic", "emitter": "wrapper",
			"payload": cancelled,
		})
		_ = os.RemoveAll(params.ManifestDir)
		for _, path := range params.CleanupPaths {
			_ = os.Remove(path)
		}
		return "", Refuse("tmux-failed")
	}
	writeCallbackPointer(e, params.Manifest)
	return params.RunID, nil
}

func shellQuote(value string) string {
	return "'" + strings.ReplaceAll(value, "'", `'\''`) + "'"
}

func noCallback(argsNoCallback bool, caller string) bool {
	return argsNoCallback || caller == "jaxos"
}

var errCallbackPathUnsafe = errors.New("path-unsafe")

func openValidatedCallbackSessionDir(e *Env, callerSession string) (int, string, error) {
	if e.CallbacksRoot == "" || !filepath.IsAbs(e.CallbacksRoot) {
		return -1, "", errCallbackPathUnsafe
	}
	callbacksRoot := filepath.Clean(e.CallbacksRoot)
	if e.JaxosHome != "" {
		if !filepath.IsAbs(e.JaxosHome) {
			return -1, "", errCallbackPathUnsafe
		}
		if !isWithinCanonical(callbacksRoot, filepath.Clean(e.JaxosHome)) {
			return -1, "", errCallbackPathUnsafe
		}
	}

	rootFD, err := workflow.EnsureDirNoFollow(callbacksRoot, 0o700)
	if err != nil {
		if errors.Is(err, workflow.ErrUnsafePath) || errors.Is(err, unix.ELOOP) || errors.Is(err, unix.ENOTDIR) {
			return -1, "", errCallbackPathUnsafe
		}
		return -1, "", err
	}
	defer func() { _ = unix.Close(rootFD) }()

	var st unix.Stat_t
	if err := unix.Fstatat(rootFD, callerSession, &st, unix.AT_SYMLINK_NOFOLLOW); errors.Is(err, unix.ENOENT) {
		if mkErr := unix.Mkdirat(rootFD, callerSession, 0o700); mkErr != nil && !errors.Is(mkErr, unix.EEXIST) {
			return -1, "", mkErr
		}
	} else if err != nil {
		return -1, "", err
	} else if st.Mode&unix.S_IFMT != unix.S_IFDIR {
		return -1, "", errCallbackPathUnsafe
	}

	sessionDir := filepath.Join(callbacksRoot, callerSession)
	dirFD, err := unix.Openat(rootFD, callerSession, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		if errors.Is(err, unix.ELOOP) || errors.Is(err, unix.ENOTDIR) {
			return -1, "", errCallbackPathUnsafe
		}
		return -1, "", err
	}
	return dirFD, sessionDir, nil
}

const (
	callbackDirLockTimeout = 1 * time.Second
	callbackDirLockPoll    = 10 * time.Millisecond
)

// callbackDirLockWait bounds exclusive flock acquisition on the callback session
// directory; overridden only in tests.
var callbackDirLockWait = callbackDirLockTimeout

func flockDirExclusive(dirFD int) error {
	wait := callbackDirLockWait
	if wait <= 0 {
		wait = callbackDirLockTimeout
	}
	deadline := time.Now().Add(wait)
	for {
		err := unix.Flock(dirFD, unix.LOCK_EX|unix.LOCK_NB)
		if err == nil {
			return nil
		}
		if errors.Is(err, unix.EINTR) {
			if time.Now().After(deadline) {
				return fmt.Errorf("callback directory lock timed out: %w", context.DeadlineExceeded)
			}
			continue
		}
		if !errors.Is(err, unix.EWOULDBLOCK) && !errors.Is(err, unix.EAGAIN) {
			return err
		}
		remaining := time.Until(deadline)
		if remaining <= 0 {
			return fmt.Errorf("callback directory lock timed out: %w", context.DeadlineExceeded)
		}
		sleep := callbackDirLockPoll
		if remaining < sleep {
			sleep = remaining
		}
		time.Sleep(sleep)
	}
}

func writeCallbackFile(e *Env, callerSession, runID, suffix, content, context string) bool {
	if !core.UUIDRe.MatchString(callerSession) || !core.RunIDRe.MatchString(runID) ||
		suffix == "" || strings.ContainsAny(suffix, "/\\") {
		label := runID
		if label == "" {
			label = "-"
		}
		e.printErr("%s failed: %s path-unsafe; use jaxflow status/result\n", context, bound(label, 80))
		return false
	}
	dirFD, sessionDir, err := openValidatedCallbackSessionDir(e, callerSession)
	if err != nil {
		reason := "write-error"
		if errors.Is(err, errCallbackPathUnsafe) {
			reason = "path-unsafe"
		}
		e.printErr("%s failed: %s %s; use jaxflow status/result\n", context, runID, reason)
		return false
	}
	defer func() { _ = unix.Close(dirFD) }()

	targetName := runID + suffix
	var targetStat unix.Stat_t
	if statErr := unix.Fstatat(dirFD, targetName, &targetStat, unix.AT_SYMLINK_NOFOLLOW); statErr == nil {
		if targetStat.Mode&unix.S_IFMT != unix.S_IFREG {
			e.printErr("%s failed: %s path-unsafe; use jaxflow status/result\n", context, runID)
			return false
		}
	} else if !errors.Is(statErr, unix.ENOENT) {
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}

	var random [8]byte
	if _, randErr := rand.Read(random[:]); randErr != nil {
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}
	tmpName := "." + targetName + "." + hex.EncodeToString(random[:]) + ".tmp"
	fd, openErr := unix.Openat(dirFD, tmpName, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if openErr != nil {
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}
	file := os.NewFile(uintptr(fd), filepath.Join(sessionDir, tmpName))
	if _, writeErr := file.Write([]byte(content)); writeErr != nil {
		_ = file.Close()
		_ = unix.Unlinkat(dirFD, tmpName, 0)
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}
	if syncErr := file.Sync(); syncErr != nil {
		_ = file.Close()
		_ = unix.Unlinkat(dirFD, tmpName, 0)
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}
	if closeErr := file.Close(); closeErr != nil {
		_ = unix.Unlinkat(dirFD, tmpName, 0)
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}
	if flockErr := flockDirExclusive(dirFD); flockErr != nil {
		_ = unix.Unlinkat(dirFD, tmpName, 0)
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}
	defer func() { _ = unix.Flock(dirFD, unix.LOCK_UN) }()
	if renameErr := unix.Renameat(dirFD, tmpName, dirFD, targetName); renameErr != nil {
		_ = unix.Unlinkat(dirFD, tmpName, 0)
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}
	return true
}

func writeCallbackPointer(e *Env, manifest map[string]any) {
	if strValue(manifest, "caller") != "claude" {
		return
	}
	if noCallbackFlag, _ := manifest["no_callback"].(bool); noCallbackFlag {
		return
	}
	runID := strValue(manifest, "run_id")
	content := fmt.Sprintf(`{"run_id":%q,"kind":%q}`, runID, strValue(manifest, "kind"))
	writeCallbackFile(e, strValue(manifest, "caller_session"), runID, ".json", content, "callback pointer write")
}

func claudeCallbackHookInstalled(configDir string) bool {
	raw, err := os.ReadFile(filepath.Join(configDir, "settings.json"))
	if err != nil {
		return false
	}
	var data map[string]any
	if err := json.Unmarshal(raw, &data); err != nil {
		return false
	}
	hooks, _ := data["hooks"].(map[string]any)
	entries, _ := hooks["PostToolUse"].([]any)
	for _, entry := range entries {
		entryMap, _ := entry.(map[string]any)
		if entryMap == nil || entryMap["matcher"] != "Bash" {
			continue
		}
		inner, _ := entryMap["hooks"].([]any)
		for _, h := range inner {
			hook, _ := h.(map[string]any)
			if hook == nil {
				continue
			}
			if hook["type"] == "command" && hook["asyncRewake"] == true {
				command, _ := hook["command"].(string)
				// Any wrapper form: jaxflow-hook, jaxos hook, or legacy jaxflow_hook.py.
				if strings.HasSuffix(command, " claude-callback") {
					return true
				}
			}
		}
	}
	return false
}

func warnIfClaudeCallbackHookMissing(e *Env, manifest map[string]any) {
	if strValue(manifest, "caller") != "claude" {
		return
	}
	if noCallbackFlag, _ := manifest["no_callback"].(bool); noCallbackFlag {
		return
	}
	configDir := envOr(e.LookupEnv, "CLAUDE_CONFIG_DIR", filepath.Join(e.UserHome, ".claude"))
	if !claudeCallbackHookInstalled(configDir) {
		e.printErr("jaxflow: no claude-callback hook installed -- run %s will not wake this session on finish; use jaxflow status/result %s\n",
			strValue(manifest, "run_id"), strValue(manifest, "run_id"))
	}
}

// cleanupWorktree undoes a successful `git worktree add -b`.
func cleanupWorktree(e *Env, worktree, branch, repo string) {
	e.run([]string{"git", "worktree", "remove", "--force", worktree}, repo)
	e.run([]string{"git", "worktree", "prune"}, repo)
	_ = os.RemoveAll(worktree)
	e.run([]string{"git", "branch", "-D", branch}, repo)
}

// spool path helpers.
func manifestDir(repo, runID string) string { return filepath.Join(repo, ".local", "runs", runID) }

func spoolPath(repo, runID string) string {
	return filepath.Join(manifestDir(repo, runID), "finished.json")
}

func writeSpoolAt(path string, event map[string]any) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	raw, err := json.Marshal(event)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
