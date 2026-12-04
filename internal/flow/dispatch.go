package flow

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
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

// dispatchRun writes the manifest, POSTs run-started, releases any pre-launch hold,
// and launches the worker in tmux. Every failure cleans up and refuses.
func dispatchRun(e *Env, params dispatchParams) (string, error) {
	if err := CheckHubCaps(capsFromStarted(params.StartedPayload)); err != nil {
		return "", err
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

	if params.BeforeLaunch != nil {
		if err := params.BeforeLaunch(); err != nil {
			_ = os.RemoveAll(params.ManifestDir)
			for _, path := range params.CleanupPaths {
				_ = os.Remove(path)
			}
			return "", err
		}
	}

	exe, exeErr := e.Executable()
	if exeErr != nil || exe == "" {
		exe = "jaxos"
	}
	command := "env JAXFLOW_ONESHOT=1 " + shellQuote(exe) + " --run-worker " + shellQuote(manifestPath)
	result := e.run([]string{"tmux", "new-session", "-d", "-s", params.Session, "-c", params.Repo, command}, "")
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

func writeCallbackFile(e *Env, callerSession, runID, suffix, content, context string) bool {
	if !core.UUIDRe.MatchString(callerSession) || !core.RunIDRe.MatchString(runID) {
		label := runID
		if label == "" {
			label = "-"
		}
		e.printErr("%s failed: %s path-unsafe; use jaxflow status/result\n", context, bound(label, 80))
		return false
	}
	sessionDir := filepath.Join(e.CallbacksRoot, callerSession)
	if err := os.MkdirAll(sessionDir, 0o700); err != nil {
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}
	dest := filepath.Join(sessionDir, runID+suffix)
	var random [8]byte
	_, _ = rand.Read(random[:])
	tmp := filepath.Join(sessionDir, "."+runID+suffix+"."+hex.EncodeToString(random[:])+".tmp")
	if err := os.WriteFile(tmp, []byte(content), 0o600); err != nil {
		e.printErr("%s failed: %s write-error; use jaxflow status/result\n", context, runID)
		return false
	}
	if err := os.Rename(tmp, dest); err != nil {
		_ = os.Remove(tmp)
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

func claudeCallbackHookInstalled(home string) bool {
	raw, err := os.ReadFile(filepath.Join(home, ".claude", "settings.json"))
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
				if strings.HasSuffix(command, "jaxflow_hook.py claude-callback") {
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
	if !claudeCallbackHookInstalled(e.UserHome) {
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
