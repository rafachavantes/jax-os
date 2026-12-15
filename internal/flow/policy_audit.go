package flow

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"path/filepath"
	"regexp"
	"strings"
	"time"
	"unicode"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func cleanupMergedWorktree(e *Env, repo, worktree, branch string, squashSHA string) {
	if !Contained(worktree, e.AllowlistRoot) || !isDir(worktree) || !isRegisteredWorktree(e, repo, worktree, branch) {
		return
	}
	failed, _ := copyRunReports(e, worktree, repo)
	if failed {
		e.printLine("worktree %s kept (report copy failed)\n", worktree)
		return
	}
	removed := e.run([]string{"git", "worktree", "remove", worktree}, repo)
	if removed.Code != 0 {
		e.printLine("worktree %s kept (%s)\n", worktree, bound(strings.TrimSpace(removed.Stderr), 200))
		return
	}
	var command []string
	if squashSHA != "" {
		command = []string{"git", "update-ref", "-d", "refs/heads/" + branch, squashSHA}
	} else {
		command = []string{"git", "branch", "-d", branch}
	}
	deleted := e.run(command, repo)
	if deleted.Code != 0 {
		e.printLine("branch %s kept (%s)\n", branch, bound(strings.TrimSpace(deleted.Stderr+deleted.Stdout), 200))
	}
}

func activeAutonomousMissionID(e *Env) (int64, bool) {
	status, body, err := e.getURL(e.APIBaseURL + "/api/mission/current")
	if err != nil || status < 200 || status >= 300 || body == nil || body["ok"] != true {
		return 0, false
	}
	data, ok := body["data"].(map[string]any)
	if !ok || data["autonomous"] != true {
		return 0, false
	}
	switch id := data["id"].(type) {
	case float64:
		if id == float64(int64(id)) && id > 0 {
			return int64(id), true
		}
	case int64:
		if id > 0 {
			return id, true
		}
	}
	return 0, false
}

func attachMissionID(e *Env, payload map[string]any, resumed bool) map[string]any {
	if !resumed {
		if missionID, ok := activeAutonomousMissionID(e); ok {
			payload["mission_id"] = missionID
		}
	}
	return payload
}

func postMergeAudit(e *Env, project string, payload map[string]any, retryMsg string, warnBadPane bool) error {
	event := map[string]any{
		"project": project, "role": "lead", "type": "merge-approved",
		"source": "deterministic", "emitter": "wrapper", "payload": payload,
	}
	pane := e.get("TMUX_PANE")
	if regexp.MustCompile(`^%[0-9]{1,10}$`).MatchString(pane) {
		event["pane"] = pane
	} else if pane != "" && warnBadPane {
		e.printLine("TMUX_PANE=%s is not a pane target; reporting without it\n", bound(pane, 60))
	}
	if _, err := e.PostEvent(event); err != nil {
		refusal := e.hubRefusal(err)
		if hubRetryable(err) {
			e.printLine("%s\n", retryMsg)
			var rejected *HubRejected
			if errors.As(err, &rejected) {
				refusal.Hint = "hint: " + bound(err.Error(), 200)
			}
		}
		return refusal
	}
	return nil
}

func recordMergeStatus(e *Env, repo, caller, target string, dispatchStart time.Time, outcome string, audit map[string]any, checksCmd, targetNote string) int {
	runtime := caller
	if caller == "jaxos" {
		runtime = ""
	}
	UpdateStatusMD(e, StatusManifest{
		Repo: repo, Kind: "merge", Runtime: runtime, Branch: target,
		DispatchStart: dispatchStart, WorkerSummary: outcome,
	})
	if targetNote != "" {
		e.printLine("%s\n", targetNote)
	}
	e.printLine("%s\n", outcome)
	if line := checksLine(audit, checksCmd); line != "" {
		e.printLine("%s\n", line)
	}
	return OK
}

func validCommitSubject(text string) bool {
	if text == "" || text != strings.TrimSpace(text) {
		return false
	}
	if strings.Contains(strings.ToLower(text), "co-authored-by") {
		return false
	}
	for _, r := range text {
		if unicode.IsControl(r) || r == '\ufeff' {
			return false
		}
	}
	return true
}

func trustedPRTitle(title string) (string, error) {
	if !validCommitSubject(title) {
		return "", Refuse("merge-policy-invalid", "hint: the PR title is empty, multiline, has control characters, or contains Co-Authored-By text")
	}
	return title, nil
}

func prSubject(method, subjectMode, phase, branch, title string) *string {
	if method == "rebase" {
		return nil
	}
	if subjectMode == "pr-title" || (method == "squash" && subjectMode == "default") {
		return &title
	}
	if subjectMode == "phase" {
		return &phase
	}
	value := "feat: " + phase + " (merge " + branch + ")"
	return &value
}

func abortMerge(e *Env, repo, method string) string {
	command := []string{"git", "merge", "--abort"}
	if method == "squash" {
		command = []string{"git", "reset", "--merge", "HEAD"}
	}
	aborted := e.run(command, repo)
	var notes []string
	if aborted.Code != 0 {
		notes = append(notes, fmt.Sprintf("`%s` exited %d", strings.Join(command, " "), aborted.Code))
	}
	mergeHead := e.run([]string{"git", "rev-parse", "-q", "--verify", "MERGE_HEAD"}, repo)
	if mergeHead.Code == 0 {
		notes = append(notes, "MERGE_HEAD still present (the checkout is mid-merge)")
	} else if mergeHead.Code != 1 {
		notes = append(notes, "MERGE_HEAD could not be checked")
	}
	dirty := statusTracked(e, repo)
	if dirty.Code != 0 {
		notes = append(notes, "tracked changes could not be checked")
	} else if strings.TrimSpace(dirty.Stdout) != "" {
		notes = append(notes, "tracked changes remain: "+bound(strings.TrimSpace(dirty.Stdout), 200))
	}
	if len(notes) == 0 {
		return ""
	}
	return " -- abort did not fully clean up: " + strings.Join(notes, "; ")
}

func worktreeClaim(repo, worktree string) (*configedit.LockClaim, error) {
	key := sha256.Sum256([]byte(ResolveLoose(worktree)))
	lockPath := filepath.Join(repo, ".local", "runs", "locks", hex.EncodeToString(key[:]))
	claim, err := configedit.ClaimLock(lockPath)
	if err != nil {
		code, ok := configedit.CodeOf(err)
		if ok {
			return nil, Refuse(code)
		}
		return nil, Refuse("agent-settings-permissions")
	}
	return claim, nil
}
