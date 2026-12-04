package workers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

var sha40Re = regexp.MustCompile(`^[0-9a-f]{40}$`)

func (w *workflowPoll) reapStaleRuns(ctx context.Context, settings core.GeneralSettings) error {
	candidates, err := db.ListUnfinishedRunStarted(ctx, w.opts.DB.Reader())
	if err != nil {
		return err
	}
	root, ok := canonicalizeWithin(settings.ReposRoot, settings.ReposRoot)
	if !ok {
		return nil
	}
	for _, candidate := range candidates {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := w.reapRun(ctx, settings, root, candidate); err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			w.logger().Error("workflow poll: reap failed",
				"run_id", candidate.RunID, "error", err)
		}
	}
	return nil
}

func (w *workflowPoll) reapRun(ctx context.Context, settings core.GeneralSettings, root string, candidate db.RunStartedCandidate) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !core.RunIDRe.MatchString(candidate.RunID) {
		return nil
	}
	repoRaw, ok := candidate.Payload["repo"].(string)
	if !ok {
		return nil
	}
	repo, ok := canonicalizeWithin(root, repoRaw)
	if !ok {
		return nil
	}
	startedAt, err := parseWorkflowTS(candidate.Ts)
	if err != nil {
		return err
	}
	if w.now().Sub(startedAt) < reapGrace {
		return nil
	}

	localDir, ok := ensureChildDir(repo, repo, ".local")
	if !ok {
		return errors.New("unsafe .local directory")
	}
	runsDir, ok := ensureChildDir(repo, localDir, "runs")
	if !ok {
		return errors.New("unsafe .local/runs directory")
	}
	runDir, ok := ensureChildDir(repo, runsDir, candidate.RunID)
	if !ok {
		return errors.New("unsafe run directory")
	}
	spoolPath := filepath.Join(runDir, "finished.json")
	if info, err := os.Lstat(spoolPath); err == nil {
		if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
			return errors.New("unsafe finished spool")
		}
		return w.ingestFinishedSpool(ctx, settings, spoolPath)
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}

	if session, ok := candidate.Payload["session"].(string); ok && session != "" && w.tmuxAlive(ctx, session) {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if pidPath, ok := safeRegularFile(repo, runDir, "child.pid"); ok {
		if raw, ok := readNoFollow(pidPath); ok {
			if pid, err := strconv.Atoi(strings.TrimSpace(string(raw))); err == nil && pid > 0 && unix.Kill(pid, 0) == nil {
				return nil
			}
		}
	}

	manifest := readManifest(repo, runDir)
	stage, diagnostic := w.streamStageDiagnostic(repo, runDir)
	payload := map[string]any{
		"phase":           candidate.Payload["phase"],
		"exit_code":       nil,
		"contract_status": "interrupted",
		"report_path":     nil,
		"stage":           stage,
		"diagnostic":      diagnostic,
		"summary":         boundRunes(diagnostic, core.WorkflowLimitSummary),
	}
	if candidate.Role == "builder" {
		payload["result"] = "failure"
		var headValue any
		if headSHA := w.builderHeadSHA(ctx, manifest); headSHA != nil {
			headValue = *headSHA
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		payload["head_sha"] = headValue
		if err := w.persistResumeCheckpoint(ctx, repo, runDir, candidate.RunID, manifest, payload); err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			w.logger().Warn("workflow poll: resume checkpoint failed",
				"run_id", candidate.RunID, "error", err)
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	finished := map[string]any{
		"run_id": candidate.RunID, "project": candidate.Project, "role": candidate.Role,
		"type": "run-finished", "source": "deterministic", "emitter": "wrapper",
		"payload": payload,
	}
	if err := writeSpool(spoolPath, finished); err != nil {
		return err
	}

	delivered := false
	claimedElsewhere := false
	event, err := workflow.ParseIngress(finished)
	if err != nil {
		return err
	}
	if _, err := db.InsertWorkflowEvent(ctx, w.opts.DB.Writer(), event,
		settings.Integrations.Webhook, settings.Integrations.Classifier, w.now()); err != nil {
		if err.Error() == db.RunAlreadyFinished {
			claimedElsewhere = true
			delivered = true
		}
	} else {
		delivered = true
	}
	if delivered {
		_ = os.Remove(spoolPath)
	}
	if claimedElsewhere {
		return nil
	}

	noCallback := false
	if value, ok := manifest["no_callback"].(bool); ok {
		noCallback = value
	} else if value, ok := candidate.Payload["no_callback"].(bool); ok {
		noCallback = value
	}
	if !noCallback {
		w.sendCallback(ctx, candidate.Payload, candidate.RunID, candidate.Role, stage, diagnostic, !delivered)
	}
	return nil
}

func (w *workflowPoll) ingestFinishedSpool(ctx context.Context, settings core.GeneralSettings, spoolPath string) error {
	raw, ok := readNoFollow(spoolPath)
	if !ok {
		return nil
	}
	var event map[string]any
	if err := json.Unmarshal(raw, &event); err != nil {
		return nil
	}
	parsed, err := workflow.ParseIngress(event)
	if err != nil {
		return nil
	}
	if _, err := db.InsertWorkflowEvent(ctx, w.opts.DB.Writer(), parsed,
		settings.Integrations.Webhook, settings.Integrations.Classifier, w.now()); err != nil && err.Error() != db.RunAlreadyFinished {
		return nil
	}
	_ = os.Remove(spoolPath)
	return nil
}

func parseWorkflowTS(ts string) (time.Time, error) {
	parsed, err := time.Parse(time.RFC3339Nano, ts)
	if err != nil {
		return time.Time{}, fmt.Errorf("bad run timestamp: %w", err)
	}
	return parsed, nil
}

func (w *workflowPoll) tmuxAlive(ctx context.Context, session string) bool {
	callCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	result, err := w.runner().Run(callCtx, host.Command{
		Name: "tmux", Args: []string{"has-session", "-t", session},
		Timeout: 5 * time.Second, MaxBytes: 4096,
	})
	return err == nil && result.ExitCode == 0
}

func readManifest(repo, runDir string) map[string]any {
	path, ok := safeRegularFile(repo, runDir, "manifest.json")
	if !ok {
		return map[string]any{}
	}
	raw, ok := readNoFollow(path)
	if !ok {
		return map[string]any{}
	}
	var manifest map[string]any
	if err := json.Unmarshal(raw, &manifest); err != nil || manifest == nil {
		return map[string]any{}
	}
	return manifest
}

const childLogTailCap = 256 * 1024

// streamStageDiagnostic mirrors jaxflow_run's row 1a/1b reaper parser using a
// bounded tail read: redact first, then inspect only the last non-empty line.
func (w *workflowPoll) streamStageDiagnostic(repo, runDir string) (string, string) {
	path, ok := safeRegularFile(repo, runDir, "child.log")
	if !ok {
		return "worker", "worker interrupted — no cause emitted"
	}
	raw, truncated, ok := readTailNoFollow(path, childLogTailCap)
	if !ok {
		return "worker", "worker interrupted — no cause emitted"
	}
	if truncated {
		nl := bytes.IndexByte(raw, '\n')
		if nl < 0 {
			return "worker", "worker interrupted — no cause emitted"
		}
		raw = raw[nl+1:]
	}
	text := core.RedactSecrets(string(raw))
	lastLine := ""
	for _, line := range strings.Split(text, "\n") {
		if strings.TrimSpace(line) != "" {
			lastLine = line
		}
	}
	if event, ok := streamTerminalError(lastLine); ok {
		return "runtime", runtimeStreamDiagnostic(event)
	}
	return "worker", "worker interrupted — no cause emitted"
}

func streamTerminalError(lastLine string) (map[string]any, bool) {
	if lastLine == "" {
		return nil, false
	}
	var event map[string]any
	if err := json.Unmarshal([]byte(lastLine), &event); err != nil {
		return nil, false
	}
	if event["type"] != "error" {
		return nil, false
	}
	return event, true
}

func flattenDiagnostic(text string) string {
	cleaned := strings.Map(func(r rune) rune {
		if r < 32 {
			return ' '
		}
		return r
	}, text)
	return strings.Join(strings.Fields(cleaned), " ")
}

func runtimeStreamDiagnostic(event map[string]any) string {
	if nested, ok := event["error"].(map[string]any); ok {
		event = nested
	}
	data, _ := event["data"].(map[string]any)
	name := flattenDiagnostic(stringValue(event["name"]))
	message := flattenDiagnostic(stringValue(data["message"]))
	parts := make([]string, 0, 3)
	if name != "" {
		parts = append(parts, name)
	}
	if statusCode := data["statusCode"]; statusCode != nil && statusCode != "" {
		parts = append(parts, fmt.Sprint(statusCode))
	}
	if message != "" {
		parts = append(parts, message)
	}
	if len(parts) == 0 {
		return "runtime error — no cause emitted"
	}
	return boundRunes(flattenDiagnostic(strings.Join(parts, " ")), 300)
}

func stringValue(value any) string {
	s, _ := value.(string)
	return s
}

func boundRunes(text string, limit int) string {
	runes := []rune(text)
	if len(runes) > limit {
		runes = runes[:limit]
	}
	return string(runes)
}

func (w *workflowPoll) builderHeadSHA(ctx context.Context, manifest map[string]any) *string {
	worktree, ok := manifest["worktree"].(string)
	if !ok || worktree == "" {
		return nil
	}
	if info, err := os.Stat(worktree); err != nil || !info.IsDir() {
		return nil
	}
	head, ok := w.gitOutput(ctx, worktree, "rev-parse", "--verify", "HEAD^{commit}")
	if !ok || !sha40Re.MatchString(head) {
		return nil
	}
	base, _ := manifest["base_sha"].(string)
	if !sha40Re.MatchString(base) || base == head {
		return nil
	}
	if _, ok := w.gitOutput(ctx, worktree, "merge-base", "--is-ancestor", base, head); !ok {
		return nil
	}
	return &head
}

func (w *workflowPoll) gitOutput(ctx context.Context, dir string, args ...string) (string, bool) {
	callCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	result, err := w.runner().Run(callCtx, host.Command{
		Name: "git", Args: args, Dir: dir, Timeout: 10 * time.Second, MaxBytes: 1 << 20,
	})
	if err != nil || result.ExitCode != 0 {
		return "", false
	}
	return strings.TrimSpace(result.Stdout), true
}
