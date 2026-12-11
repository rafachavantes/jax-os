package hook

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

func responseEventID(response map[string]any) (int, bool) {
	data, _ := response["data"].(map[string]any)
	if data == nil {
		return 0, false
	}
	return asInt(data["id"])
}

func hasMessageTail(event map[string]any) bool {
	payload, _ := event["payload"].(map[string]any)
	_, ok := payload["message_tail"]
	return ok
}

func shouldArmAnswerWatcher(payload map[string]any) bool {
	if asIntEqual(payload["merge_ask"], 1) {
		return true
	}
	if _, ok := payload["message_tail"]; ok {
		return true
	}
	status, _ := payload["capsule_status"].(string)
	return status == "needs_input" || status == "blocked"
}

func eventsURL(o *options) string {
	if v, ok := o.lookup("JAXFLOW_EVENTS_URL"); ok && v != "" {
		return v
	}
	return apiBaseURL(o) + "/api/workflow/events"
}

func sessionsURL(o *options) string {
	return apiBaseURL(o) + "/api/workflow/sessions"
}

func apiBaseURL(o *options) string {
	if v, ok := o.lookup("JAXOS_API_URL"); ok && v != "" {
		return v
	}
	port := "3100"
	if v, ok := o.lookup("PORT"); ok && v != "" {
		port = v
	}
	return "http://127.0.0.1:" + port
}

func projectFromCwd(cwd string, run Runner) string {
	if cwd == "" {
		return ""
	}
	if owner := gitOwner(cwd, run); owner != "" {
		return filepath.Base(filepath.Clean(owner))
	}
	return filepath.Base(filepath.Clean(cwd))
}

func gitOwner(cwd string, run Runner) string {
	probe, err := run(context.Background(), []string{"git", "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"}, cwd)
	if err != nil || probe.Code != 0 {
		return ""
	}
	var lines []string
	for _, line := range strings.Split(probe.Stdout, "\n") {
		if strings.TrimSpace(line) != "" {
			lines = append(lines, strings.TrimSpace(line))
		}
	}
	if len(lines) < 2 {
		return ""
	}
	gitdir, common := filepath.Clean(lines[0]), filepath.Clean(lines[1])
	if gitdir == common {
		top, err := run(context.Background(), []string{"git", "rev-parse", "--show-toplevel"}, cwd)
		if err != nil || top.Code != 0 || strings.TrimSpace(top.Stdout) == "" {
			return ""
		}
		return strings.TrimSpace(top.Stdout)
	}
	listed, err := run(context.Background(), []string{"git", "worktree", "list", "--porcelain"}, cwd)
	if err != nil || listed.Code != 0 {
		return ""
	}
	for _, line := range strings.Split(listed.Stdout, "\n") {
		if strings.HasPrefix(line, "worktree ") {
			return strings.TrimSpace(strings.TrimPrefix(line, "worktree "))
		}
	}
	return ""
}

func resolveIdentity(pane string, run Runner) (string, string) {
	result, err := run(context.Background(), []string{"tmux", "display-message", "-p", "-t", pane, "#{session_name} #{pid} #{start_time}"}, "")
	if err != nil || result.Code != 0 {
		return "", ""
	}
	parts := strings.Fields(result.Stdout)
	if len(parts) != 3 {
		return "", ""
	}
	return parts[0], parts[1] + ":" + parts[2]
}

func claimToolBucket(identity string, now time.Time, root string) (bool, error) {
	bucket := now.Unix() / 10
	key := sanitizeIdentity(identity)
	if err := os.MkdirAll(root, 0o755); err != nil {
		return false, err
	}
	marker := filepath.Join(root, fmt.Sprintf("%s-%d", key, bucket))
	fd, err := os.OpenFile(marker, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		if errors.Is(err, os.ErrExist) {
			return false, nil
		}
		return false, err
	}
	_ = fd.Close()
	sweepThrottle(root, bucket)
	return true, nil
}

func sweepThrottle(root string, bucket int64) {
	entries, err := os.ReadDir(root)
	if err != nil {
		return
	}
	for _, entry := range entries {
		name := entry.Name()
		idx := strings.LastIndex(name, "-")
		if idx <= 0 {
			continue
		}
		suffix := name[idx+1:]
		if suffix == "" || strings.IndexFunc(suffix, func(r rune) bool { return r < '0' || r > '9' }) >= 0 {
			continue
		}
		value, err := parseInt64(suffix)
		if err != nil {
			continue
		}
		if value < bucket-6 {
			_ = os.Remove(filepath.Join(root, name))
		}
	}
}

func sanitizeIdentity(identity string) string {
	mapped := strings.Map(func(r rune) rune {
		if (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			return r
		}
		return '_'
	}, identity)
	runes := []rune(mapped)
	if len(runes) > 80 {
		return string(runes[:80])
	}
	return mapped
}

func parseInt64(s string) (int64, error) {
	var value int64
	for _, r := range s {
		if r < '0' || r > '9' {
			return 0, errors.New("not a number")
		}
		value = value*10 + int64(r-'0')
	}
	return value, nil
}

func boundError(err error) string {
	text := strings.Map(func(r rune) rune {
		if r < 32 {
			return ' '
		}
		return r
	}, err.Error())
	runes := []rune(text)
	if len(runes) > 200 {
		return string(runes[:200])
	}
	if text == "" {
		return "hook failed"
	}
	return text
}

func isTruthy(value string) bool {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "0", "false", "no", "off":
		return false
	}
	return true
}

func execRun(ctx context.Context, argv []string, cwd string) (Result, error) {
	if len(argv) == 0 {
		return Result{}, errors.New("empty command")
	}
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	if cwd != "" {
		cmd.Dir = cwd
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		if err := syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL); err != nil && !errors.Is(err, syscall.ESRCH) {
			return err
		}
		return nil
	}
	cmd.WaitDelay = 250 * time.Millisecond
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	if ctx.Err() != nil {
		return Result{}, ctx.Err()
	}
	if err != nil {
		var exitErr *exec.ExitError
		if !errors.As(err, &exitErr) {
			return Result{}, err
		}
	}
	code := 0
	if cmd.ProcessState != nil {
		code = cmd.ProcessState.ExitCode()
	}
	return Result{Stdout: stdout.String(), Stderr: stderr.String(), Code: code}, nil
}

func httpPost(url string, payload map[string]any) (map[string]any, error) {
	return httpPostWithContext(context.Background(), url, payload)
}

func httpPostWithContext(ctx context.Context, url string, payload map[string]any) (map[string]any, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{}
	if _, hasDeadline := ctx.Deadline(); !hasDeadline {
		client.Timeout = 5 * time.Second
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return nil, errors.New("hook post failed")
	}
	decoder := json.NewDecoder(io.LimitReader(resp.Body, 1<<20))
	decoder.UseNumber()
	var decoded map[string]any
	if err := decoder.Decode(&decoded); err != nil {
		return nil, err
	}
	ok, _ := decoded["ok"].(bool)
	if !ok {
		if message, _ := decoded["error"].(string); message != "" {
			return nil, errors.New(message)
		}
		return nil, errors.New("hook post failed")
	}
	return decoded, nil
}

func defaultKick(o *options) {
	if v, ok := o.lookup("JAXFLOW_NO_CLASSIFY_KICK"); ok && v != "" {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, _ = o.run(ctx, []string{"systemctl", "--user", "start", "--no-block", "jaxos-workflow-poll.service"}, "")
}
