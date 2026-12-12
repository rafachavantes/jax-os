package hook

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os/exec"
	"syscall"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

const (
	agyStatuslineMode     = "agy-statusline"
	agyStatuslineInputCap = 1 << 20
	agyStatuslineBudget   = 200 * time.Millisecond
)

// runAgyStatusline forwards stdin/stdout/stderr and the exit status of one
// optional delegated command while a bounded best-effort observer posts the
// native agy subagent count. A malformed sample, missing tmux environment,
// observer timeout or network error stays silent.
func runAgyStatusline(args []string, o *options) int {
	observedAt := o.now()
	delegate := ""
	if len(args) != 0 {
		if len(args) != 2 || args[0] != "--" || args[1] == "" {
			_, _ = fmt.Fprintln(o.stderr, "usage: jaxflow-hook agy-statusline [-- '<previous command>']")
			return 2
		}
		delegate = args[1]
	}
	prefix, readErr := io.ReadAll(io.LimitReader(o.stdin, agyStatuslineInputCap+1))
	input := io.MultiReader(bytes.NewReader(prefix), o.stdin)
	observable := readErr == nil && len(prefix) <= agyStatuslineInputCap

	ctx, cancel := context.WithTimeout(context.Background(), agyStatuslineBudget)
	defer cancel()
	observed := make(chan struct{})
	if observable {
		go func() {
			defer close(observed)
			_ = o.observeAgyStatus(ctx, prefix, observedAt)
		}()
	} else {
		close(observed)
	}

	code := 0
	if delegate != "" {
		code = runAgyStatuslineDelegate(delegate, input, o)
	} else {
		_, _ = io.Copy(io.Discard, input)
	}
	select {
	case <-observed:
	case <-ctx.Done():
	}
	return code
}

func runAgyStatuslineDelegate(command string, stdin io.Reader, o *options) int {
	cmd := exec.Command("/bin/sh", "-c", command)
	cmd.Stdin = stdin
	cmd.Stdout = o.stdout
	cmd.Stderr = o.stderr
	err := cmd.Run()
	if err == nil {
		return 0
	}
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) {
		_, _ = fmt.Fprintln(o.stderr, "jaxflow-hook: could not run the previous status-line command")
		return 1
	}
	if status, ok := exitErr.Sys().(syscall.WaitStatus); ok && status.Signaled() {
		return 128 + int(status.Signal())
	}
	return exitErr.ExitCode()
}

// observeAgyStatus parses one native status-line document and posts it when
// every identity check passes.
func observeAgyStatus(ctx context.Context, raw []byte, observedAt time.Time, o *options) error {
	var document map[string]any
	if err := json.Unmarshal(raw, &document); err != nil {
		return nil
	}
	conversation, ok := document["conversation_id"].(string)
	if !ok {
		return nil
	}
	if tmux, _ := o.lookup("TMUX"); tmux == "" {
		return nil
	}
	pane, _ := o.lookup("TMUX_PANE")
	if !core.PaneRe.MatchString(pane) {
		return nil
	}
	parent := o.getppid()
	stat, err := o.readProcStat(parent)
	if err != nil || stat == nil || stat.PID != parent || !host.IsLiveAgyStat(stat) {
		return nil
	}
	boundedRun := func(_ context.Context, argv []string, cwd string) (Result, error) {
		if err := ctx.Err(); err != nil {
			return Result{}, err
		}
		return o.run(ctx, argv, cwd)
	}
	_, incarnation := resolveIdentity(pane, boundedRun)
	if !core.IncarnationRe.MatchString(incarnation) {
		return nil
	}
	observation := core.AgyStatusObservation{
		Pane: pane, TmuxIncarnation: incarnation,
		PID: stat.PID, StartTime: stat.StartTime, ObservedAt: observedAt,
	}
	if conversation == "" {
		return postAgyStatus(ctx, observation, o)
	}
	if !core.UUIDRe.MatchString(conversation) {
		return nil
	}
	subagents, present := document["subagents"]
	if !present {
		return nil
	}
	count, ok := runningSubagentCount(subagents)
	if !ok {
		return nil
	}
	project := projectFromCwd(stringField(document, "cwd"), boundedRun)
	if project == "" {
		return nil
	}
	observation.Project = project
	observation.ConversationID = conversation
	observation.RunningCount = count
	return postAgyStatus(ctx, observation, o)
}

func runningSubagentCount(raw any) (int, bool) {
	if raw == nil {
		return 0, true
	}
	entries, ok := raw.([]any)
	if !ok {
		return 0, false
	}
	count := 0
	for _, entry := range entries {
		item, ok := entry.(map[string]any)
		if !ok {
			return 0, false
		}
		status, ok := item["status"].(string)
		if !ok {
			return 0, false
		}
		if status == "running" {
			count++
		}
	}
	return count, true
}

func postAgyStatus(ctx context.Context, observation core.AgyStatusObservation, o *options) error {
	base, ok := host.LoopbackBase(apiBaseURL(o))
	if !ok {
		return nil
	}
	body, err := json.Marshal(observation)
	if err != nil {
		return nil
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, base+core.AgyStatusPath, bytes.NewReader(body))
	if err != nil {
		return nil
	}
	request.Header.Set("Content-Type", "application/json")
	client := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}
	response, err := client.Do(request)
	if err != nil {
		return nil
	}
	defer func() { _ = response.Body.Close() }()
	_, _ = io.Copy(io.Discard, io.LimitReader(response.Body, 4096))
	return nil
}
