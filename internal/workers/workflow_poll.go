package workers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/files"
	"github.com/rafachavantes/jax-os/internal/flow"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

const reapGrace = 30 * time.Second

const (
	checkpointPruneInterval = time.Hour
	checkpointTTL           = 14 * 24 * time.Hour
)

// WorkflowPollOptions carries every dependency the five poll phases need.
type WorkflowPollOptions struct {
	DB            *db.DbHandle
	JaxosHome     string
	UserHome      string
	CodexHome     string
	Settings      func() (core.GeneralSettings, error)
	Runner        host.CmdRunner
	Now           func() time.Time
	LookupEnv     func(string) (string, bool)
	HTTPClient    *http.Client
	Logger        *slog.Logger
	JevURL        string
	ClassifierURL string
	AgyEndpoints  *workflow.AgyEndpointRegistry
}

type workflowPoll struct {
	opts                WorkflowPollOptions
	lastCheckpointPrune time.Time
}

// WorkflowPollWorker builds the 2m workflow poll spec (2m boot delay).
func WorkflowPollWorker(opts WorkflowPollOptions) WorkerSpec {
	worker := &workflowPoll{opts: opts}
	return WorkerSpec{Name: "workflow_poll", Interval: 2 * time.Minute, InitialDelay: 2 * time.Minute, Run: worker.run}
}

func (w *workflowPoll) now() time.Time {
	if w.opts.Now == nil {
		return time.Now()
	}
	return w.opts.Now()
}

func (w *workflowPoll) logger() *slog.Logger {
	if w.opts.Logger == nil {
		return slog.Default()
	}
	return w.opts.Logger
}

func (w *workflowPoll) runner() host.CmdRunner {
	if w.opts.Runner == nil {
		return host.ExecRunner{}
	}
	return w.opts.Runner
}

func (w *workflowPoll) lookupEnv() func(string) (string, bool) {
	if w.opts.LookupEnv == nil {
		return os.LookupEnv
	}
	return w.opts.LookupEnv
}

func (w *workflowPoll) settings() (core.GeneralSettings, error) {
	if w.opts.Settings != nil {
		return w.opts.Settings()
	}
	return core.ReadGeneralSettings(w.opts.JaxosHome, w.opts.UserHome)
}

func (w *workflowPoll) httpClient(timeout time.Duration) *http.Client {
	if w.opts.HTTPClient != nil {
		return w.opts.HTTPClient
	}
	return &http.Client{Timeout: timeout}
}

// run executes all six phases with independent error boundaries.
func (w *workflowPoll) run(ctx context.Context) error {
	settings, err := w.settings()
	if err != nil {
		return fmt.Errorf("read settings: %w", err)
	}
	phases := []struct {
		name string
		fn   func(context.Context, core.GeneralSettings) error
	}{
		{"forward", w.forwardPending},
		{"staleness", w.stalenessCheck},
		{"reap", w.reapStaleRuns},
		{"replay", w.replayLaunchSpools},
		{"drain", w.drainDeferred},
		{"prune_checkpoints", w.pruneCheckpoints},
	}
	for _, phase := range phases {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := phase.fn(ctx, settings); err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			w.logger().Error("workflow poll phase failed", "phase", phase.name, "error", err)
		}
	}
	return nil
}

func (w *workflowPoll) forwardPending(ctx context.Context, settings core.GeneralSettings) error {
	if !settings.Integrations.Webhook {
		return nil
	}
	target, ok := workflow.ResolveWebhookTarget(w.opts.JaxosHome, w.lookupEnv(), true)
	if !ok {
		return nil
	}
	rows, err := db.ListPendingWorkflowEvents(ctx, w.opts.DB.Reader(), 20)
	if err != nil {
		return err
	}
	if len(rows) == 0 {
		return nil
	}
	var names map[string]string
	viewer, _ := core.HotReadVarWith(w.opts.JaxosHome, "TTYD_RO_URL", w.lookupEnv())
	client := w.httpClient(5 * time.Second)
	delivered := make([]int64, 0, len(rows))
	for _, row := range rows {
		sessionName := ""
		if row.HarnessSession != nil {
			if names == nil {
				names = db.ReadSessionNames(w.opts.UserHome)
			}
			sessionName = names[*row.HarnessSession]
		}
		body, err := json.Marshal(workflow.ToForwardBody(row, viewer, sessionName))
		if err != nil {
			continue
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, target.URL, bytes.NewReader(body))
		if err != nil {
			continue
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Hub-Signature-256", workflow.SignBody(body, target.Secret))
		resp, err := client.Do(req)
		if err != nil {
			continue
		}
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		_ = resp.Body.Close()
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			delivered = append(delivered, row.ID)
		}
	}
	if len(delivered) == 0 {
		return nil
	}
	_, err = db.MarkWorkflowEventsDelivered(ctx, w.opts.DB.Writer(), delivered, w.now())
	return err
}

func (w *workflowPoll) stalenessCheck(ctx context.Context, settings core.GeneralSettings) error {
	panes, err := host.ListLivePanes(ctx, w.runner())
	tmuxSourceOK := err == nil
	livePaneIDs := make(map[string]struct{}, len(panes))
	for _, pane := range panes {
		livePaneIDs[pane.Pane] = struct{}{}
	}
	var liveIncarnation *string
	if tmuxSourceOK && len(panes) > 0 {
		incarnation := panes[0].Incarnation
		liveIncarnation = &incarnation
	}
	snapshot, err := workflow.CollectCodexSnapshot(ctx, workflow.CodexSnapshotOptions{
		CodexHome: w.opts.CodexHome,
		Runner:    w.runner(),
		Now:       w.now,
	})
	if err != nil {
		snapshot = nil
	}
	result, err := db.EvaluateStaleness(ctx, w.opts.DB.Writer(), w.now(), livePaneIDs, liveIncarnation,
		snapshot, tmuxSourceOK, settings.Integrations.Webhook, settings.Integrations.Classifier)
	if err != nil {
		return err
	}
	for _, candidate := range result.Candidates {
		if _, err := db.MaybeInsertStalenessAlert(ctx, w.opts.DB.Writer(), candidate, w.now(),
			settings.Integrations.Webhook, settings.Integrations.Classifier); err != nil {
			return err
		}
	}
	return nil
}

// pruneCheckpoints delegates hourly 14-day checkpoint TTL pruning to the flow
// package, one direct child control repo at a time.
func (w *workflowPoll) pruneCheckpoints(ctx context.Context, settings core.GeneralSettings) error {
	now := w.now()
	if !w.lastCheckpointPrune.IsZero() && now.Sub(w.lastCheckpointPrune) < checkpointPruneInterval {
		return nil
	}
	w.lastCheckpointPrune = now
	if w.opts.DB == nil || w.opts.DB.Path() == "" || strings.TrimSpace(settings.ReposRoot) == "" {
		return nil
	}
	root, ok := canonicalizeWithin(settings.ReposRoot, settings.ReposRoot)
	if !ok {
		return nil
	}
	entries, err := os.ReadDir(root)
	if err != nil {
		return nil
	}
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return err
		}
		repoDir, ok := childDirNoSymlink(root, root, entry.Name())
		if !ok {
			continue
		}
		gitInfo, statErr := os.Lstat(filepath.Join(repoDir, ".git"))
		if statErr != nil || !gitInfo.IsDir() {
			continue
		}
		env := flow.DefaultEnv()
		env.DBPath = w.opts.DB.Path()
		env.AllowlistRoot = root
		env.JaxosHome = w.opts.JaxosHome
		env.UserHome = w.opts.UserHome
		env.Now = w.now
		if err := flow.PruneExpiredCheckpoints(env, repoDir, checkpointTTL); err != nil {
			w.logger().Error("checkpoint prune failed", "repo", repoDir, "error", err)
		}
	}
	return nil
}

func (w *workflowPoll) replayLaunchSpools(ctx context.Context, settings core.GeneralSettings) error {
	repos, err := db.ListBuilderRunRepos(ctx, w.opts.DB.Reader())
	if err != nil {
		return err
	}
	root, ok := canonicalizeWithin(settings.ReposRoot, settings.ReposRoot)
	if !ok {
		return nil
	}
	spools := make([]string, 0)
	for _, rawRepo := range repos {
		repo, ok := canonicalizeWithin(root, rawRepo)
		if !ok {
			continue
		}
		localDir, ok := childDirNoSymlink(repo, repo, ".local")
		if !ok {
			continue
		}
		runsDir, ok := childDirNoSymlink(repo, localDir, "runs")
		if !ok {
			continue
		}
		entries, err := os.ReadDir(runsDir)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			if !entry.IsDir() || entry.Type()&os.ModeSymlink != 0 {
				continue
			}
			runDir, ok := childDirNoSymlink(repo, runsDir, entry.Name())
			if !ok {
				continue
			}
			runFiles, err := os.ReadDir(runDir)
			if err != nil {
				continue
			}
			for _, runFile := range runFiles {
				name := runFile.Name()
				if runFile.IsDir() || !strings.HasPrefix(name, "launch-") || !strings.HasSuffix(name, ".json") {
					continue
				}
				if leaf, ok := safeRegularFile(repo, runDir, name); ok {
					spools = append(spools, leaf)
				}
			}
		}
	}
	sort.Strings(spools)
	for _, spool := range spools {
		raw, ok := readNoFollow(spool)
		if !ok {
			continue
		}
		var event map[string]any
		if err := json.Unmarshal(raw, &event); err != nil {
			continue
		}
		parsed, err := workflow.ParseIngress(event)
		if err != nil {
			continue
		}
		if _, err := db.InsertWorkflowEvent(ctx, w.opts.DB.Writer(), parsed,
			settings.Integrations.Webhook, settings.Integrations.Classifier, w.now()); err != nil {
			continue
		}
		_ = os.Remove(spool)
	}
	return nil
}

// canonicalizeWithin resolves path and requires it to stay inside root.
func canonicalizeWithin(root, path string) (string, bool) {
	canon, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", false
	}
	if _, ok := files.RelativeWithin(root, canon); !ok {
		return "", false
	}
	return canon, true
}

// childDirNoSymlink accepts only an existing child directory whose own path is
// not a symlink and whose canonical form stays inside root.
func childDirNoSymlink(root, parent, name string) (string, bool) {
	path := filepath.Join(parent, name)
	info, err := os.Lstat(path)
	if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return "", false
	}
	return canonicalizeWithin(root, path)
}

// ensureChildDir is childDirNoSymlink with creation for the reaper's own
// `.local/runs/<runId>` chain.
func ensureChildDir(root, parent, name string) (string, bool) {
	path := filepath.Join(parent, name)
	if info, err := os.Lstat(path); err == nil {
		if info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
			return "", false
		}
		return canonicalizeWithin(root, path)
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", false
	}
	if err := os.Mkdir(path, 0o700); err != nil {
		return "", false
	}
	return canonicalizeWithin(root, path)
}

// safeRegularFile accepts only an existing non-symlink regular file contained
// inside root.
func safeRegularFile(root, parent, name string) (string, bool) {
	path := filepath.Join(parent, name)
	info, err := os.Lstat(path)
	if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return "", false
	}
	canon, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", false
	}
	if _, ok := files.RelativeWithin(root, canon); !ok {
		return "", false
	}
	return canon, true
}

// readNoFollow opens path with O_NOFOLLOW so a swapped leaf can never be
// followed outside the validated parent.
func readNoFollow(path string) ([]byte, bool) {
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, false
	}
	file := os.NewFile(uintptr(fd), path)
	defer func() { _ = file.Close() }()
	data, err := io.ReadAll(file)
	if err != nil {
		return nil, false
	}
	return data, true
}
