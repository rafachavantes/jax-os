package usage

import (
	"context"
	"errors"
	"os"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

// CollectorOptions carries every dependency so tests run fully isolated.
type CollectorOptions struct {
	DB          *db.DbHandle
	JaxosHome   string
	UserHome    string
	XDGDataHome string
	Now         func() time.Time
	Settings    func() (core.GeneralSettings, error)
	Roots       *StartupConfig
	ReposRoot   string
	Projects    *ProjectResolverDeps
}

// Collector serializes every native-usage pass.
type Collector struct {
	mu        sync.Mutex
	opts      CollectorOptions
	rootsOnce sync.Once
	roots     StartupConfig
}

func NewCollector(opts CollectorOptions) *Collector {
	if opts.Now == nil {
		opts.Now = time.Now
	}
	if opts.XDGDataHome == "" {
		opts.XDGDataHome = os.Getenv("XDG_DATA_HOME")
	}
	if opts.Settings == nil {
		opts.Settings = func() (core.GeneralSettings, error) {
			return core.ReadGeneralSettings(opts.JaxosHome, opts.UserHome)
		}
	}
	return &Collector{opts: opts}
}

func (c *Collector) now() time.Time { return c.opts.Now() }

func (c *Collector) rootsConfig() (NativeRoots, []string) {
	c.rootsOnce.Do(func() {
		if c.opts.Roots != nil {
			c.roots = *c.opts.Roots
			if c.roots.Roots == (NativeRoots{}) {
				c.roots = StartupConfig{
					Roots:    defaultNativeRoots(c.opts.UserHome, c.opts.XDGDataHome),
					Warnings: c.roots.Warnings,
				}
			}
			return
		}
		c.roots = LoadNativeRoots(c.opts.JaxosHome, c.opts.UserHome, c.opts.XDGDataHome)
	})
	return c.roots.Roots, c.roots.Warnings
}

func (c *Collector) settings() (core.GeneralSettings, error) {
	if c.opts.Settings != nil {
		return c.opts.Settings()
	}
	return core.ReadGeneralSettings(c.opts.JaxosHome, c.opts.UserHome)
}

func (c *Collector) projectDeps(settings core.GeneralSettings) ProjectResolverDeps {
	if c.opts.Projects != nil {
		return *c.opts.Projects
	}
	root := c.opts.ReposRoot
	if root == "" {
		root = settings.ReposRoot
	}
	return DefaultProjectResolverDeps(root)
}

// RunPass executes one bounded collection pass for every enabled harness.
func (c *Collector) RunPass(ctx context.Context) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.runPassLocked(ctx)
}

func (c *Collector) runPassLocked(ctx context.Context) error {
	if c.opts.DB == nil {
		return errors.New("usage unavailable")
	}
	now := c.now().Unix()
	if _, err := db.PruneNativeUsage(ctx, c.opts.DB.Writer(), now); err != nil {
		return err
	}
	settings, err := c.settings()
	if err != nil {
		return c.setSettingsError(ctx)
	}
	enabled := map[string]bool{
		"claude":   settings.Integrations.Agents.Claude,
		"codex":    settings.Integrations.Agents.Codex,
		"opencode": settings.Integrations.Agents.Opencode,
		"agy":      settings.Integrations.Agents.Agy,
	}
	dirtyDays := make([]string, len(db.UsageHarnesses))
	sourceErrs := make([]error, len(db.UsageHarnesses))
	var wait sync.WaitGroup
	for index, source := range db.UsageHarnesses {
		index := index
		source := source
		wait.Add(1)
		go func() {
			defer wait.Done()
			defer func() {
				if recover() != nil {
					sourceErrs[index] = db.SetNativeSourceStatus(ctx, c.opts.DB.Writer(), db.SourceCoverage{
						Source: source, State: "unavailable", Warnings: []string{"pass-failed"},
					}, c.now().Unix())
				}
			}()
			dirtyDays[index], sourceErrs[index] = c.runOneSource(ctx, source, enabled[source])
		}()
	}
	wait.Wait()
	for _, err := range sourceErrs {
		if err != nil {
			return err
		}
	}
	attrChanged, err := db.AttributeOpenCodeModels(ctx, c.opts.DB.Writer())
	if err != nil {
		return err
	}
	projResolved, projFailed := ResolveUsageProjects(ctx, c.opts.DB, c.projectDeps(settings))
	if projFailed > 0 {
		return errors.New("usage project resolution failed")
	}
	if attrChanged > 0 || projResolved > 0 {
		dirtyDays = append(dirtyDays, db.UtcDay(c.now().Unix()-90*86400))
	}
	return db.RefreshUsageRollups(ctx, c.opts.DB.Writer(), c.now().Unix(), dirtyDays...)
}

func (c *Collector) setSettingsError(ctx context.Context) error {
	now := c.now().Unix()
	statuses, err := db.GetNativeSourceStatuses(ctx, c.opts.DB.Reader())
	if err != nil {
		return err
	}
	for _, source := range db.UsageHarnesses {
		status := db.SourceCoverage{Source: source, State: "unavailable", Warnings: []string{"settings-error"}}
		for _, previous := range statuses {
			if previous.Source == source {
				status.LastRefresh = previous.LastRefresh
				status.Progress = previous.Progress
				break
			}
		}
		if err := db.SetNativeSourceStatus(ctx, c.opts.DB.Writer(), status, now); err != nil {
			return err
		}
	}
	return nil
}

func (c *Collector) previousStatus(ctx context.Context, source string) (*db.SourceCoverage, error) {
	statuses, err := db.GetNativeSourceStatuses(ctx, c.opts.DB.Reader())
	if err != nil {
		return nil, err
	}
	for index := range statuses {
		if statuses[index].Source == source {
			return &statuses[index], nil
		}
	}
	return nil, nil
}

func (c *Collector) runOneSource(ctx context.Context, source string, enabled bool) (string, error) {
	now := c.now().Unix()
	previous, err := c.previousStatus(ctx, source)
	if err != nil {
		return "", err
	}
	lastRefresh := (*int64)(nil)
	if previous != nil {
		lastRefresh = previous.LastRefresh
	}
	if !enabled {
		return "", db.SetNativeSourceStatus(ctx, c.opts.DB.Writer(), db.SourceCoverage{
			Source: source, State: "disabled", LastRefresh: lastRefresh, Warnings: []string{},
		}, now)
	}
	if previous != nil && previous.State == "available" && previous.LastRefresh != nil &&
		now-*previous.LastRefresh < jsonlRefreshSeconds {
		return "", nil
	}
	if source == "opencode" {
		result := c.openCodeSourcePass(ctx)
		refresh := lastRefresh
		if result.lastRefresh > 0 {
			value := result.lastRefresh
			refresh = &value
		}
		err := db.SetNativeSourceStatus(ctx, c.opts.DB.Writer(), db.SourceCoverage{
			Source: source, State: result.state, LastRefresh: refresh,
			Progress: result.progress, Warnings: result.warnings,
		}, c.now().Unix())
		return result.minDay, err
	}
	result := c.runJsonlSourcePass(ctx, source)
	healthy := result.state != "unavailable" && !result.stalled
	if healthy {
		for _, code := range result.warnings {
			if passFailureCodes[code] {
				healthy = false
				break
			}
		}
	}
	refresh := lastRefresh
	if healthy {
		value := now
		refresh = &value
	}
	err = db.SetNativeSourceStatus(ctx, c.opts.DB.Writer(), db.SourceCoverage{
		Source: source, State: result.state, LastRefresh: refresh,
		Progress: &db.SourceProgress{FilesDone: result.filesDone, FilesTotal: result.filesTotal},
		Warnings: result.warnings,
	}, c.now().Unix())
	return result.minDay, err
}

// CollectSource is one source's status in the collect response.
type CollectSource struct {
	Source      string `json:"source"`
	State       string `json:"state"`
	LastRefresh *int64 `json:"lastRefresh"`
}

// CatchUpResult mirrors the collect route payload.
type CatchUpResult struct {
	Passes   int             `json:"passes"`
	CaughtUp bool            `json:"caughtUp"`
	Sources  []CollectSource `json:"sources"`
}

// RunCatchUpLoop repeats passes until no source is indexing or the deadline
// elapses. Sources always carry the persisted safe status.
func (c *Collector) RunCatchUpLoop(ctx context.Context, deadline time.Duration) (CatchUpResult, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	result := CatchUpResult{Sources: []CollectSource{}}
	start := time.Now()
	for {
		if err := c.runPassLocked(ctx); err != nil {
			return result, err
		}
		result.Passes++
		statuses, err := db.GetNativeSourceStatuses(ctx, c.opts.DB.Reader())
		if err != nil {
			return result, err
		}
		result.Sources = result.Sources[:0]
		indexing := false
		for _, status := range statuses {
			result.Sources = append(result.Sources, CollectSource{
				Source: status.Source, State: status.State, LastRefresh: status.LastRefresh,
			})
			if status.State == "indexing" {
				indexing = true
			}
		}
		if !indexing {
			result.CaughtUp = true
			return result, nil
		}
		if time.Since(start) >= deadline {
			return result, nil
		}
	}
}
