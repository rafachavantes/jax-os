package host

import (
	"context"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

type OwnDBSnapshot struct {
	SchemaVersion  int
	LatestMetricTS *string
}

// LastKnownPaneContext is the injected pane context projection.
type LastKnownPaneContext struct {
	Project    *string
	Session    *string
	ObservedAt string
}

// EnvironmentDeps injects every external fact the runtime observes.
type EnvironmentDeps struct {
	Now              func() time.Time
	Monotonic        func() time.Duration
	Settings         func() (core.GeneralSettings, error)
	Presence         func() KeyPresence
	OwnDB            func(ctx context.Context) (OwnDBSnapshot, error)
	PaneContextDB    func(ctx context.Context, paneKey string) (*LastKnownPaneContext, error)
	CheckProjects    func(ctx context.Context, root string) error
	ListPanes        func(ctx context.Context) ([]LivePane, error)
	TtydTransport    func() (ro, rw string)
	HTTPOK           func(ctx context.Context, url string) bool
	CLI              func(name string) ComponentState
	LinearCredential func() bool
	EnvFile          func() core.EnvFileState
	ReadMountInfo    func() (string, error)
	Statfs           func(path string) (StatfsFacts, error)
	Realpath         func(path string) (string, error)
	PS               func(ctx context.Context) (string, error)
	ReadProc         func(pid int) (string, error)
}

// EnvironmentRuntime is the process-wide diagnostics runtime.
type EnvironmentRuntime struct {
	deps     EnvironmentDeps
	packages *PackageObserver

	panes    *sourceObserver[[]LivePane]
	db       *sourceObserver[OwnDBSnapshot]
	metric   *sourceObserver[OwnDBSnapshot]
	cli      *sourceObserver[ComponentState]
	ttyd     *sourceObserver[bool]
	projects *sourceObserver[bool]
	mount    *sourceObserver[string]
	statfs   *sourceObserver[StatfsFacts]
	ps       *sourceObserver[string]
	paneCtx  *sourceObserver[*LastKnownPaneContext]
	identity *IdentityReader

	obsMu            sync.Mutex
	lastTmp          *TmpCapacity
	lastTmpAt        *time.Time
	observedSections probeFacts
}

// NewEnvironmentRuntime wires the runtime; nil clock fields default to the
// system clock.
func NewEnvironmentRuntime(deps EnvironmentDeps, packages *PackageObserver) *EnvironmentRuntime {
	if deps.Now == nil {
		deps.Now = time.Now
	}
	start := time.Now()
	if deps.Monotonic == nil {
		deps.Monotonic = func() time.Duration { return time.Since(start) }
	}
	runtime := &EnvironmentRuntime{deps: deps, packages: packages}
	runtime.panes = newSourceObserver[[]LivePane](deps.Now, deps.Monotonic)
	runtime.db = newSourceObserver[OwnDBSnapshot](deps.Now, deps.Monotonic)
	runtime.metric = newSourceObserver[OwnDBSnapshot](deps.Now, deps.Monotonic)
	runtime.cli = newSourceObserver[ComponentState](deps.Now, deps.Monotonic)
	runtime.ttyd = newSourceObserver[bool](deps.Now, deps.Monotonic)
	runtime.projects = newSourceObserver[bool](deps.Now, deps.Monotonic)
	runtime.mount = newSourceObserver[string](deps.Now, deps.Monotonic)
	runtime.statfs = newSourceObserver[StatfsFacts](deps.Now, deps.Monotonic)
	runtime.ps = newSourceObserver[string](deps.Now, deps.Monotonic)
	runtime.paneCtx = newSourceObserver[*LastKnownPaneContext](deps.Now, deps.Monotonic)
	runtime.identity = NewIdentityReader(deps.ReadProc, deps.Monotonic, 2)
	return runtime
}
