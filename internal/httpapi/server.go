package httpapi

import (
	"context"
	"crypto/rand"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/executions"
	"github.com/rafachavantes/jax-os/internal/files"
	"github.com/rafachavantes/jax-os/internal/flow"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/integrations"
	"github.com/rafachavantes/jax-os/internal/setup"
	"github.com/rafachavantes/jax-os/internal/update"
	"github.com/rafachavantes/jax-os/internal/usage"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

// Options carries every dependency the HTTP layer needs, so handlers never
// touch process globals and tests run fully isolated against t.TempDir().
type Options struct {
	DB               *db.DbHandle
	JaxosHome        string
	UserHome         string
	Env              *core.EnvSnapshot
	LookupEnv        func(string) (string, bool)
	HTTPClient       *http.Client
	Now              func() time.Time
	Cores            func() int
	Hostname         func() (string, error)
	ClaudeConfigDir  string
	CodexHome        string
	Runner           host.CmdRunner
	PackageObserver  *host.PackageObserver
	EnvRuntime       *host.EnvironmentRuntime
	LinearClient     *integrations.LinearClient
	Subscriptions    *integrations.SubscriptionCollector
	OpenRouterClient *integrations.OpenRouterClient
	ModelLister      agentsettings.ModelLister

	// Workflow hooks are injectable so the workflow routes can run against a
	// fake child runner, tmux source and Codex snapshot in tests.
	WorkflowRunner        workflow.ChildRunner
	WorkflowExecutable    string
	WorkflowExecutableFn  func() (string, error)
	WorkflowLookPath      func(string) (string, error)
	WorkflowCodexSnapshot func(context.Context) (*core.CodexSnapshot, error)
	WorkflowTmuxPanes     func(context.Context) ([]host.LivePane, error)
	WorkflowReadProcStat  func(int) (*host.ProcStat, error)
	WorkflowCodexEnabled  func() bool
	WorkflowCodexPresent  func() bool
	WorkflowWebhookClient *http.Client

	UsageCollector *usage.Collector

	CheckpointRestore func(runID, ref string) (flow.CheckpointRestoreResult, error)

	// WebFS, when non-nil, enables static SPA serving on every non-/api path.
	WebFS fs.FS

	// Version is the injected build version surfaced by /api/health and the
	// update checker (defaults to "dev").
	Version string
	// UpdateChecker, when nil, is built with its own 4s clients.
	UpdateChecker *update.Checker
}

type Server struct {
	opts                  Options
	ruleApplier           *RuleFileApplier
	filesIndexCache       *core.SingleFlightCache[string, files.IndexResult]
	projectsCache         *core.SingleFlightCache[string, host.ProjectScan]
	sessionNamesCache     *core.SingleFlightCache[string, map[string]string]
	codexOwnerCache       *core.SingleFlightCache[string, string]
	hubLiveCache          *core.SingleFlightCache[string, hubLiveSources]
	hubDataCache          *core.SingleFlightCache[string, db.HubEnvelopeData]
	codexPresence         workflow.CodexPresence
	worktreesCache        *core.SingleFlightCache[string, map[string]host.WorktreeResult]
	prsCache              *core.SingleFlightCache[string, map[string]integrations.PrResult]
	inspectionCoordinator *executions.Coordinator
	diffService           *executions.DiffService
	hostRunner            host.CmdRunner
	pkgObserver           *host.PackageObserver
	envRuntime            *host.EnvironmentRuntime
	linearClient          *integrations.LinearClient
	// settingsAfterReadHook is a test-only pause point inside the BEGIN IMMEDIATE
	// settings transaction; nil in production.
	settingsAfterReadHook func()
	settingsUpdateErrHook func(error)
	hubNow                func() time.Time
	hubLogf               func(string, ...any)
	inspectionTmux        func(context.Context) (string, error)
	inspectionProc        executions.ProcReader
	agyStatus             agyStatusStore
	subsCollector         *integrations.SubscriptionCollector
	openRouterClient      *integrations.OpenRouterClient
	usageCollector        *usage.Collector
	updateChecker         *update.Checker

	missionMu       sync.Mutex
	missionRevision string
	missionChanged  chan struct{}
	missionWaiters  int
}

// New applies production defaults for nil dependencies.
func New(opts Options) *Server {
	if opts.LookupEnv == nil {
		opts.LookupEnv = os.LookupEnv
	}
	if opts.Now == nil {
		opts.Now = time.Now
	}
	if opts.WorkflowRunner == nil {
		opts.WorkflowRunner = workflow.ExecChildRunner
	}
	if resolved, err := core.ResolveJaxosExecutable(opts.WorkflowExecutable, opts.WorkflowExecutableFn, opts.WorkflowLookPath); err == nil {
		opts.WorkflowExecutable = resolved
	} else {
		opts.WorkflowExecutable = ""
	}
	if opts.WorkflowWebhookClient == nil {
		opts.WorkflowWebhookClient = &http.Client{}
	}
	if opts.WorkflowReadProcStat == nil {
		opts.WorkflowReadProcStat = host.ReadProcStat
	}
	if opts.Cores == nil {
		opts.Cores = runtime.NumCPU
	}
	if opts.Hostname == nil {
		opts.Hostname = os.Hostname
	}
	if opts.HTTPClient == nil {
		opts.HTTPClient = &http.Client{Timeout: 800 * time.Millisecond}
	}
	if opts.Env == nil {
		opts.Env = core.PreloadEnv(opts.JaxosHome, opts.LookupEnv)
	}
	if opts.Runner == nil {
		opts.Runner = host.ExecRunner{}
	}
	server := &Server{
		opts:                  opts,
		ruleApplier:           newRuleFileApplier(),
		filesIndexCache:       core.NewSingleFlightCache[string, files.IndexResult](files.IndexTTL, 32),
		projectsCache:         core.NewSingleFlightCache[string, host.ProjectScan](5*time.Second, 8),
		sessionNamesCache:     core.NewSingleFlightCache[string, map[string]string](5*time.Second, 2),
		codexOwnerCache:       core.NewSingleFlightCache[string, string](60*time.Second, 64),
		hubLiveCache:          core.NewSingleFlightCache[string, hubLiveSources](2*time.Second, 2),
		hubDataCache:          core.NewSingleFlightCache[string, db.HubEnvelopeData](2*time.Second, 2),
		worktreesCache:        core.NewSingleFlightCacheWithClock[string, map[string]host.WorktreeResult](30*time.Second, 8, opts.Now),
		prsCache:              core.NewSingleFlightCacheWithClock[string, map[string]integrations.PrResult](60*time.Second, 8, opts.Now),
		inspectionCoordinator: executions.NewCoordinator(),
		diffService:           executions.NewDiffService(opts.Runner),
		hostRunner:            opts.Runner,
		linearClient:          opts.LinearClient,
		subsCollector:         opts.Subscriptions,
		openRouterClient:      opts.OpenRouterClient,
		usageCollector:        opts.UsageCollector,
		updateChecker:         opts.UpdateChecker,
		missionRevision:       rand.Text(),
		missionChanged:        make(chan struct{}),
	}
	// Integration clients keep their own timeouts: never reuse the 800ms ttyd
	// probe client for GraphQL or quota polling.
	if server.linearClient == nil {
		server.linearClient = integrations.NewLinearClient(&http.Client{Timeout: 5 * time.Second}, func() string {
			return opts.Env.Get("LINEAR_API_KEY")
		})
	}
	if server.subsCollector == nil {
		server.subsCollector = integrations.NewSubscriptionCollector(&http.Client{Timeout: 10 * time.Second}, opts.UserHome, func() string {
			return opts.Env.Get("OPENCODE_GO_API_KEY")
		}, opts.Now)
	}
	if server.openRouterClient == nil {
		server.openRouterClient = integrations.NewOpenRouterClient(&http.Client{Timeout: 10 * time.Second}, opts.Now)
	}
	if opts.PackageObserver != nil {
		server.pkgObserver = opts.PackageObserver
	} else {
		server.pkgObserver = host.NewPackageObserver(opts.Runner, exec.LookPath, opts.Now)
	}
	if opts.EnvRuntime != nil {
		server.envRuntime = opts.EnvRuntime
	} else {
		server.envRuntime = host.NewEnvironmentRuntime(server.defaultEnvironmentDeps(), server.pkgObserver)
	}
	if server.updateChecker == nil {
		jaxosVersion := opts.Version
		if jaxosVersion == "" {
			jaxosVersion = "dev"
		}
		server.updateChecker = update.NewChecker(update.CheckerOptions{
			JaxosVersion: jaxosVersion,
			ReadSettings: func() (core.GeneralSettings, error) {
				return core.ReadGeneralSettings(opts.JaxosHome, opts.UserHome)
			},
			ResolveTool: func(name string) string {
				pathEnv, _ := opts.LookupEnv("PATH")
				return setup.ResolveTool(name, pathEnv, opts.UserHome)
			},
			RunVersion:   runVersionProbe,
			GitHubClient: update.NewSafeHTTPClient(4*time.Second, update.Policy(true, update.GitHubMetaHosts), nil),
			NPMClient:    update.NewSafeHTTPClient(4*time.Second, update.Policy(true, update.NPMHosts), nil),
		})
	}
	if server.usageCollector == nil {
		xdgDataHome, _ := opts.LookupEnv("XDG_DATA_HOME")
		server.usageCollector = usage.NewCollector(usage.CollectorOptions{
			DB:          opts.DB,
			JaxosHome:   opts.JaxosHome,
			UserHome:    opts.UserHome,
			XDGDataHome: xdgDataHome,
			Now:         opts.Now,
		})
	}
	return server
}

// Handler wires every Wave 1 route and applies the shared no-store middleware.
func (s *Server) Handler() http.Handler {
	apiMux := http.NewServeMux()
	apiMux.HandleFunc("GET /api/health", s.handleHealth)
	apiMux.HandleFunc("GET /api/audit", s.handleAudit)
	apiMux.HandleFunc("GET /api/settings", s.handleSettingsGet)
	apiMux.HandleFunc("PUT /api/settings", s.handleSettingsPut)
	apiMux.HandleFunc("GET /api/tmux/config", s.handleTmuxConfig)
	apiMux.HandleFunc("POST /api/mission/prefs", s.handleMissionPrefsPost)
	apiMux.HandleFunc("GET /api/mission/cockpit-prefs", s.handleCockpitPrefsGet)
	apiMux.HandleFunc("POST /api/mission/cockpit-prefs", s.handleCockpitPrefsPost)
	apiMux.HandleFunc("GET /api/workflow/afk", s.handleWorkflowAfkGet)
	apiMux.HandleFunc("POST /api/workflow/afk", s.handleWorkflowAfkPost)
	apiMux.HandleFunc("GET /api/workflow/events", s.handleWorkflowEventsGet)
	apiMux.HandleFunc("POST /api/workflow/events", s.handleWorkflowEventsPost)
	apiMux.HandleFunc("POST /api/workflow/events/ack", s.handleWorkflowEventsAck)
	apiMux.HandleFunc("POST /api/workflow/events/classify", s.handleWorkflowEventsClassify)
	apiMux.HandleFunc("GET /api/workflow/events/deferred", s.handleWorkflowEventsDeferred)
	apiMux.HandleFunc("POST /api/workflow/agy-status", s.handleWorkflowAgyStatusPost)
	apiMux.HandleFunc("POST /api/workflow/sessions", s.handleWorkflowSessionsPost)
	apiMux.HandleFunc("POST /api/workflow/answer", s.handleWorkflowAnswerPost)
	apiMux.HandleFunc("POST /api/workflow/cancel", s.handleWorkflowCancelPost)
	apiMux.HandleFunc("POST /api/workflow/dispatch", s.handleWorkflowDispatchPost)
	apiMux.HandleFunc("POST /api/workflow/checkpoints/restore", s.handleWorkflowCheckpointRestorePost)
	apiMux.HandleFunc("POST /api/workflow/staleness-check", s.handleWorkflowStalenessCheckPost)
	apiMux.HandleFunc("GET /api/mission/hub", s.handleMissionHubGet)
	apiMux.HandleFunc("GET /api/mission/changes", s.handleMissionChanges)
	apiMux.HandleFunc("GET /api/tmux/target", s.handleTmuxTargetGet)
	apiMux.HandleFunc("POST /api/tmux/take-control", s.handleTmuxTakeControlPost)
	apiMux.HandleFunc("GET /api/executions", s.handleExecutionsGet)
	apiMux.HandleFunc("GET /api/executions/inspection", s.handleExecutionsInspectionGet)
	apiMux.HandleFunc("GET /api/executions/diff", s.handleExecutionsDiffGet)
	apiMux.HandleFunc("GET /api/executions/diff/file", s.handleExecutionsDiffFileGet)
	apiMux.HandleFunc("POST /api/mission", s.handleMissionStart)
	apiMux.HandleFunc("GET /api/mission/current", s.handleMissionCurrent)
	apiMux.HandleFunc("POST /api/mission/status", s.handleMissionStatus)
	apiMux.HandleFunc("POST /api/mission/milestone", s.handleMissionMilestone)
	apiMux.HandleFunc("POST /api/mission/finish", s.handleMissionFinish)
	apiMux.HandleFunc("GET /api/rules", s.handleRulesGet)
	apiMux.HandleFunc("POST /api/rules/canonical", s.handleRulesCanonical)
	apiMux.HandleFunc("POST /api/rules/exception", s.handleRulesException)
	apiMux.HandleFunc("POST /api/rules/apply", s.handleRulesApply)
	apiMux.HandleFunc("GET /api/files/tree", s.handleFilesTree)
	apiMux.HandleFunc("GET /api/files/read", s.handleFilesRead)
	apiMux.HandleFunc("GET /api/files/raw", s.handleFilesRaw)
	apiMux.HandleFunc("GET /api/files/download", s.handleFilesDownload)
	apiMux.HandleFunc("GET /api/files/zip", s.handleFilesZip)
	apiMux.HandleFunc("GET /api/files/search", s.handleFilesSearch)
	apiMux.HandleFunc("GET /api/files/content-search", s.handleFilesContentSearch)
	apiMux.HandleFunc("GET /api/files/index", s.handleFilesIndex)
	apiMux.HandleFunc("POST /api/files/write", s.handleFilesWrite)
	apiMux.HandleFunc("POST /api/files/create", s.handleFilesCreate)
	apiMux.HandleFunc("POST /api/files/rename", s.handleFilesRename)
	apiMux.HandleFunc("POST /api/files/delete", s.handleFilesDelete)
	apiMux.HandleFunc("POST /api/files/trash/restore", s.handleFilesTrashRestore)
	apiMux.HandleFunc("POST /api/files/upload", s.handleFilesUpload)
	apiMux.HandleFunc("GET /api/mission/projects", s.handleMissionProjects)
	apiMux.HandleFunc("GET /api/mission/agents", s.handleMissionAgents)
	apiMux.HandleFunc("GET /api/mission/activity", s.handleMissionActivity)
	apiMux.HandleFunc("GET /api/mission/alerts", s.handleMissionAlerts)
	apiMux.HandleFunc("GET /api/mission/worktrees", s.handleMissionWorktrees)
	apiMux.HandleFunc("GET /api/tmux/panes-tail", s.handleTmuxPanesTail)
	apiMux.HandleFunc("POST /api/tmux/release-control", s.handleTmuxReleaseControl)
	apiMux.HandleFunc("GET /api/environment", s.handleEnvironment)
	apiMux.HandleFunc("GET /api/kanban/teams", s.handleKanbanTeams)
	apiMux.HandleFunc("GET /api/kanban/board", s.handleKanbanBoard)
	apiMux.HandleFunc("GET /api/kanban/issue", s.handleKanbanIssue)
	apiMux.HandleFunc("GET /api/kanban/labels", s.handleKanbanLabels)
	apiMux.HandleFunc("GET /api/kanban/members", s.handleKanbanMembers)
	apiMux.HandleFunc("GET /api/kanban/project-counts", s.handleKanbanProjectCounts)
	apiMux.HandleFunc("POST /api/kanban/comment", s.handleKanbanComment)
	apiMux.HandleFunc("POST /api/kanban/create", s.handleKanbanCreate)
	apiMux.HandleFunc("POST /api/kanban/move", s.handleKanbanMove)
	apiMux.HandleFunc("POST /api/kanban/update", s.handleKanbanUpdate)
	apiMux.HandleFunc("GET /api/mission/prs", s.handleMissionPrs)
	apiMux.HandleFunc("GET /api/tokens/subscriptions", s.handleTokensSubscriptions)
	apiMux.HandleFunc("GET /api/tokens/usage", s.handleTokensUsage)
	apiMux.HandleFunc("POST /api/tokens/usage/collect", s.handleUsageCollect)
	apiMux.HandleFunc("GET /api/agent-settings", s.handleAgentSettingsGet)
	apiMux.HandleFunc("POST /api/agent-settings", s.handleAgentSettingsPost)
	apiMux.HandleFunc("GET /api/opencode-providers", s.handleOpenCodeProvidersGet)
	apiMux.HandleFunc("POST /api/opencode-providers", s.handleOpenCodeProvidersPost)
	apiMux.HandleFunc("GET /api/opencode-providers/endpoints", s.handleOpenCodeEndpointsGet)
	apiMux.HandleFunc("GET /api/updates", s.handleUpdatesGet)
	apiMux.HandleFunc("POST /api/updates/check", s.handleUpdatesCheckPost)
	apiMux.HandleFunc("GET /api/tools", s.handleToolsGet)
	apiMux.HandleFunc("GET /api/tools/inventory", s.handleInventoryGet)
	apiMux.HandleFunc("POST /api/tools/inventory", s.handleInventoryPost)
	rootMux := http.NewServeMux()
	rootMux.Handle("/api/", noStoreMiddleware(apiDispatch(apiMux)))
	rootMux.Handle("/api", noStoreMiddleware(http.HandlerFunc(handleAPINotFound)))
	if s.opts.WebFS != nil {
		rootMux.Handle("/", newSPAHandler(s.opts.WebFS))
	}
	return pathHygieneMiddleware(gzipMiddleware(rootMux))
}

// webhookEnabled is fail-closed and must be read before taking the DbWriter
// lock (never inside BEGIN IMMEDIATE).
func (s *Server) webhookEnabled() bool {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	return err == nil && settings.Integrations.Webhook
}

func runVersionProbe(ctx context.Context, path string) (string, error) {
	probeCtx, cancel := context.WithTimeout(ctx, 4*time.Second)
	defer cancel()
	cmd := exec.CommandContext(probeCtx, path, "--version")
	cmd.WaitDelay = 500 * time.Millisecond
	out, err := cmd.CombinedOutput()
	return string(out), err
}
