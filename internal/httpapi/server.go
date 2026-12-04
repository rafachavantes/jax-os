package httpapi

import (
	"context"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"time"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/executions"
	"github.com/rafachavantes/jax-os/internal/files"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/integrations"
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
	WorkflowRepoRoot      string
	WorkflowCodexSnapshot func(context.Context) (*core.CodexSnapshot, error)
	WorkflowTmuxPanes     func(context.Context) ([]host.LivePane, error)
	WorkflowCodexEnabled  func() bool
	WorkflowCodexPresent  func() bool
	WorkflowWebhookClient *http.Client

	UsageCollector *usage.Collector
}

type Server struct {
	opts                  Options
	ruleApplier           *RuleFileApplier
	filesIndexCache       *core.SingleFlightCache[string, files.IndexResult]
	projectsCache         *core.SingleFlightCache[string, host.ProjectScan]
	sessionNamesCache     *core.SingleFlightCache[string, map[string]string]
	codexOwnerCache       *core.SingleFlightCache[string, string]
	hubLiveCache          *core.SingleFlightCache[string, hubLiveSources]
	inspectionCoordinator *executions.Coordinator
	hostRunner            host.CmdRunner
	pkgObserver           *host.PackageObserver
	envRuntime            *host.EnvironmentRuntime
	linearClient          *integrations.LinearClient
	subsCollector         *integrations.SubscriptionCollector
	openRouterClient      *integrations.OpenRouterClient
	usageCollector        *usage.Collector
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
	if opts.WorkflowRepoRoot == "" {
		if wd, err := os.Getwd(); err == nil {
			opts.WorkflowRepoRoot = wd
		}
	}
	if opts.WorkflowWebhookClient == nil {
		opts.WorkflowWebhookClient = &http.Client{}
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
		inspectionCoordinator: executions.NewCoordinator(),
		hostRunner:            opts.Runner,
		linearClient:          opts.LinearClient,
		subsCollector:         opts.Subscriptions,
		openRouterClient:      opts.OpenRouterClient,
		usageCollector:        opts.UsageCollector,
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
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/health", s.handleHealth)
	mux.HandleFunc("GET /api/audit", s.handleAudit)
	mux.HandleFunc("GET /api/settings", s.handleSettingsGet)
	mux.HandleFunc("PUT /api/settings", s.handleSettingsPut)
	mux.HandleFunc("GET /api/tmux/config", s.handleTmuxConfig)
	mux.HandleFunc("GET /api/mission/settings", s.handleMissionSettingsGet)
	mux.HandleFunc("POST /api/mission/settings", s.handleMissionSettingsPost)
	mux.HandleFunc("POST /api/mission/prefs", s.handleMissionPrefsPost)
	mux.HandleFunc("GET /api/mission/cockpit-prefs", s.handleCockpitPrefsGet)
	mux.HandleFunc("POST /api/mission/cockpit-prefs", s.handleCockpitPrefsPost)
	mux.HandleFunc("GET /api/workflow/afk", s.handleWorkflowAfkGet)
	mux.HandleFunc("POST /api/workflow/afk", s.handleWorkflowAfkPost)
	mux.HandleFunc("GET /api/workflow/events", s.handleWorkflowEventsGet)
	mux.HandleFunc("POST /api/workflow/events", s.handleWorkflowEventsPost)
	mux.HandleFunc("POST /api/workflow/events/ack", s.handleWorkflowEventsAck)
	mux.HandleFunc("POST /api/workflow/events/classify", s.handleWorkflowEventsClassify)
	mux.HandleFunc("GET /api/workflow/events/deferred", s.handleWorkflowEventsDeferred)
	mux.HandleFunc("POST /api/workflow/sessions", s.handleWorkflowSessionsPost)
	mux.HandleFunc("POST /api/workflow/answer", s.handleWorkflowAnswerPost)
	mux.HandleFunc("POST /api/workflow/cancel", s.handleWorkflowCancelPost)
	mux.HandleFunc("POST /api/workflow/dispatch", s.handleWorkflowDispatchPost)
	mux.HandleFunc("POST /api/workflow/staleness-check", s.handleWorkflowStalenessCheckPost)
	mux.HandleFunc("GET /api/mission/hub", s.handleMissionHubGet)
	mux.HandleFunc("GET /api/tmux/target", s.handleTmuxTargetGet)
	mux.HandleFunc("POST /api/tmux/take-control", s.handleTmuxTakeControlPost)
	mux.HandleFunc("GET /api/executions", s.handleExecutionsGet)
	mux.HandleFunc("GET /api/executions/inspection", s.handleExecutionsInspectionGet)
	mux.HandleFunc("POST /api/mission", s.handleMissionStart)
	mux.HandleFunc("GET /api/mission/current", s.handleMissionCurrent)
	mux.HandleFunc("POST /api/mission/status", s.handleMissionStatus)
	mux.HandleFunc("POST /api/mission/milestone", s.handleMissionMilestone)
	mux.HandleFunc("POST /api/mission/finish", s.handleMissionFinish)
	mux.HandleFunc("GET /api/rules", s.handleRulesGet)
	mux.HandleFunc("POST /api/rules/canonical", s.handleRulesCanonical)
	mux.HandleFunc("POST /api/rules/exception", s.handleRulesException)
	mux.HandleFunc("POST /api/rules/apply", s.handleRulesApply)
	mux.HandleFunc("GET /api/files/tree", s.handleFilesTree)
	mux.HandleFunc("GET /api/files/read", s.handleFilesRead)
	mux.HandleFunc("GET /api/files/raw", s.handleFilesRaw)
	mux.HandleFunc("GET /api/files/download", s.handleFilesDownload)
	mux.HandleFunc("GET /api/files/zip", s.handleFilesZip)
	mux.HandleFunc("GET /api/files/search", s.handleFilesSearch)
	mux.HandleFunc("GET /api/files/content-search", s.handleFilesContentSearch)
	mux.HandleFunc("GET /api/files/index", s.handleFilesIndex)
	mux.HandleFunc("POST /api/files/write", s.handleFilesWrite)
	mux.HandleFunc("POST /api/files/create", s.handleFilesCreate)
	mux.HandleFunc("POST /api/files/rename", s.handleFilesRename)
	mux.HandleFunc("POST /api/files/delete", s.handleFilesDelete)
	mux.HandleFunc("POST /api/files/trash/restore", s.handleFilesTrashRestore)
	mux.HandleFunc("POST /api/files/upload", s.handleFilesUpload)
	mux.HandleFunc("GET /api/mission/projects", s.handleMissionProjects)
	mux.HandleFunc("GET /api/mission/agents", s.handleMissionAgents)
	mux.HandleFunc("GET /api/mission/activity", s.handleMissionActivity)
	mux.HandleFunc("GET /api/mission/alerts", s.handleMissionAlerts)
	mux.HandleFunc("GET /api/mission/worktrees", s.handleMissionWorktrees)
	mux.HandleFunc("GET /api/tmux/panes-tail", s.handleTmuxPanesTail)
	mux.HandleFunc("POST /api/tmux/release-control", s.handleTmuxReleaseControl)
	mux.HandleFunc("GET /api/environment", s.handleEnvironment)
	mux.HandleFunc("GET /api/kanban/teams", s.handleKanbanTeams)
	mux.HandleFunc("GET /api/kanban/board", s.handleKanbanBoard)
	mux.HandleFunc("GET /api/kanban/issue", s.handleKanbanIssue)
	mux.HandleFunc("GET /api/kanban/labels", s.handleKanbanLabels)
	mux.HandleFunc("GET /api/kanban/members", s.handleKanbanMembers)
	mux.HandleFunc("GET /api/kanban/project-counts", s.handleKanbanProjectCounts)
	mux.HandleFunc("POST /api/kanban/comment", s.handleKanbanComment)
	mux.HandleFunc("POST /api/kanban/create", s.handleKanbanCreate)
	mux.HandleFunc("POST /api/kanban/move", s.handleKanbanMove)
	mux.HandleFunc("POST /api/kanban/update", s.handleKanbanUpdate)
	mux.HandleFunc("GET /api/mission/prs", s.handleMissionPrs)
	mux.HandleFunc("GET /api/tokens/subscriptions", s.handleTokensSubscriptions)
	mux.HandleFunc("GET /api/tokens/usage", s.handleTokensUsage)
	mux.HandleFunc("POST /api/tokens/usage/collect", s.handleUsageCollect)
	mux.HandleFunc("GET /api/agent-settings", s.handleAgentSettingsGet)
	mux.HandleFunc("POST /api/agent-settings", s.handleAgentSettingsPost)
	mux.HandleFunc("GET /api/opencode-providers", s.handleOpenCodeProvidersGet)
	mux.HandleFunc("POST /api/opencode-providers", s.handleOpenCodeProvidersPost)
	mux.HandleFunc("GET /api/opencode-providers/endpoints", s.handleOpenCodeEndpointsGet)
	mux.HandleFunc("GET /api/tools", s.handleToolsGet)
	mux.HandleFunc("GET /api/tools/inventory", s.handleInventoryGet)
	mux.HandleFunc("POST /api/tools/inventory", s.handleInventoryPost)
	return noStoreMiddleware(mux)
}

// webhookEnabled is fail-closed and must be read before taking the DbWriter
// lock (never inside BEGIN IMMEDIATE).
func (s *Server) webhookEnabled() bool {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	return err == nil && settings.Integrations.Webhook
}
