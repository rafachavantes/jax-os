package httpapi

import (
	"net/http"
	"os"
	"runtime"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

// Options carries every dependency the HTTP layer needs, so handlers never
// touch process globals and tests run fully isolated against t.TempDir().
type Options struct {
	DB              *db.DbHandle
	JaxosHome       string
	UserHome        string
	Env             *core.EnvSnapshot
	LookupEnv       func(string) (string, bool)
	HTTPClient      *http.Client
	Now             func() time.Time
	Cores           func() int
	Hostname        func() (string, error)
	ClaudeConfigDir string
	CodexHome       string
}

type Server struct {
	opts        Options
	ruleApplier *RuleFileApplier
}

// New applies production defaults for nil dependencies.
func New(opts Options) *Server {
	if opts.LookupEnv == nil {
		opts.LookupEnv = os.LookupEnv
	}
	if opts.Now == nil {
		opts.Now = time.Now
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
	return &Server{opts: opts, ruleApplier: newRuleFileApplier()}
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
	mux.HandleFunc("POST /api/mission", s.handleMissionStart)
	mux.HandleFunc("GET /api/mission/current", s.handleMissionCurrent)
	mux.HandleFunc("POST /api/mission/status", s.handleMissionStatus)
	mux.HandleFunc("POST /api/mission/milestone", s.handleMissionMilestone)
	mux.HandleFunc("POST /api/mission/finish", s.handleMissionFinish)
	mux.HandleFunc("GET /api/rules", s.handleRulesGet)
	mux.HandleFunc("POST /api/rules/canonical", s.handleRulesCanonical)
	mux.HandleFunc("POST /api/rules/exception", s.handleRulesException)
	mux.HandleFunc("POST /api/rules/apply", s.handleRulesApply)
	return noStoreMiddleware(mux)
}

// webhookEnabled is fail-closed and must be read before taking the DbWriter
// lock (never inside BEGIN IMMEDIATE).
func (s *Server) webhookEnabled() bool {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	return err == nil && settings.Integrations.Webhook
}
