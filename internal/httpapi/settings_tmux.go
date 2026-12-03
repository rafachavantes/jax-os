package httpapi

import (
	"context"
	"errors"
	"io"
	"net/http"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

type settingsOKResponse struct {
	OK                    bool                       `json:"ok"`
	Data                  core.GeneralSettings       `json:"data"`
	WebhookConfigured     bool                       `json:"webhookConfigured"`
	CredentialsConfigured core.CredentialsConfigured `json:"credentialsConfigured"`
	EnvFileState          core.EnvFileState          `json:"envFileState"`
}

func (s *Server) settingsResponse(data core.GeneralSettings) settingsOKResponse {
	return settingsOKResponse{
		OK:                    true,
		Data:                  data,
		WebhookConfigured:     core.WebhookConfiguredWith(s.opts.JaxosHome, s.opts.LookupEnv),
		CredentialsConfigured: core.NativeCredentialsConfigured(s.opts.UserHome, s.opts.Env.Get("OPENCODE_GO_API_KEY"), s.opts.Now().UnixMilli()),
		EnvFileState:          core.EnvFileStatus(s.opts.JaxosHome),
	}
}

func (s *Server) handleSettingsGet(w http.ResponseWriter, r *http.Request) {
	data, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	if err != nil {
		switch {
		case errors.Is(err, core.ErrSettingsUnreadable):
			writeErr(w, http.StatusOK, "settings-unreadable")
		case errors.Is(err, core.ErrSettingsMalformed):
			writeErr(w, http.StatusOK, "settings-malformed")
		default:
			writeCollectorErr(w, err)
		}
		return
	}
	writeJSON(w, http.StatusOK, s.settingsResponse(data))
}

func (s *Server) handleSettingsPut(w http.ResponseWriter, r *http.Request) {
	body, ok := readJSONObject(w, r, smallJSONCap)
	if !ok {
		return
	}
	current, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	var base core.GeneralSettings
	switch {
	case errors.Is(err, core.ErrSettingsUnreadable):
		writeErr(w, http.StatusOK, "settings-unreadable")
		return
	case errors.Is(err, core.ErrSettingsMalformed):
		base = core.DefaultSettings(s.opts.UserHome)
	case err != nil:
		writeCollectorErr(w, err)
		return
	default:
		base = current
	}
	validated, err := core.MergeSettingsPutBody(base, body, s.opts.UserHome)
	if err != nil {
		writeErr(w, http.StatusOK, "settings-malformed")
		return
	}
	if err := db.WriteGeneralSettings(r.Context(), s.opts.DB.Writer(), s.opts.JaxosHome, validated, s.opts.Now()); err != nil {
		switch {
		case errors.Is(err, db.ErrSettingsAuditUnavailable):
			writeErr(w, http.StatusOK, "settings-audit-unavailable")
		case errors.Is(err, db.ErrSettingsAuditFailed):
			writeErr(w, http.StatusOK, "settings-audit-failed")
		default:
			writeCollectorErr(w, err)
		}
		return
	}
	writeJSON(w, http.StatusOK, s.settingsResponse(validated))
}

type tmuxConfigData struct {
	Configured bool   `json:"configured"`
	Reachable  bool   `json:"reachable"`
	RoURL      string `json:"roUrl,omitempty"`
	RwURL      string `json:"rwUrl,omitempty"`
}

func (s *Server) handleTmuxConfig(w http.ResponseWriter, r *http.Request) {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	if err != nil || !settings.Integrations.Ttyd {
		writeOK(w, tmuxConfigData{})
		return
	}
	roURL := s.opts.Env.Get("TTYD_RO_URL")
	rwURL := s.opts.Env.Get("TTYD_RW_URL")
	data := tmuxConfigData{}
	if roURL != "" && rwURL != "" {
		data = tmuxConfigData{Configured: true, RoURL: roURL, RwURL: rwURL}
		ctx, cancel := context.WithTimeout(r.Context(), 800*time.Millisecond)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, roURL, nil)
		if err == nil {
			if resp, err := s.opts.HTTPClient.Do(req); err == nil {
				data.Reachable = resp.StatusCode >= 200 && resp.StatusCode < 300
				_, _ = io.Copy(io.Discard, resp.Body)
				_ = resp.Body.Close()
			}
		}
	}
	writeOK(w, data)
}
