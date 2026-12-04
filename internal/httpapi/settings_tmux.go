package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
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
		if s.settingsUpdateErrHook != nil {
			s.settingsUpdateErrHook(err)
		}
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

func hasAllTopSettingKeys(body map[string]json.RawMessage) bool {
	for _, key := range core.TopSettingKeys {
		if _, ok := body[key]; !ok {
			return false
		}
	}
	return true
}

// handleSettingsPut is the unified 7-step contract shared 1:1 with the TS route:
// same-origin -> capped bytes -> UTF-8/BOM -> syntax+depth -> top-level object ->
// duplicate keys -> serialized read/merge/write/audit inside BEGIN IMMEDIATE.
func (s *Server) handleSettingsPut(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readBodyCapped(r, smallJSONCap)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	if err := core.ValidateSettingsJSON(raw); err != nil {
		writeErr(w, http.StatusOK, "invalid JSON")
		return
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	if err := core.RejectDuplicateJSONKeys(raw); err != nil {
		writeErr(w, http.StatusOK, "settings-malformed")
		return
	}
	body, err := core.DecodeStrictObject(raw)
	if err != nil {
		writeErr(w, http.StatusOK, "settings-malformed")
		return
	}
	validated, err := db.UpdateGeneralSettings(
		r.Context(), s.opts.DB.Writer(), s.opts.JaxosHome, s.opts.UserHome, s.opts.Now(),
		func(current core.GeneralSettings, readErr error) (core.GeneralSettings, error) {
			if s.settingsAfterReadHook != nil {
				s.settingsAfterReadHook()
			}
			base := current
			switch {
			case errors.Is(readErr, core.ErrSettingsUnreadable):
				return core.GeneralSettings{}, core.ErrSettingsUnreadable
			case errors.Is(readErr, core.ErrSettingsMalformed):
				// The Geral form repairs a malformed file only with a full 6-key payload.
				if !hasAllTopSettingKeys(body) {
					return core.GeneralSettings{}, core.ErrSettingsMalformed
				}
				base = core.DefaultSettings(s.opts.UserHome)
			case readErr != nil:
				return core.GeneralSettings{}, readErr
			}
			return core.MergeSettingsPutBody(base, body, s.opts.UserHome)
		})
	if err != nil {
		if s.settingsUpdateErrHook != nil {
			s.settingsUpdateErrHook(err)
		}
		switch {
		case errors.Is(err, core.ErrSettingsUnreadable):
			writeErr(w, http.StatusOK, "settings-unreadable")
		case errors.Is(err, core.ErrSettingsMalformed):
			writeErr(w, http.StatusOK, "settings-malformed")
		case errors.Is(err, db.ErrSettingsAuditUnavailable):
			writeErr(w, http.StatusOK, "settings-audit-unavailable")
		case errors.Is(err, db.ErrSettingsAuditFailed):
			writeErr(w, http.StatusOK, "settings-audit-failed")
		case errors.Is(err, core.ErrInvalidJSON):
			writeErr(w, http.StatusOK, "invalid JSON")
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
