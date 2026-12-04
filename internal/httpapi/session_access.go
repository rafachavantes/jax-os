package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

func (s *Server) sessionAccessConfig() workflow.SessionAccessConfig {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	if err != nil || !settings.Integrations.Ttyd {
		return workflow.SessionAccessConfig{}
	}
	return workflow.SessionAccessConfig{
		Enabled: true,
		RoURL:   s.opts.Env.Get("TTYD_RO_URL"),
		RwURL:   s.opts.Env.Get("TTYD_RW_URL"),
	}
}

func (s *Server) sessionAccessDeps() workflow.SessionAccessDeps {
	mapPanes := func(project string, live workflow.SessionAccessLive, nowMs int64) []workflow.AccessPane {
		panes, err := db.GetProjectPanes(context.Background(), s.opts.DB.Reader(), project, db.LiveSnapshot{
			PaneIDs: live.PaneIDs, Incarnation: live.Incarnation,
			PaneCommands: map[string]string{}, PaneDead: map[string]bool{},
		}, nowMs, nil, nil)
		if err != nil {
			return nil
		}
		out := make([]workflow.AccessPane, 0, len(panes))
		for _, pane := range panes {
			out = append(out, workflow.AccessPane{
				Pane: pane.Pane, TmuxIncarnation: pane.TmuxIncarnation,
				Live: pane.Live, HarnessSession: pane.HarnessSession, Runtime: pane.Runtime,
			})
		}
		return out
	}
	mapSeats := func(panes []workflow.AccessPane, codex []workflow.AccessCodexSession) []workflow.AccessSeat {
		hubPanes := make([]db.HubPane, 0, len(panes))
		for _, pane := range panes {
			hubPanes = append(hubPanes, db.HubPane{
				Pane: pane.Pane, TmuxIncarnation: pane.TmuxIncarnation, Live: pane.Live,
				HarnessSession: pane.HarnessSession, Runtime: pane.Runtime,
			})
		}
		codexSessions := make([]db.HubCodexSession, 0, len(codex))
		for _, session := range codex {
			codexSessions = append(codexSessions, db.HubCodexSession{ThreadID: session.ThreadID})
		}
		seats := db.SessionSeats(hubPanes, codexSessions)
		out := make([]workflow.AccessSeat, 0, len(seats))
		for _, seat := range seats {
			refs := make([]workflow.AccessPaneRef, 0, len(seat.Panes))
			for _, ref := range seat.Panes {
				refs = append(refs, workflow.AccessPaneRef{Pane: ref.Pane, TmuxIncarnation: ref.TmuxIncarnation})
			}
			out = append(out, workflow.AccessSeat{SessionID: seat.SessionID, Transport: seat.Transport, Panes: refs})
		}
		return out
	}
	return workflow.SessionAccessDeps{
		Collect: func(ctx context.Context) (workflow.SessionAccessSnapshot, error) {
			return workflow.CollectSessionAccessSnapshot(ctx, s.hostRunner)
		},
		ProjectPanes: mapPanes,
		SessionSeats: mapSeats,
		Config:       s.sessionAccessConfig,
		Now:          func() int64 { return s.opts.Now().UnixMilli() },
		CodexEnabled: s.codexEnabled,
		CodexSnapshot: func(ctx context.Context, timeoutMs int64) (*core.CodexSnapshot, error) {
			if s.opts.WorkflowCodexSnapshot != nil {
				return s.opts.WorkflowCodexSnapshot(ctx)
			}
			return workflow.CollectCodexSnapshot(ctx, workflow.CodexSnapshotOptions{
				CodexHome: s.opts.CodexHome, OwnerCache: s.codexOwnerCache, Runner: s.hostRunner,
				Now: s.opts.Now, Timeout: time.Duration(timeoutMs) * time.Millisecond,
			})
		},
		CodexSessions: func(project string, snapshot *core.CodexSnapshot, nowMs int64) []workflow.AccessCodexSession {
			result, err := db.GetCodexSessions(context.Background(), s.opts.DB.Reader(), project, snapshot, nowMs)
			if err != nil {
				return nil
			}
			out := make([]workflow.AccessCodexSession, 0, len(result.Sessions))
			for _, session := range result.Sessions {
				out = append(out, workflow.AccessCodexSession{ThreadID: session.ThreadID})
			}
			return out
		},
	}
}

func writeSessionAccessFailure(w http.ResponseWriter, err error) {
	code := workflow.SessionAccessSourceFailure
	var accessErr *workflow.SessionAccessError
	if errors.As(err, &accessErr) {
		code = accessErr.Code
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": false, "code": code, "error": workflow.SessionAccessErrorText[code]})
}

func (s *Server) handleTmuxTargetGet(w http.ResponseWriter, r *http.Request) {
	query, ok := workflow.ParseTargetQuery(r.URL)
	if !ok {
		writeSessionAccessFailure(w, workflow.FailSessionAccess(workflow.SessionAccessInvalidSelector))
		return
	}
	resolved, err := workflow.ResolveSessionAccess(r.Context(), query.Selector, query.Expected, s.sessionAccessDeps())
	if err != nil {
		writeSessionAccessFailure(w, err)
		return
	}
	writeOK(w, resolved)
}

func (s *Server) handleTmuxTakeControlPost(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, smallJSONCap)
	if !ok {
		return
	}
	parsed, ok := workflow.ParseTakeControlBody(obj)
	if !ok {
		writeJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "invalid payload"})
		return
	}
	if parsed.Kind == "exact" {
		config := s.sessionAccessConfig()
		resolved, err := workflow.ResolveSessionAccess(r.Context(), parsed.Selector, &parsed.Expected, s.sessionAccessDeps())
		if err != nil {
			writeSessionAccessFailure(w, err)
			return
		}
		taken, err := workflow.TakenSessionAccess(resolved, config)
		if err != nil {
			writeSessionAccessFailure(w, err)
			return
		}
		payload := map[string]any{
			"ts": core.FormatTS(s.opts.Now()), "kind": "take-control",
			"session":  resolved.SessionName,
			"selector": parsed.Selector.Kind,
			"target":   resolved.Expected.Target, "targetIncarnation": resolved.Expected.Incarnation,
		}
		if parsed.Selector.Kind == "card" {
			payload["project"] = parsed.Selector.Project
			payload["pane"] = parsed.Selector.Pane
			payload["incarnation"] = parsed.Selector.Incarnation
			if parsed.Selector.HarnessSession != nil {
				payload["harnessSession"] = *parsed.Selector.HarnessSession
			} else {
				payload["harnessSession"] = nil
			}
		}
		if _, err := db.InsertMutation(r.Context(), s.opts.DB.Writer(), payload, s.opts.Now()); err != nil {
			writeJSON(w, http.StatusOK, map[string]any{
				"ok": false, "code": "audit-unavailable", "effect": "not-applied",
				"audit": "unavailable", "error": "control record unavailable",
			})
			return
		}
		writeOK(w, taken)
		return
	}
	var legacy struct {
		Session *string `json:"session"`
	}
	if rawSession, present := obj["session"]; present {
		var value string
		if err := json.Unmarshal(rawSession, &value); err == nil {
			legacy.Session = &value
		}
	}
	if legacy.Session == nil || *legacy.Session == "" || len(*legacy.Session) > 256 || hasControlRunes(*legacy.Session, 0x1f) {
		writeJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "invalid payload"})
		return
	}
	scan, _, err := s.scanProjects(r.Context())
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "session not found"})
		return
	}
	agents, err := host.GetAgents(r.Context(), s.hostRunner, scan.Projects)
	exists := false
	if err == nil {
		for _, agent := range agents {
			if agent.Session == *legacy.Session {
				exists = true
				break
			}
		}
	}
	if !exists {
		writeJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "session not found"})
		return
	}
	if _, err := db.InsertMutation(r.Context(), s.opts.DB.Writer(), map[string]any{
		"ts": core.FormatTS(s.opts.Now()), "kind": "take-control", "session": *legacy.Session,
	}, s.opts.Now()); err != nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok": false, "code": "audit-unavailable", "effect": "not-applied",
			"audit": "unavailable", "error": "control record unavailable",
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}
