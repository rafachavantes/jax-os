package httpapi

import (
	"context"
	"encoding/json"
	"net/http"
	"strconv"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

func (s *Server) classifierEnabled() bool {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	return err == nil && settings.Integrations.Classifier
}

func (s *Server) sessionNames(ctx context.Context) map[string]string {
	names, err := s.sessionNamesCache.GetOrCompute(ctx, "names", func(context.Context) (map[string]string, error) {
		return db.ReadSessionNames(s.opts.UserHome), nil
	})
	if err != nil || names == nil {
		return map[string]string{}
	}
	return names
}

func sessionNameOf(names map[string]string, row core.WorkflowEventRow) string {
	if row.HarnessSession == nil {
		return ""
	}
	return names[*row.HarnessSession]
}

func (s *Server) handleWorkflowEventsGet(w http.ResponseWriter, r *http.Request) {
	query := r.URL.Query()
	if query.Get("pending") != "1" {
		writeErr(w, http.StatusOK, "pending=1 required")
		return
	}
	limit := 50
	if n, err := strconv.Atoi(query.Get("limit")); err == nil && n > 0 {
		if n > core.WorkflowLimitPollMax {
			n = core.WorkflowLimitPollMax
		}
		limit = n
	}
	rows, err := db.ListPendingWorkflowEvents(r.Context(), s.opts.DB.Reader(), limit)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	names := map[string]string{}
	for _, row := range rows {
		if row.HarnessSession != nil {
			names = s.sessionNames(r.Context())
			break
		}
	}
	viewer := s.opts.Env.Get("TTYD_RO_URL")
	bodies := make([]workflow.ForwardBody, 0, len(rows))
	for _, row := range rows {
		bodies = append(bodies, workflow.ToForwardBody(row, viewer, sessionNameOf(names, row)))
	}
	writeOK(w, bodies)
}

func (s *Server) handleWorkflowEventsPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, core.WorkflowRequestBytes)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	var decoded any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		writeErr(w, http.StatusOK, "invalid event: input rejected")
		return
	}
	body, _ := decoded.(map[string]any)
	event, err := workflow.ParseIngress(body)
	if err != nil {
		writeErr(w, http.StatusOK, "invalid event: "+err.Error())
		return
	}
	if event.Emitter == "jaxos" {
		writeErr(w, http.StatusOK, "emitter jaxos is internal")
		return
	}
	webhookEnabled := s.webhookEnabled()
	row, err := db.InsertWorkflowEvent(r.Context(), s.opts.DB.Writer(), event, webhookEnabled, s.classifierEnabled(), s.opts.Now())
	if err != nil {
		if err.Error() == db.RunAlreadyFinished {
			writeErr(w, http.StatusConflict, err.Error())
			return
		}
		writeErr(w, http.StatusOK, core.RedactSecrets(err.Error()))
		return
	}
	if event.Type == "turn-started" || event.Type == "turn-stopped" {
		s.hubDataCache.Invalidate("hub")
		s.publishMissionChange()
	}
	data := map[string]any{"id": row.ID, "ts": row.Ts, "delivery": row.Delivery}
	if row.Delivery != "pending" {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "forwarded": false, "data": data})
		return
	}
	target, ok := workflow.ResolveWebhookTarget(s.opts.JaxosHome, s.opts.LookupEnv, webhookEnabled)
	if !ok {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "forwarded": false, "data": data})
		return
	}
	names := map[string]string{}
	if row.HarnessSession != nil {
		names = s.sessionNames(r.Context())
	}
	bodyBytes, err := json.Marshal(workflow.ToForwardBody(row, s.opts.Env.Get("TTYD_RO_URL"), sessionNameOf(names, row)))
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "forwarded": false, "data": data})
		return
	}
	forwarded := workflow.ForwardNotification(r.Context(), s.opts.WorkflowWebhookClient, bodyBytes, target)
	if forwarded.OK {
		if _, err := db.MarkWorkflowEventsDelivered(r.Context(), s.opts.DB.Writer(), []int64{row.ID}, s.opts.Now()); err == nil {
			data["delivery"] = "delivered"
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "forwarded": forwarded.OK, "data": data})
}

func (s *Server) handleWorkflowEventsAck(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, core.WorkflowRequestBytes)
	if !ok {
		return
	}
	rawIDs, present := obj["ids"]
	if !present {
		writeErr(w, http.StatusOK, "ids must be 1-100 positive integers")
		return
	}
	var items []json.RawMessage
	if err := json.Unmarshal(rawIDs, &items); err != nil || len(items) == 0 || len(items) > core.WorkflowLimitAckMax {
		writeErr(w, http.StatusOK, "ids must be 1-100 positive integers")
		return
	}
	ids := make([]int64, 0, len(items))
	for _, item := range items {
		id, ok := decodeStrictSafeInt(item)
		if !ok || id <= 0 {
			writeErr(w, http.StatusOK, "ids must be 1-100 positive integers")
			return
		}
		ids = append(ids, int64(id))
	}
	acked, err := db.MarkWorkflowEventsDelivered(r.Context(), s.opts.DB.Writer(), ids, s.opts.Now())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, map[string]int{"acked": acked})
}

func (s *Server) handleWorkflowEventsClassify(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, core.WorkflowRequestBytes)
	if !ok {
		return
	}
	id, ok := decodeStrictSafeInt(obj["id"])
	if !ok || id <= 0 {
		writeErr(w, http.StatusOK, "id must be a positive integer")
		return
	}
	var outcome db.ClassifyOutcome
	switch {
	case keysExactly(obj, "id", "capsule_status"):
		status, ok := decodeStrictString(obj["capsule_status"])
		if !ok || status == "unknown" || !validCapsuleStatus(status) {
			writeErr(w, http.StatusOK, "capsule_status not allowed")
			return
		}
		outcome.Status = status
	case keysExactly(obj, "id", "failed"):
		failed, ok := decodeStrictBool(obj["failed"])
		if !ok || !failed {
			writeErr(w, http.StatusOK, "body must be {id, capsule_status}, {id, failed: true}, or {id, indeterminate: true}")
			return
		}
		outcome.Failed = true
	case keysExactly(obj, "id", "indeterminate"):
		indeterminate, ok := decodeStrictBool(obj["indeterminate"])
		if !ok || !indeterminate {
			writeErr(w, http.StatusOK, "body must be {id, capsule_status}, {id, failed: true}, or {id, indeterminate: true}")
			return
		}
		outcome.Indeterminate = true
	default:
		writeErr(w, http.StatusOK, "body must be {id, capsule_status}, {id, failed: true}, or {id, indeterminate: true}")
		return
	}
	settled, err := db.ClassifyDeferredWorkflowEvent(r.Context(), s.opts.DB.Writer(), int64(id), outcome)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, map[string]bool{"settled": settled})
}

func validCapsuleStatus(status string) bool {
	switch status {
	case "done", "needs_input", "waiting", "blocked":
		return true
	}
	return false
}

func (s *Server) handleWorkflowEventsDeferred(w http.ResponseWriter, r *http.Request) {
	events, err := db.ListDeferredWorkflowEvents(r.Context(), s.opts.DB.Reader(), 20)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, events)
}

func (s *Server) handleWorkflowSessionsPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, core.WorkflowRequestBytes)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	var decoded any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		writeErr(w, http.StatusOK, "invalid session: input rejected")
		return
	}
	body, _ := decoded.(map[string]any)
	session, err := workflow.ParseSessionBody(body)
	if err != nil {
		writeErr(w, http.StatusOK, "invalid session: "+err.Error())
		return
	}
	if err := db.UpsertWorkflowSession(r.Context(), s.opts.DB.Writer(), session, s.opts.Now()); err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, session)
}
