package httpapi

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"unicode/utf16"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/integrations"
)

const (
	linearCommentJSONCap = 256 * 1024
	linearCommentCap     = 32 * 1024
	linearIDCap          = 256
	linearTitleCap       = 255
	linearLabelsMax      = 100
	linearPreviewUnits   = 200
)

var linearPatchKinds = map[string]string{
	"priority":    "linear-priority",
	"assigneeId":  "linear-assignee",
	"labelIds":    "linear-label",
	"title":       "linear-title",
	"description": "linear-description",
}

func (s *Server) linearEnabled() bool {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	return err == nil && settings.Integrations.Linear
}

func isJSONNull(raw json.RawMessage) bool {
	return string(bytes.TrimSpace(raw)) == "null"
}

func decodeLinearStringArray(raw json.RawMessage, cap int) ([]string, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, false
	}
	var items []json.RawMessage
	if err := json.Unmarshal(trimmed, &items); err != nil {
		return nil, false
	}
	out := make([]string, 0, len(items))
	for _, item := range items {
		value, ok := decodeStrictString(item)
		if !ok || !boundedTextRaw(value, cap) {
			return nil, false
		}
		out = append(out, value)
	}
	return out, true
}

func previewText(body string) string {
	units := utf16.Encode([]rune(body))
	if len(units) > linearPreviewUnits {
		return string(utf16.Decode(units[:linearPreviewUnits])) + "…"
	}
	return body
}

func mapLinearMutationError(err error) error {
	if err == nil {
		return nil
	}
	var rejected *integrations.LinearRejectedError
	if errors.Is(err, integrations.ErrLinearNoKey) || errors.As(err, &rejected) {
		return &db.MutationRejectedError{Message: err.Error()}
	}
	return err
}

func (s *Server) handleKanbanTeams(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	teams, err := s.linearClient.GetTeams(r.Context())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, teams)
}

func (s *Server) handleKanbanProjectCounts(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	counts, err := s.linearClient.GetProjectCounts(r.Context())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, counts)
}

func (s *Server) teamParam(w http.ResponseWriter, r *http.Request) (string, bool) {
	team := r.URL.Query().Get("team")
	if team == "" {
		writeErr(w, http.StatusOK, "missing team")
		return "", false
	}
	if !boundedTextRaw(team, linearIDCap) {
		writeErr(w, http.StatusOK, "invalid payload")
		return "", false
	}
	return team, true
}

func (s *Server) handleKanbanBoard(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	team, ok := s.teamParam(w, r)
	if !ok {
		return
	}
	board, err := s.linearClient.GetBoard(r.Context(), team)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, board)
}

func (s *Server) handleKanbanLabels(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	team, ok := s.teamParam(w, r)
	if !ok {
		return
	}
	labels, err := s.linearClient.GetLabels(r.Context(), team)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, labels)
}

func (s *Server) handleKanbanMembers(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	team, ok := s.teamParam(w, r)
	if !ok {
		return
	}
	members, err := s.linearClient.GetMembers(r.Context(), team)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, members)
}

func (s *Server) handleKanbanIssue(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	id := r.URL.Query().Get("id")
	if id == "" {
		writeErr(w, http.StatusOK, "missing id")
		return
	}
	if !boundedTextRaw(id, linearIDCap) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	detail, err := s.linearClient.GetIssueDetail(r.Context(), id)
	if err != nil {
		if errors.Is(err, integrations.ErrIssueNotFound) {
			writeJSON(w, http.StatusOK, map[string]any{
				"ok": false, "error": "issue-not-found", "code": "issue-not-found",
			})
			return
		}
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, detail)
}

func (s *Server) handleKanbanComment(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	obj, ok := readJSONObject(w, r, linearCommentJSONCap)
	if !ok {
		return
	}
	issueID, issueOK := decodeStrictString(obj["issueId"])
	body, bodyOK := decodeStrictString(obj["body"])
	if !issueOK || !boundedTextRaw(issueID, linearIDCap) || !bodyOK ||
		!boundedTextRaw(body, linearCommentCap) || core.TrimJSWhitespace(body) == "" {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": "linear-comment",
		"issueId": issueID, "preview": previewText(body),
	}, func() (bool, error) {
		return true, mapLinearMutationError(s.linearClient.CreateComment(r.Context(), issueID, body))
	}, nil, nil, s.opts.Now())
	if out.OK {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
		return
	}
	writeJSON(w, http.StatusOK, mutationFailureBody(out))
}

func (s *Server) handleKanbanCreate(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	obj, ok := readJSONObject(w, r, linearCommentJSONCap)
	if !ok {
		return
	}
	teamID, teamOK := decodeStrictString(obj["teamId"])
	title, titleOK := decodeStrictString(obj["title"])
	if !teamOK || !boundedTextRaw(teamID, linearIDCap) || !titleOK || !boundedTextRaw(title, linearTitleCap) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	input := map[string]any{"teamId": teamID, "title": title}
	if raw, exists := obj["description"]; exists {
		description, ok := decodeStrictString(raw)
		if !ok || len(description) > linearCommentCap {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		input["description"] = description
	}
	if raw, exists := obj["projectId"]; exists {
		if isJSONNull(raw) {
			input["projectId"] = nil
		} else {
			value, ok := decodeStrictString(raw)
			if !ok || !boundedTextRaw(value, linearIDCap) {
				writeErr(w, http.StatusOK, "invalid payload")
				return
			}
			input["projectId"] = value
		}
	}
	if raw, exists := obj["stateId"]; exists {
		value, ok := decodeStrictString(raw)
		if !ok || !boundedTextRaw(value, linearIDCap) {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		input["stateId"] = value
	}
	if raw, exists := obj["priority"]; exists {
		value, ok := decodeStrictSafeInt(raw)
		if !ok || value < 0 || value > 4 {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		input["priority"] = value
	}
	if raw, exists := obj["assigneeId"]; exists {
		if isJSONNull(raw) {
			input["assigneeId"] = nil
		} else {
			value, ok := decodeStrictString(raw)
			if !ok || !boundedTextRaw(value, linearIDCap) {
				writeErr(w, http.StatusOK, "invalid payload")
				return
			}
			input["assigneeId"] = value
		}
	}
	if raw, exists := obj["labelIds"]; exists {
		values, ok := decodeLinearStringArray(raw, linearIDCap)
		if !ok || len(values) > linearLabelsMax {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		input["labelIds"] = values
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": "linear-issue-create",
		"teamId": teamID, "title": title,
	}, func() (integrations.CreatedIssue, error) {
		created, err := s.linearClient.CreateIssue(r.Context(), input)
		return created, mapLinearMutationError(err)
	}, nil, nil, s.opts.Now())
	if out.OK {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok": true, "id": out.Value.ID, "identifier": out.Value.Identifier,
		})
		return
	}
	writeJSON(w, http.StatusOK, mutationFailureBody(out))
}

func (s *Server) handleKanbanMove(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	obj, ok := readJSONObject(w, r, smallJSONCap)
	if !ok {
		return
	}
	issueID, issueOK := decodeStrictString(obj["issueId"])
	stateID, stateOK := decodeStrictString(obj["stateId"])
	if !issueOK || !boundedTextRaw(issueID, linearIDCap) || !stateOK || !boundedTextRaw(stateID, linearIDCap) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": "linear-move",
		"issueId": issueID, "stateId": stateID,
	}, func() (bool, error) {
		return true, mapLinearMutationError(s.linearClient.UpdateIssue(r.Context(), issueID, map[string]any{"stateId": stateID}))
	}, nil, nil, s.opts.Now())
	if out.OK {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
		return
	}
	writeJSON(w, http.StatusOK, mutationFailureBody(out))
}

func (s *Server) handleKanbanUpdate(w http.ResponseWriter, r *http.Request) {
	if !s.linearEnabled() {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	obj, ok := readJSONObject(w, r, smallJSONCap)
	if !ok {
		return
	}
	issueID, issueOK := decodeStrictString(obj["issueId"])
	if !issueOK || !boundedTextRaw(issueID, linearIDCap) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	patch, ok := parsePlainObject(obj["patch"])
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	keys := make([]string, 0, len(patch))
	for key := range patch {
		keys = append(keys, key)
	}
	if len(keys) != 1 {
		writeErr(w, http.StatusOK, "patch must set exactly one allowed field")
		return
	}
	field := keys[0]
	kind, allowed := linearPatchKinds[field]
	if !allowed {
		writeErr(w, http.StatusOK, "patch must set exactly one allowed field")
		return
	}
	raw := patch[field]
	var value any
	switch field {
	case "priority":
		number, ok := decodeStrictSafeInt(raw)
		if !ok || number < 0 || number > 4 {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		value = number
	case "assigneeId":
		if isJSONNull(raw) {
			value = nil
		} else {
			assignee, ok := decodeStrictString(raw)
			if !ok || !boundedTextRaw(assignee, linearIDCap) {
				writeErr(w, http.StatusOK, "invalid payload")
				return
			}
			value = assignee
		}
	case "title":
		title, ok := decodeStrictString(raw)
		if !ok || !boundedTextRaw(title, linearTitleCap) {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		value = title
	case "description":
		description, ok := decodeStrictString(raw)
		if !ok || len(description) > linearCommentCap {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		value = description
	default: // labelIds
		labels, ok := decodeLinearStringArray(raw, linearIDCap)
		if !ok || len(labels) > linearLabelsMax {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		value = labels
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": kind, "issueId": issueID, field: value,
	}, func() (bool, error) {
		return true, mapLinearMutationError(s.linearClient.UpdateIssue(r.Context(), issueID, map[string]any{field: value}))
	}, nil, nil, s.opts.Now())
	if out.OK {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
		return
	}
	writeJSON(w, http.StatusOK, mutationFailureBody(out))
}
