package httpapi

import (
	"bytes"
	"encoding/json"
	"net/http"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

func keysExactly(obj map[string]json.RawMessage, keys ...string) bool {
	if len(obj) != len(keys) {
		return false
	}
	for _, key := range keys {
		if _, ok := obj[key]; !ok {
			return false
		}
	}
	return true
}

func (s *Server) handleMissionSettingsGet(w http.ResponseWriter, r *http.Request) {
	days, err := db.GetArchiveAfterDays(r.Context(), s.opts.DB.Reader())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, map[string]int{"archiveAfterDays": days})
}

func (s *Server) handleMissionSettingsPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, 1024)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	obj, ok := parsePlainObject(raw)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	days, ok := decodeStrictSafeInt(obj["archiveAfterDays"])
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	if err := db.SetArchiveAfterDays(r.Context(), s.opts.DB.Writer(), days, s.opts.Now()); err != nil {
		writeCollectorErr(w, err)
		return
	}
	s.hubDataCache.Invalidate("hub")
	writeOK(w, map[string]int{"archiveAfterDays": days})
}

func (s *Server) handleMissionPrefsPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, 1024)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	obj, ok := parsePlainObject(raw)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	project, ok := decodeStrictString(obj["project"])
	if !ok || !core.ValidBasename(project) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	var patch db.ProjectPrefsPatch
	if rawHidden, present := obj["hidden"]; present {
		hidden, ok := decodeStrictBool(rawHidden)
		if !ok {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		patch.Hidden = &hidden
	}
	if rawPinned, present := obj["pinned"]; present {
		pinned, ok := decodeStrictBool(rawPinned)
		if !ok {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		patch.Pinned = &pinned
	}
	if patch.Hidden == nil && patch.Pinned == nil {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	prefs, err := db.SetProjectPrefs(r.Context(), s.opts.DB.Writer(), project, patch, s.opts.Now())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	s.hubDataCache.Invalidate("hub")
	writeOK(w, prefs)
}

func (s *Server) handleCockpitPrefsGet(w http.ResponseWriter, r *http.Request) {
	snapshot, err := db.GetCockpitPrefs(r.Context(), s.opts.DB.Reader())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, snapshot)
}

type cockpitLayoutResponse struct {
	Conflict bool                 `json:"conflict"`
	Snapshot core.CockpitSnapshot `json:"snapshot"`
}

func (s *Server) handleCockpitPrefsPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, cockpitWriteCap)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	obj, ok := parsePlainObject(raw)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	action, _ := decodeStrictString(obj["action"])

	switch action {
	case "layout-save":
		if !keysExactly(obj, "action", "expectedRevision", "projects") {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		revision, ok := decodeStrictSafeInt(obj["expectedRevision"])
		if !ok || revision < 0 {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		entries, err := core.ParseLayoutEntries(obj["projects"])
		if err != nil {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		result, err := db.SaveCockpitLayout(r.Context(), s.opts.DB.Writer(), revision, entries, s.opts.Now())
		if err != nil {
			writeCollectorErr(w, err)
			return
		}
		writeOK(w, cockpitLayoutResponse{Conflict: result.Conflict, Snapshot: result.Snapshot})
	case "layout-reset":
		if !keysExactly(obj, "action", "expectedRevision") {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		revision, ok := decodeStrictSafeInt(obj["expectedRevision"])
		if !ok || revision < 0 {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		result, err := db.ResetCockpitLayout(r.Context(), s.opts.DB.Writer(), revision, s.opts.Now())
		if err != nil {
			writeCollectorErr(w, err)
			return
		}
		writeOK(w, cockpitLayoutResponse{Conflict: result.Conflict, Snapshot: result.Snapshot})
	case "pr-scope":
		if !keysExactly(obj, "action", "scope") {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		scope, ok := decodeStrictString(obj["scope"])
		if !ok || !core.IsPrScope(scope) {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		snapshot, err := db.SetPrScope(r.Context(), s.opts.DB.Writer(), core.PrScope(scope), s.opts.Now())
		if err != nil {
			writeCollectorErr(w, err)
			return
		}
		writeOK(w, snapshot)
	default:
		writeErr(w, http.StatusOK, "invalid payload")
	}
}

func decodeForwardTypes(raw json.RawMessage) ([]string, bool) {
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
		if !ok {
			return nil, false
		}
		out = append(out, value)
	}
	if err := core.ValidateForwardTypes(out); err != nil {
		return nil, false
	}
	return out, true
}

func (s *Server) handleWorkflowAfkGet(w http.ResponseWriter, r *http.Request) {
	enabled, err := db.GetAfkEnabled(r.Context(), s.opts.DB.Reader())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	types, err := db.GetForwardTypes(r.Context(), s.opts.DB.Reader())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, map[string]any{"enabled": enabled, "forwardTypes": types})
}

func (s *Server) handleWorkflowAfkPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, 1024)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	obj, _ := parsePlainObject(raw)
	rawEnabled, enabledPresent := obj["enabled"]
	rawTypes, typesPresent := obj["forwardTypes"]
	if !enabledPresent && !typesPresent {
		writeErr(w, http.StatusOK, "enabled or forwardTypes required")
		return
	}
	var enabled bool
	if enabledPresent {
		value, ok := decodeStrictBool(rawEnabled)
		if !ok {
			writeErr(w, http.StatusOK, "enabled must be a boolean")
			return
		}
		enabled = value
	}
	var types []string
	if typesPresent {
		value, ok := decodeForwardTypes(rawTypes)
		if !ok {
			writeErr(w, http.StatusOK, "forwardTypes must be an array of forwardable event types with no duplicates")
			return
		}
		types = value
	}
	if enabledPresent {
		if err := db.SetAfk(r.Context(), s.opts.DB.Writer(), enabled, s.opts.Now()); err != nil {
			writeCollectorErr(w, err)
			return
		}
	}
	if typesPresent {
		if err := db.SetForwardTypes(r.Context(), s.opts.DB.Writer(), types, s.opts.Now()); err != nil {
			writeCollectorErr(w, err)
			return
		}
	}
	currentEnabled, err := db.GetAfkEnabled(r.Context(), s.opts.DB.Reader())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	currentTypes, err := db.GetForwardTypes(r.Context(), s.opts.DB.Reader())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, map[string]any{"enabled": currentEnabled, "forwardTypes": currentTypes})
}
