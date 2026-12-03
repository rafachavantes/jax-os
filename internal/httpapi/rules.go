package httpapi

import (
	"encoding/json"
	"errors"
	"net/http"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

func isLowerHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

func validAppKey(app string) bool {
	for _, key := range core.AppKeys {
		if key == app {
			return true
		}
	}
	return false
}

func ruleException(docs core.RuleDocs, app string) string {
	switch app {
	case string(core.AppClaude):
		return docs.Claude
	case string(core.AppCodex):
		return docs.Codex
	case string(core.AppOpencode):
		return docs.Opencode
	case string(core.AppAgy):
		return docs.Agy
	}
	return ""
}

func sourceRevisions(docs core.RuleDocs) map[string]string {
	return map[string]string{
		"global":                 core.SHA256Hex([]byte(docs.Global)),
		string(core.AppClaude):   core.SHA256Hex([]byte(docs.Claude)),
		string(core.AppCodex):    core.SHA256Hex([]byte(docs.Codex)),
		string(core.AppOpencode): core.SHA256Hex([]byte(docs.Opencode)),
		string(core.AppAgy):      core.SHA256Hex([]byte(docs.Agy)),
	}
}

func (s *Server) handleRulesGet(w http.ResponseWriter, r *http.Request) {
	docs, err := db.GetRuleDocs(r.Context(), s.opts.DB.Reader())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	paths := rulePaths(s.opts.UserHome, s.opts.ClaudeConfigDir, s.opts.CodexHome)
	apps := make(map[string]any, len(core.AppKeys))
	for _, app := range core.AppKeys {
		expected := core.Compose(ruleException(docs, app), docs.Global)
		path := displayPath(paths[app], s.opts.UserHome)
		read := readRuleFileRaw(paths[app])
		if read.Err != "" {
			apps[app] = map[string]any{"path": path, "error": read.Err}
			continue
		}
		apps[app] = map[string]any{
			"path":     path,
			"status":   string(core.ComputeStatus(read.Raw, expected)),
			"disk":     read.Raw,
			"diskHash": hashOrAbsent(read.Buf),
		}
	}
	writeOK(w, map[string]any{
		"canonical":       docs.Global,
		"exceptions":      map[string]string{string(core.AppClaude): docs.Claude, string(core.AppCodex): docs.Codex, string(core.AppOpencode): docs.Opencode, string(core.AppAgy): docs.Agy},
		"apps":            apps,
		"sourceRevisions": sourceRevisions(docs),
	})
}

func (s *Server) handleRulesCanonical(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, rulesBodyCap)
	if msg != "" {
		writeErr(w, http.StatusBadRequest, msg)
		return
	}
	obj, _ := parsePlainObject(raw)
	content, ok := decodeStrictString(obj["content"])
	if !ok || len(content) > rulesContentCap {
		writeErr(w, http.StatusBadRequest, "invalid content")
		return
	}
	revision, ok := decodeStrictString(obj["expectedRevision"])
	if !ok || !isLowerHex64(revision) {
		writeErr(w, http.StatusBadRequest, "invalid expectedRevision")
		return
	}
	normalized := core.Norm(content)
	result, err := db.SetRuleDoc(r.Context(), s.opts.DB.Writer(), "global", normalized, revision, s.opts.Now())
	if err != nil {
		writeRules500(w, err)
		return
	}
	if result.Stale {
		writeJSON(w, http.StatusConflict, map[string]any{
			"ok": false, "code": "stale-revision", "error": "rule source changed since it was read",
		})
		return
	}
	writeOK(w, map[string]any{"content": normalized, "revision": result.Revision})
}

func (s *Server) handleRulesException(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, rulesBodyCap)
	if msg != "" {
		writeErr(w, http.StatusBadRequest, msg)
		return
	}
	obj, _ := parsePlainObject(raw)
	app, ok := decodeStrictString(obj["app"])
	if !ok || !validAppKey(app) {
		writeErr(w, http.StatusBadRequest, "invalid payload")
		return
	}
	content, ok := decodeStrictString(obj["content"])
	if !ok || len(content) > rulesContentCap {
		writeErr(w, http.StatusBadRequest, "invalid payload")
		return
	}
	revision, ok := decodeStrictString(obj["expectedRevision"])
	if !ok || !isLowerHex64(revision) {
		writeErr(w, http.StatusBadRequest, "invalid expectedRevision")
		return
	}
	normalized := content
	if content != "" {
		normalized = core.Norm(content)
	}
	result, err := db.SetRuleDoc(r.Context(), s.opts.DB.Writer(), app, normalized, revision, s.opts.Now())
	if err != nil {
		writeRules500(w, err)
		return
	}
	if result.Stale {
		writeJSON(w, http.StatusConflict, map[string]any{
			"ok": false, "code": "stale-revision", "error": "rule source changed since it was read",
		})
		return
	}
	writeOK(w, map[string]any{"content": normalized, "revision": result.Revision})
}

type applyRevisions struct {
	global    string
	exception string
}

func parseApplyRevisions(raw json.RawMessage) (applyRevisions, bool) {
	obj, ok := parsePlainObject(raw)
	if !ok || !keysExactly(obj, "global", "exception") {
		return applyRevisions{}, false
	}
	global, ok := decodeStrictString(obj["global"])
	if !ok || !isLowerHex64(global) {
		return applyRevisions{}, false
	}
	exception, ok := decodeStrictString(obj["exception"])
	if !ok || !isLowerHex64(exception) {
		return applyRevisions{}, false
	}
	return applyRevisions{global: global, exception: exception}, true
}

func settingsGateError(err error) string {
	if errors.Is(err, core.ErrSettingsUnreadable) {
		return "settings-unreadable"
	}
	return "settings-malformed"
}

func agentEnabled(settings core.GeneralSettings, app string) bool {
	agents := settings.Integrations.Agents
	switch app {
	case string(core.AppClaude):
		return agents.Claude
	case string(core.AppCodex):
		return agents.Codex
	case string(core.AppOpencode):
		return agents.Opencode
	case string(core.AppAgy):
		return agents.Agy
	}
	return false
}

func (s *Server) handleRulesApply(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, 4096)
	if msg != "" {
		writeErr(w, http.StatusBadRequest, msg)
		return
	}
	obj, _ := parsePlainObject(raw)
	app, ok := decodeStrictString(obj["app"])
	if !ok || !validAppKey(app) {
		writeErr(w, http.StatusBadRequest, "invalid payload")
		return
	}
	diskHash, ok := decodeStrictString(obj["diskHash"])
	if !ok {
		writeErr(w, http.StatusBadRequest, "invalid payload")
		return
	}
	revisions, ok := parseApplyRevisions(obj["applySourceRevisions"])
	if !ok {
		writeErr(w, http.StatusBadRequest, "invalid applySourceRevisions")
		return
	}
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	if err != nil {
		writeErr(w, http.StatusConflict, settingsGateError(err))
		return
	}
	if !agentEnabled(settings, app) {
		writeErr(w, http.StatusConflict, "agent-disabled")
		return
	}

	targetPath := rulePaths(s.opts.UserHome, s.opts.ClaudeConfigDir, s.opts.CodexHome)[app]
	now := s.opts.Now()
	outcome := db.RunMutation[ruleApplyResult](
		r.Context(),
		s.opts.DB.Writer(),
		db.MutationEntry{"ts": db.FormatTS(now), "kind": "rules-apply", "app": app, "path": targetPath},
		func() (ruleApplyResult, error) {
			value, err := db.WithVerifiedRuleApplyTx(r.Context(), s.opts.DB.Writer(), app, revisions.global, revisions.exception,
				func(composed string) (ruleApplyResult, error) {
					return s.ruleApplier.Apply(targetPath, composed, diskHash, now), nil
				})
			if err != nil {
				switch {
				case errors.Is(err, db.ErrStaleCanonicalRevision):
					return value, &db.MutationRejectedError{Message: "canonical source changed since preview", Status: http.StatusConflict}
				case errors.Is(err, db.ErrStaleExceptionRevision):
					return value, &db.MutationRejectedError{Message: "exception source changed since preview", Status: http.StatusConflict}
				}
				return value, err
			}
			if !value.OK {
				switch value.Reason {
				case "stale":
					return value, &db.MutationRejectedError{Message: "file changed on disk since diskHash was read", Status: http.StatusConflict}
				case "symlink":
					return value, &db.MutationRejectedError{Message: "refused: symlink in target path", Status: http.StatusBadRequest}
				default:
					return value, errors.New("rules apply failed")
				}
			}
			return value, nil
		},
		func(value ruleApplyResult) map[string]any {
			return map[string]any{"bytes": value.Bytes, "backup": value.Backup}
		},
		nil,
		now,
	)
	if outcome.OK {
		writeOK(w, map[string]any{"bytes": outcome.Value.Bytes, "backup": outcome.Value.Backup})
		return
	}
	status := outcome.Status
	if status == 0 {
		status = http.StatusInternalServerError
	}
	response := map[string]any{
		"ok":     false,
		"code":   string(outcome.Code),
		"effect": string(outcome.Effect),
		"audit":  string(outcome.Audit),
		"error":  core.RedactSecrets(outcome.Error),
	}
	if outcome.Value.OK {
		response["data"] = map[string]any{"bytes": outcome.Value.Bytes, "backup": outcome.Value.Backup}
	}
	writeJSON(w, status, response)
}
