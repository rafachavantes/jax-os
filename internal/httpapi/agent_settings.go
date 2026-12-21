package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/integrations"
)

func (s *Server) settingsPaths() agentsettings.Paths {
	return agentsettings.DefaultPaths(s.opts.JaxosHome, s.opts.UserHome)
}

func (s *Server) listOpenCodeModels(ctx context.Context, connection string) map[string]map[string]any {
	binary := "opencode"
	if _, err := exec.LookPath(binary); err != nil {
		binary = filepath.Join(s.opts.UserHome, ".opencode", "bin", "opencode")
	}
	result, err := s.hostRunner.Run(ctx, host.Command{
		Name: binary, Args: []string{"models", connection, "--verbose", "--pure"},
		Timeout: 10 * time.Second, MaxBytes: 16 * 1024 * 1024,
	})
	if err != nil {
		return nil
	}
	return agentsettings.ParseVerboseModels(result.Stdout)
}

func (s *Server) modelLister() agentsettings.ModelLister {
	if s.opts.ModelLister != nil {
		return s.opts.ModelLister
	}
	return s.listOpenCodeModels
}

func (s *Server) agentSettingsSnapshot(ctx context.Context) (*agentsettings.Snapshot, error) {
	return agentsettings.SnapshotOfWithOptions(s.settingsPaths(), agentsettings.SnapshotOptions{
		LookupEnv: s.opts.LookupEnv, Context: ctx, ModelLister: s.modelLister(),
	})
}

func (s *Server) mutationOptions(ctx context.Context) agentsettings.MutationOptions {
	return agentsettings.MutationOptions{Context: ctx, ModelLister: s.modelLister()}
}

func keysOk(body map[string]any, required []string, optional ...string) bool {
	allowed := map[string]bool{}
	for _, key := range required {
		allowed[key] = true
	}
	for _, key := range optional {
		allowed[key] = true
	}
	for key := range body {
		if !allowed[key] {
			return false
		}
	}
	for _, key := range required {
		if _, ok := body[key]; !ok {
			return false
		}
	}
	return true
}

func refusalCode(err error) string {
	if code, ok := configedit.CodeOf(err); ok {
		return code
	}
	return "unavailable"
}

func generalSettingsErrorCode(err error) string {
	switch {
	case errors.Is(err, core.ErrSettingsMalformed):
		return "settings-malformed"
	case errors.Is(err, core.ErrSettingsUnreadable):
		return "settings-unreadable"
	default:
		return "unavailable"
	}
}

func writeAgentSettingsRefusal(w http.ResponseWriter, code string) {
	writeJSON(w, http.StatusOK, map[string]any{"ok": false, "code": code, "error": code})
}

// readSettingsJSON enforces the exact application/json content type and cap.
func readSettingsJSON(w http.ResponseWriter, r *http.Request, cap int64) (map[string]any, bool) {
	contentType := strings.TrimSpace(strings.Split(r.Header.Get("Content-Type"), ";")[0])
	if strings.ToLower(contentType) != "application/json" {
		writeErr(w, http.StatusOK, "invalid payload")
		return nil, false
	}
	body, message := readBodyCapped(r, cap)
	if message != "" {
		if message == "request too large" {
			writeErr(w, http.StatusOK, "request too large")
		} else {
			writeErr(w, http.StatusOK, "invalid payload")
		}
		return nil, false
	}
	if len(body) == 0 {
		return map[string]any{}, true
	}
	var value any
	if err := json.Unmarshal(body, &value); err != nil {
		writeErr(w, http.StatusOK, "invalid payload")
		return nil, false
	}
	obj, ok := value.(map[string]any)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return nil, false
	}
	return obj, true
}

func operationIDFrom(body map[string]any) (string, bool) {
	if _, present := body["operation_id"]; !present {
		id := configedit.NewUUID()
		return id, id != ""
	}
	text, ok := body["operation_id"].(string)
	if !ok || !agentsettings.ValidUUID(text) {
		return "", false
	}
	return text, true
}

func applyData(result *agentsettings.ApplyResult) map[string]any {
	if result == nil {
		return map[string]any{}
	}
	data := map[string]any{"effect": result.Effect}
	if result.EditorRevision != nil {
		data["editor_revision"] = result.EditorRevision
	}
	if result.Settings != nil {
		data["settings"] = result.Settings
	}
	return data
}

func (s *Server) mutateSettings(
	w http.ResponseWriter,
	r *http.Request,
	kind, action, operationID string,
	intent agentsettings.Intent,
	expected agentsettings.EditorRevision,
) {
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": core.FormatTS(s.opts.Now()), "kind": kind, "action": action, "operation_id": operationID,
	}, func() (*agentsettings.ApplyResult, error) {
		result, err := agentsettings.ApplyWithOptions(s.settingsPaths(), intent, expected, operationID, s.mutationOptions(r.Context()))
		if err != nil {
			return nil, &db.MutationRejectedError{Message: refusalCode(err)}
		}
		return result, nil
	}, func(result *agentsettings.ApplyResult) map[string]any {
		return map[string]any{"effect": result.Effect}
	}, func() map[string]any { return map[string]any{} }, s.opts.Now())
	if out.OK {
		data := applyData(out.Value)
		if out.Value != nil && out.Value.Effect == "activation-pending" {
			writeJSON(w, http.StatusOK, map[string]any{
				"ok": false, "code": "activation-pending", "effect": "activation-pending",
				"audit": "recorded", "error": "activation pending; reconcile current state before retrying",
				"data": data,
			})
			return
		}
		writeOK(w, data)
		return
	}
	body := map[string]any{
		"ok": false, "code": out.Code, "effect": out.Effect, "audit": out.Audit, "error": out.Error,
	}
	if out.Value != nil {
		body["data"] = applyData(out.Value)
	}
	writeJSON(w, http.StatusOK, body)
}

func (s *Server) handleAgentSettingsGet(w http.ResponseWriter, r *http.Request) {
	general, gErr := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	if gErr != nil {
		writeErr(w, http.StatusOK, generalSettingsErrorCode(gErr))
		return
	}
	if !general.Integrations.Agents.Opencode {
		settings, err := agentsettings.ReadSettings(s.settingsPaths().Settings)
		if err != nil {
			writeErr(w, http.StatusOK, refusalCode(err))
			return
		}
		editorRevision := agentsettings.EditorRevision{
			Settings: "absent",
			Sources:  agentsettings.SourceRevisions{OpenCodeJSON: "absent", OpenCodeJSONC: "absent"},
		}
		draft := agentsettings.BootstrapDraft()
		draft.ReviewerRouting = agentsettings.DefaultReviewerRouting(general.Integrations.Agents)
		var settingsValue any
		if settings != nil {
			settingsValue = settings
			editorRevision.Settings = settings.Revision
			editorRevision.Sources = settings.SourceRevisions
			draft.Reviewers = settings.Reviewers
			draft.ReviewerRouting = settings.ReviewerRouting
			if settings.SchemaVersion == 1 {
				draft.ReviewerRouting = agentsettings.DefaultReviewerRouting(general.Integrations.Agents)
			}
			if settings.Builders != nil {
				draft.Builders = *settings.Builders
			}
		}
		writeOK(w, map[string]any{
			"editor_revision": editorRevision,
			"settings":        settingsValue,
			"draft":           draft,
			"connections":     []agentsettings.ConnectionChoice{},
		})
		return
	}
	snapshot, err := s.agentSettingsSnapshot(r.Context())
	if err != nil {
		writeErr(w, http.StatusOK, refusalCode(err))
		return
	}
	var settings any
	if snapshot.Settings != nil {
		settings = snapshot.Settings
	}
	draft := agentsettings.BootstrapDraft()
	draft.ReviewerRouting = agentsettings.DefaultReviewerRouting(general.Integrations.Agents)
	if snapshot.Settings != nil {
		draft.Reviewers = snapshot.Settings.Reviewers
		if snapshot.Settings.SchemaVersion >= 2 {
			draft.ReviewerRouting = snapshot.Settings.ReviewerRouting
		}
		if snapshot.Settings.Builders != nil {
			draft.Builders = *snapshot.Settings.Builders
		}
	}
	writeOK(w, map[string]any{
		"editor_revision": snapshot.EditorRevision,
		"settings":        settings,
		"draft":           draft,
		"connections":     agentsettings.SanitizeConnections(snapshot.Connections),
	})
}

func (s *Server) handleAgentSettingsPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	body, ok := readSettingsJSON(w, r, agentsettings.SettingsCap)
	if !ok {
		return
	}
	general, gErr := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	if gErr != nil {
		writeErr(w, http.StatusOK, generalSettingsErrorCode(gErr))
		return
	}
	opencode := general.Integrations.Agents.Opencode
	_, hasBuilders := body["builders"]
	shapeMismatch := (opencode && (!hasBuilders || body["builders"] == nil)) || (!opencode && hasBuilders)
	action, _ := body["action"].(string)
	switch action {
	case "preview":
		if !keysOk(body, []string{"action", "expected", "reviewers", "reviewer_routing"}, "builders") {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		if shapeMismatch {
			writeAgentSettingsRefusal(w, "agent-settings-source-changed")
			return
		}
		expected, valid := agentsettings.ParseEditorRevision(body["expected"])
		draft, draftOK := agentsettings.ParseReviewersDraft(body["reviewers"], body["reviewer_routing"], body["builders"], opencode)
		if !valid || !draftOK {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		intent := agentsettings.Intent{
			Kind: "save-settings", Reviewers: &draft.Reviewers, ReviewerRouting: &draft.ReviewerRouting,
		}
		if opencode {
			intent.Builders = &draft.Builders
		}
		data, err := agentsettings.PreviewWithOptions(s.settingsPaths(), intent, *expected, s.mutationOptions(r.Context()))
		if err != nil {
			writeErr(w, http.StatusOK, refusalCode(err))
			return
		}
		writeOK(w, data)
	case "save":
		if !keysOk(body, []string{"action", "expected", "reviewers", "reviewer_routing"}, "builders", "operation_id") {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		if shapeMismatch {
			writeAgentSettingsRefusal(w, "agent-settings-source-changed")
			return
		}
		expected, valid := agentsettings.ParseEditorRevision(body["expected"])
		draft, draftOK := agentsettings.ParseReviewersDraft(body["reviewers"], body["reviewer_routing"], body["builders"], opencode)
		operationID, operationOK := operationIDFrom(body)
		if !valid || !draftOK || !operationOK {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		intent := agentsettings.Intent{
			Kind: "save-settings", Reviewers: &draft.Reviewers, ReviewerRouting: &draft.ReviewerRouting,
		}
		if opencode {
			intent.Builders = &draft.Builders
		}
		s.mutateSettings(w, r, "agent-settings-save", "save", operationID, intent, *expected)
	case "reconcile":
		if !keysOk(body, []string{"action", "expected"}, "operation_id") {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		expected, valid := agentsettings.ParseEditorRevision(body["expected"])
		operationID, operationOK := operationIDFrom(body)
		if !valid || !operationOK {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		if !opencode {
			writeErr(w, http.StatusOK, "agent-disabled: opencode")
			return
		}
		settings, err := agentsettings.ReadSettings(s.settingsPaths().Settings)
		if err != nil {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		if settings == nil || settings.Builders == nil {
			writeErr(w, http.StatusOK, "agent-settings-uninitialized")
			return
		}
		s.mutateSettings(w, r, "agent-settings-reconcile", "reconcile", operationID, agentsettings.Intent{
			Kind: "save-settings", Reviewers: &settings.Reviewers, ReviewerRouting: &settings.ReviewerRouting,
			Builders: settings.Builders, PreserveV1: settings.SchemaVersion == 1,
		}, *expected)
	default:
		writeErr(w, http.StatusOK, "invalid payload")
	}
}

func (s *Server) handleOpenCodeProvidersGet(w http.ResponseWriter, r *http.Request) {
	if envName := r.URL.Query().Get("credential-env"); r.URL.Query().Has("credential-env") {
		state, err := agentsettings.CredentialEnvStatus(s.settingsPaths(), envName, s.opts.LookupEnv)
		if err != nil {
			writeErr(w, http.StatusOK, refusalCode(err))
			return
		}
		writeOK(w, map[string]string{"state": state})
		return
	}
	snapshot, err := s.agentSettingsSnapshot(r.Context())
	if err != nil {
		writeErr(w, http.StatusOK, refusalCode(err))
		return
	}
	writeOK(w, map[string]any{
		"editor_revision": snapshot.EditorRevision,
		"connections":     agentsettings.SanitizeConnections(snapshot.Connections),
	})
}

func parseProviderIntent(kind string, body map[string]any) (*agentsettings.Intent, bool) {
	switch kind {
	case "save-connection":
		connection, ok := agentsettings.ParseProviderConnection(body["connection"])
		if !ok {
			return nil, false
		}
		return &agentsettings.Intent{Kind: kind, Connection: connection}, true
	case "save-model":
		connection, ok := body["connection"].(string)
		if !ok || !agentsettings.ValidConnectionID(connection) {
			return nil, false
		}
		model, ok := body["model"].(map[string]any)
		if !ok || !agentsettings.ValidateModelInput(model) {
			return nil, false
		}
		return &agentsettings.Intent{Kind: kind, Connection: &agentsettings.ConnectionDraft{ID: connection}, Model: model}, true
	case "remove-model":
		connection, ok := body["connection"].(string)
		if !ok || !agentsettings.ValidConnectionID(connection) {
			return nil, false
		}
		model, ok := body["model"].(string)
		if !ok || !agentsettings.ValidModelIDForRemoval(model) {
			return nil, false
		}
		return &agentsettings.Intent{Kind: kind, Connection: &agentsettings.ConnectionDraft{ID: connection}, ModelID: model}, true
	case "remove-connection":
		connection, ok := body["connection"].(string)
		if !ok || !agentsettings.ValidConnectionID(connection) {
			return nil, false
		}
		return &agentsettings.Intent{Kind: kind, Connection: &agentsettings.ConnectionDraft{ID: connection}}, true
	case "bind-credential":
		connection, ok := body["connection"].(string)
		if !ok || !agentsettings.ValidConnectionID(connection) {
			return nil, false
		}
		credentialMap, ok := body["credential"].(map[string]any)
		if !ok || !agentsettings.ValidCredentialBinding(credentialMap) {
			return nil, false
		}
		kindValue, _ := credentialMap["kind"].(string)
		env, _ := credentialMap["env"].(string)
		return &agentsettings.Intent{
			Kind: kind, Connection: &agentsettings.ConnectionDraft{ID: connection},
			Credential: &agentsettings.CredentialRef{Kind: kindValue, Env: env},
		}, true
	}
	return nil, false
}

func mutateProviderKeys(kind string) []string {
	switch kind {
	case "save-connection", "remove-connection":
		return []string{"action", "expected", "connection"}
	case "save-model", "remove-model":
		return []string{"action", "expected", "connection", "model"}
	case "bind-credential":
		return []string{"action", "expected", "connection", "credential"}
	}
	return nil
}

func providerKind(value any) (string, bool) {
	text, ok := value.(string)
	if !ok {
		return "", false
	}
	switch text {
	case "save-connection", "save-model", "remove-model", "remove-connection", "bind-credential":
		return text, true
	}
	return "", false
}

func (s *Server) handleOpenCodeProvidersPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	body, ok := readSettingsJSON(w, r, agentsettings.SettingsCap)
	if !ok {
		return
	}
	action, _ := body["action"].(string)
	if action == "preview" {
		kind, kindOK := providerKind(body["kind"])
		if !kindOK || !keysOk(body, append(mutateProviderKeys(kind), "kind")) {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		expected, valid := agentsettings.ParseEditorRevision(body["expected"])
		intent, intentOK := parseProviderIntent(kind, body)
		if !valid || !intentOK {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		data, err := agentsettings.PreviewWithOptions(s.settingsPaths(), *intent, *expected, s.mutationOptions(r.Context()))
		if err != nil {
			writeErr(w, http.StatusOK, refusalCode(err))
			return
		}
		writeOK(w, data)
		return
	}
	kind, kindOK := providerKind(action)
	if !kindOK || !keysOk(body, mutateProviderKeys(kind), "operation_id") {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	expected, valid := agentsettings.ParseEditorRevision(body["expected"])
	intent, intentOK := parseProviderIntent(kind, body)
	operationID, operationOK := operationIDFrom(body)
	if !valid || !intentOK || !operationOK {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	s.mutateSettings(w, r, "opencode-providers-"+kind, kind, operationID, *intent, *expected)
}

func (s *Server) handleOpenCodeEndpointsGet(w http.ResponseWriter, r *http.Request) {
	connection := r.URL.Query().Get("connection")
	model := r.URL.Query().Get("model")
	if !agentsettings.ValidConnectionID(connection) || model == "" {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	refresh := r.URL.Query().Get("refresh") == "1"
	snapshot, err := s.agentSettingsSnapshot(r.Context())
	if err != nil {
		writeErr(w, http.StatusOK, "unavailable")
		return
	}
	var row *agentsettings.ConnectionChoice
	for i := range snapshot.Connections {
		if snapshot.Connections[i].ID == connection {
			row = &snapshot.Connections[i]
			break
		}
	}
	if row == nil || row.Adapter == nil || *row.Adapter != "openrouter" || row.Auth == "oauth" {
		writeErr(w, http.StatusOK, "unavailable")
		return
	}
	models := []string{}
	found := false
	for _, choice := range row.Models {
		models = append(models, choice.ID)
		if choice.ID == model {
			found = true
		}
	}
	if !found || row.Credential == nil {
		writeErr(w, http.StatusOK, "unavailable")
		return
	}
	token, err := agentsettings.ReadCredential(s.settingsPaths(), *row.Credential, connection)
	if err != nil || token == "" {
		writeErr(w, http.StatusOK, "unavailable")
		return
	}
	identity := "native"
	revision := configedit.SHA256Hex([]byte(token))
	if row.Credential.Kind == "env" {
		identity = row.Credential.Env
	}
	comparison, err := s.openRouterClient.CompareEndpoints(r.Context(), integrations.CompareInput{
		Connection: connection, Model: model, Models: models,
		Credential: integrations.OpenRouterCredential{Token: token, Identity: identity, Revision: revision},
		Refresh:    refresh,
	})
	if err != nil {
		writeErr(w, http.StatusOK, "unavailable")
		return
	}
	writeOK(w, comparison)
}

func decodeBodyMap(r *http.Request, cap int64) (map[string]any, string) {
	body, message := readBodyCapped(r, cap)
	if message != "" {
		return nil, message
	}
	if len(body) == 0 {
		return nil, "invalid payload"
	}
	var value any
	dec := json.NewDecoder(bytes.NewReader(body))
	if err := dec.Decode(&value); err != nil {
		return nil, "invalid payload"
	}
	obj, ok := value.(map[string]any)
	if !ok {
		return nil, "invalid payload"
	}
	return obj, ""
}
