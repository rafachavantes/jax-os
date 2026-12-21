package httpapi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/integrations"
)

func writeOpencode(t *testing.T, env *testEnv, text string) {
	t.Helper()
	dir := filepath.Join(env.userHome, ".config", "opencode")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "opencode.json"), []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
}

func writeJaxosFile(t *testing.T, env *testEnv, name, text string, mode os.FileMode) {
	t.Helper()
	if err := os.MkdirAll(env.jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(env.jaxosHome, name)
	if err := os.WriteFile(path, []byte(text), mode); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, mode); err != nil {
		t.Fatal(err)
	}
}

func providerFixture() string {
	return `{
  "provider": {
    "conn": {
      "npm": "@ai-sdk/openai-compatible",
      "models": {
        "m": {"id": "m"}
      }
    }
  }
}
`
}

func writeGeneralSettings(t *testing.T, env *testEnv, claude, codex, opencode, agy bool) {
	t.Helper()
	payload := map[string]any{
		"ownerName": "",
		"locale":    "en-US",
		"reposRoot": filepath.Join(env.userHome, "repos"),
		"vaultPath": nil,
		"monitoredUnits": map[string]any{
			"user":   []string{},
			"system": []string{},
		},
		"integrations": map[string]any{
			"linear":     false,
			"ttyd":       false,
			"webhook":    false,
			"classifier": false,
			"github":     false,
			"vault":      false,
			"agents": map[string]any{
				"claude": claude, "codex": codex, "opencode": opencode, "agy": agy,
			},
		},
	}
	encoded, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	writeJaxosFile(t, env, "settings.json", string(encoded), 0o600)
}

func reviewerDraftPayload() map[string]any {
	return map[string]any{
		"claude": map[string]any{"model": "sonnet", "effort": "xhigh"},
		"codex":  map[string]any{"model": "gpt-5.6-luna", "effort": "xhigh"},
		"agy":    map[string]any{"model": "gemini-4-neon", "effort": "high"},
	}
}

func reviewerRoutingPayload() map[string]any {
	return map[string]any{"claude": "codex", "codex": "claude", "agy": "codex"}
}

func buildersDraftPayload() map[string]any {
	return map[string]any{
		"default":  map[string]any{"connection": "conn", "model": "m", "effort": nil, "credential": map[string]any{"kind": "native"}, "routing": nil},
		"fallback": map[string]any{"connection": "conn", "model": "m", "effort": nil, "credential": map[string]any{"kind": "native"}, "routing": nil},
	}
}

func postAgentSettings(t *testing.T, env *testEnv, payload map[string]any) map[string]any {
	t.Helper()
	encoded, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	return postSettings(t, env, string(encoded))
}

func settingsPostBody(t *testing.T, env *testEnv, action string) string {
	t.Helper()
	rec := env.do(t, "GET", "/api/agent-settings", "", nil)
	data := dataOf(t, rec)
	expected := data["editor_revision"]
	payload := map[string]any{
		"action": action, "expected": expected,
		"reviewers":        reviewerDraftPayload(),
		"reviewer_routing": reviewerRoutingPayload(),
		"builders":         buildersDraftPayload(),
	}
	encoded, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	return string(encoded)
}

func postSettings(t *testing.T, env *testEnv, body string) map[string]any {
	t.Helper()
	rec := env.do(t, "POST", "/api/agent-settings", body, map[string]string{"Content-Type": "application/json"})
	return decodeBody(t, rec)
}

func TestAgentSettingsBootstrapAndSave(t *testing.T) {
	env := newTestEnv(t, nil)
	writeGeneralSettings(t, env, true, true, true, true)
	writeOpencode(t, env, providerFixture())
	data := dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
	if data["settings"] != nil {
		t.Fatalf("expected no settings: %v", data["settings"])
	}
	draft := data["draft"].(map[string]any)
	if draft["reviewers"].(map[string]any)["claude"].(map[string]any)["model"] != "sonnet" {
		t.Fatalf("bootstrap draft: %#v", draft)
	}
	connections := data["connections"].([]any)
	if len(connections) != 1 || connections[0].(map[string]any)["id"] != "conn" {
		t.Fatalf("connections: %#v", connections)
	}

	preview := postSettings(t, env, settingsPostBody(t, env, "preview"))
	if preview["ok"] != true {
		t.Fatalf("preview: %#v", preview)
	}
	saved := postSettings(t, env, settingsPostBody(t, env, "save"))
	if saved["ok"] != true {
		t.Fatalf("save: %#v", saved)
	}
	settings, err := os.ReadFile(filepath.Join(env.jaxosHome, "agent-settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(settings), `"schema_version":2`) {
		t.Fatalf("settings: %s", settings)
	}
	rows, err := db.QueryMutations(context.Background(), env.handle.Reader(), db.MutationQuery{Kind: "agent-settings-save", Limit: 10})
	if err != nil || len(rows.Rows) != 1 {
		t.Fatalf("audit rows: %#v %v", rows, err)
	}

	data = dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
	if data["editor_revision"].(map[string]any)["settings"] == "absent" {
		t.Fatalf("revision not published: %#v", data["editor_revision"])
	}
	reconcilePayload := map[string]any{
		"action":   "reconcile",
		"expected": dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))["editor_revision"],
	}
	encoded, _ := json.Marshal(reconcilePayload)
	reconcile := postSettings(t, env, string(encoded))
	if reconcile["ok"] != true {
		t.Fatalf("reconcile: %#v", reconcile)
	}
}

func TestAgentSettingsPayloadGuards(t *testing.T) {
	env := newTestEnv(t, nil)
	rec := env.do(t, "POST", "/api/agent-settings", `{"action":"preview"}`, nil)
	body := decodeBody(t, rec)
	if body["ok"] != false || body["error"] != "invalid payload" {
		t.Fatalf("missing content type: %#v", body)
	}
	rec = env.do(t, "POST", "/api/agent-settings", `{"action":"preview"}`, map[string]string{
		"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site",
	})
	if body = decodeBody(t, rec); body["error"] != "cross-site request blocked" {
		t.Fatalf("csrf: %#v", body)
	}
	huge := `{"action":"preview","junk":"` + strings.Repeat("x", 129*1024) + `"}`
	rec = env.do(t, "POST", "/api/agent-settings", huge, map[string]string{"Content-Type": "application/json"})
	if body = decodeBody(t, rec); body["error"] != "request too large" {
		t.Fatalf("cap: %#v", body)
	}
}

func TestOpenCodeProvidersSnapshotAndCredentialStatus(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.LookupEnv = func(name string) (string, bool) {
			if name == "OPENROUTER_API_KEY" {
				return "secret", true
			}
			return "", false
		}
	})
	writeOpencode(t, env, providerFixture())
	data := dataOf(t, env.do(t, "GET", "/api/opencode-providers", "", nil))
	if len(data["connections"].([]any)) != 1 {
		t.Fatalf("connections: %#v", data)
	}
	status := dataOf(t, env.do(t, "GET", "/api/opencode-providers?credential-env=OPENROUTER_API_KEY", "", nil))
	if status["state"] != "configured" {
		t.Fatalf("status: %#v", status)
	}
	body := decodeBody(t, env.do(t, "GET", "/api/opencode-providers?credential-env=bad-name", "", nil))
	if body["error"] != "invalid-env-name" {
		t.Fatalf("invalid env: %#v", body)
	}
}

func TestOpenCodeProviderMutations(t *testing.T) {
	env := newTestEnv(t, nil)
	writeOpencode(t, env, providerFixture())
	data := dataOf(t, env.do(t, "GET", "/api/opencode-providers", "", nil))
	expected := data["editor_revision"]
	previewBody := map[string]any{
		"action": "preview", "kind": "save-connection", "expected": expected,
		"connection": map[string]any{"id": "second", "adapter": "openai-compatible", "label": "Second"},
	}
	encoded, _ := json.Marshal(previewBody)
	preview := decodeBody(t, env.do(t, "POST", "/api/opencode-providers", string(encoded), map[string]string{"Content-Type": "application/json"}))
	if preview["ok"] != true {
		t.Fatalf("preview: %#v", preview)
	}
	applyBody := map[string]any{
		"action": "save-connection", "expected": expected,
		"connection": map[string]any{"id": "second", "adapter": "openai-compatible", "label": "Second"},
	}
	encoded, _ = json.Marshal(applyBody)
	applied := decodeBody(t, env.do(t, "POST", "/api/opencode-providers", string(encoded), map[string]string{"Content-Type": "application/json"}))
	if applied["ok"] != true {
		t.Fatalf("apply: %#v", applied)
	}

	// SSRF refusal is a 200 invalid payload at the route boundary.
	badBody := map[string]any{
		"action": "save-connection", "expected": expected,
		"connection": map[string]any{"id": "third", "adapter": "openai-compatible", "base_url": "https://127.0.0.1"},
	}
	encoded, _ = json.Marshal(badBody)
	bad := decodeBody(t, env.do(t, "POST", "/api/opencode-providers", string(encoded), map[string]string{"Content-Type": "application/json"}))
	if bad["error"] != "invalid payload" {
		t.Fatalf("ssrf: %#v", bad)
	}
}

func TestOpenCodeEndpointsRoute(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"data":{"endpoints":[{"tag":"a","pricing":{"prompt":0.000001},"latency_last_30m":{"p50":1000}}]}}`))
	}))
	defer server.Close()
	env := newTestEnv(t, func(opts *Options) {
		opts.OpenRouterClient = integrations.NewOpenRouterClientWithOrigin(server.Client(), opts.Now, server.URL)
	})
	writeOpencode(t, env, `{
  "provider": {
    "or": {"npm": "@openrouter/ai-sdk-provider", "options": {"apiKey": "{env:OPENROUTER_API_KEY}"}, "models": {"author/model": {"id": "author/model"}}}
  }
}
`)
	writeJaxosFile(t, env, ".env", "OPENROUTER_API_KEY=token\n", 0o600)
	body := decodeBody(t, env.do(t, "GET", "/api/opencode-providers/endpoints?connection=or&model=author/model", "", nil))
	if body["ok"] != true {
		t.Fatalf("endpoints: %#v", body)
	}
	data := body["data"].(map[string]any)
	if len(data["endpoints"].([]any)) != 1 {
		t.Fatalf("endpoints data: %#v", data)
	}
	invalid := decodeBody(t, env.do(t, "GET", "/api/opencode-providers/endpoints?connection=or", "", nil))
	if invalid["error"] != "invalid payload" {
		t.Fatalf("missing model: %#v", invalid)
	}
	malformed := decodeBody(t, env.do(t, "GET", "/api/opencode-providers/endpoints?connection=or&model=author/..", "", nil))
	if malformed["error"] != "unavailable" {
		t.Fatalf("malformed model: %#v", malformed)
	}
}

func TestAgentSettingsSelectCatalogOnlyModelGetPreviewSave(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.ModelLister = func(_ context.Context, connection string) map[string]map[string]any {
			if connection != "xai" {
				return nil
			}
			return map[string]map[string]any{
				"grok-3": {
					"id":   "grok-3",
					"name": "Grok 3",
					"npm":  "@ai-sdk/xai",
					"limit": map[string]any{
						"context": int64(131072),
						"output":  int64(8192),
					},
					"variants": map[string]any{
						"high":   map[string]any{"reasoningEffort": "high"},
						"low":    map[string]any{"reasoningEffort": "low"},
						"medium": map[string]any{"reasoningEffort": "medium"},
					},
				},
			}
		}
	})
	writeGeneralSettings(t, env, true, true, true, true)
	writeOpencode(t, env, `{"provider":{"xai":{"npm":"@ai-sdk/xai"}}}`)

	data := dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
	connections := data["connections"].([]any)
	if len(connections) != 1 {
		t.Fatalf("connections: %#v", connections)
	}
	conn := connections[0].(map[string]any)
	models := conn["models"].([]any)
	if len(models) != 1 {
		t.Fatalf("expected catalog-only grok-3: %#v", models)
	}
	grok := models[0].(map[string]any)
	if grok["id"] != "grok-3" || grok["origin"] != "catalog" || grok["compatible"] != true {
		t.Fatalf("unexpected catalog model: %#v", grok)
	}
	efforts := grok["efforts"].([]any)
	if len(efforts) != 3 || efforts[0] != "low" || efforts[1] != "medium" || efforts[2] != "high" {
		t.Fatalf("efforts not semantically sorted: %#v", efforts)
	}

	buildBody := func(action string) string {
		payload := map[string]any{
			"action":           action,
			"expected":         data["editor_revision"],
			"reviewers":        reviewerDraftPayload(),
			"reviewer_routing": reviewerRoutingPayload(),
			"builders": map[string]any{
				"default":  map[string]any{"connection": "xai", "model": "grok-3", "effort": "high", "credential": map[string]any{"kind": "native"}, "routing": nil},
				"fallback": map[string]any{"connection": "xai", "model": "grok-3", "effort": "low", "credential": map[string]any{"kind": "native"}, "routing": nil},
			},
		}
		encoded, err := json.Marshal(payload)
		if err != nil {
			t.Fatal(err)
		}
		return string(encoded)
	}

	preview := postSettings(t, env, buildBody("preview"))
	if preview["ok"] != true {
		t.Fatalf("preview catalog-only model failed: %#v", preview)
	}
	saved := postSettings(t, env, buildBody("save"))
	if saved["ok"] != true {
		t.Fatalf("save catalog-only model failed: %#v", saved)
	}

	raw, err := os.ReadFile(filepath.Join(env.userHome, ".config", "opencode", "opencode.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"jaxflow-builder-default"`) || !strings.Contains(string(raw), `"grok-3"`) {
		t.Fatalf("alias not written for catalog-only model: %s", raw)
	}
	settingsRaw, err := os.ReadFile(filepath.Join(env.jaxosHome, "agent-settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(settingsRaw), `"model":"grok-3"`) {
		t.Fatalf("settings not saved with grok-3: %s", settingsRaw)
	}
}

func TestAgentSettingsOpenCodeOffMalformedNativeFileAllowsGetPreviewSave(t *testing.T) {
	env := newTestEnv(t, nil)
	writeGeneralSettings(t, env, true, true, false, true)
	writeOpencode(t, env, "{broken")
	data := dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
	if data["settings"] != nil {
		t.Fatalf("expected no settings: %v", data["settings"])
	}
	if connections := data["connections"].([]any); len(connections) != 0 {
		t.Fatalf("connections: %#v", connections)
	}
	draft := data["draft"].(map[string]any)
	wantRouting := map[string]any{"claude": "codex", "codex": "claude", "agy": "codex"}
	if !reflect.DeepEqual(draft["reviewer_routing"], wantRouting) {
		t.Fatalf("draft routing: %#v", draft["reviewer_routing"])
	}
	payload := map[string]any{
		"action":           "preview",
		"expected":         data["editor_revision"],
		"reviewers":        reviewerDraftPayload(),
		"reviewer_routing": reviewerRoutingPayload(),
	}
	preview := postAgentSettings(t, env, payload)
	if preview["ok"] != true {
		t.Fatalf("preview: %#v", preview)
	}
	previewData := preview["data"].(map[string]any)
	if affected := previewData["affected"].([]any); len(affected) != 0 {
		t.Fatalf("affected: %#v", affected)
	}
	payload["action"] = "save"
	saved := postAgentSettings(t, env, payload)
	if saved["ok"] != true {
		t.Fatalf("save: %#v", saved)
	}
	settingsRaw, err := os.ReadFile(filepath.Join(env.jaxosHome, "agent-settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(settingsRaw), `"schema_version":2`) || !strings.Contains(string(settingsRaw), `"builders":null`) {
		t.Fatalf("settings: %s", settingsRaw)
	}
	if !strings.Contains(string(settingsRaw), `"opencode.json":"absent"`) {
		t.Fatalf("source revisions: %s", settingsRaw)
	}
	nativeRaw, err := os.ReadFile(filepath.Join(env.userHome, ".config", "opencode", "opencode.json"))
	if err != nil || string(nativeRaw) != "{broken" {
		t.Fatalf("native changed: err=%v raw=%q", err, nativeRaw)
	}
}

func TestAgentSettingsOpenCodeOffPreservesExistingBuildersAndSources(t *testing.T) {
	env := newTestEnv(t, nil)
	writeGeneralSettings(t, env, true, true, true, true)
	writeOpencode(t, env, providerFixture())
	if saved := postSettings(t, env, settingsPostBody(t, env, "save")); saved["ok"] != true {
		t.Fatalf("initial save: %#v", saved)
	}
	settingsPath := filepath.Join(env.jaxosHome, "agent-settings.json")
	firstRaw, err := os.ReadFile(settingsPath)
	if err != nil {
		t.Fatal(err)
	}
	var first map[string]any
	if err := json.Unmarshal(firstRaw, &first); err != nil {
		t.Fatal(err)
	}
	writeGeneralSettings(t, env, true, true, false, true)
	writeOpencode(t, env, "{broken")
	data := dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
	payload := map[string]any{
		"action":           "save",
		"expected":         data["editor_revision"],
		"reviewers":        reviewerDraftPayload(),
		"reviewer_routing": map[string]any{"claude": "agy", "codex": "claude", "agy": "codex"},
	}
	saved := postAgentSettings(t, env, payload)
	if saved["ok"] != true {
		t.Fatalf("reviewers-only save: %#v", saved)
	}
	secondRaw, err := os.ReadFile(settingsPath)
	if err != nil {
		t.Fatal(err)
	}
	var second map[string]any
	if err := json.Unmarshal(secondRaw, &second); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(second["builders"], first["builders"]) {
		t.Fatalf("builders changed: got %#v want %#v", second["builders"], first["builders"])
	}
	if !reflect.DeepEqual(second["source_revisions"], first["source_revisions"]) {
		t.Fatalf("source revisions changed: got %#v want %#v", second["source_revisions"], first["source_revisions"])
	}
	if !reflect.DeepEqual(second["reviewer_routing"], payload["reviewer_routing"]) {
		t.Fatalf("routing not updated: %#v", second["reviewer_routing"])
	}
	nativeRaw, err := os.ReadFile(filepath.Join(env.userHome, ".config", "opencode", "opencode.json"))
	if err != nil || string(nativeRaw) != "{broken" {
		t.Fatalf("native changed: err=%v raw=%q", err, nativeRaw)
	}
}

func TestAgentSettingsRequestShapeMismatchRefused(t *testing.T) {
	t.Run("builders present while opencode off", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeGeneralSettings(t, env, true, true, false, true)
		data := dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
		for _, action := range []string{"preview", "save"} {
			body := postAgentSettings(t, env, map[string]any{
				"action":           action,
				"expected":         data["editor_revision"],
				"reviewers":        reviewerDraftPayload(),
				"reviewer_routing": reviewerRoutingPayload(),
				"builders":         buildersDraftPayload(),
			})
			if body["ok"] != false || body["code"] != "agent-settings-source-changed" || body["error"] != "agent-settings-source-changed" {
				t.Fatalf("%s: %#v", action, body)
			}
		}
	})
	t.Run("builders missing or null while opencode on", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeGeneralSettings(t, env, true, true, true, true)
		writeOpencode(t, env, providerFixture())
		data := dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
		for _, action := range []string{"preview", "save"} {
			missing := postAgentSettings(t, env, map[string]any{
				"action":           action,
				"expected":         data["editor_revision"],
				"reviewers":        reviewerDraftPayload(),
				"reviewer_routing": reviewerRoutingPayload(),
			})
			if missing["ok"] != false || missing["code"] != "agent-settings-source-changed" || missing["error"] != "agent-settings-source-changed" {
				t.Fatalf("%s missing: %#v", action, missing)
			}
			nullBuilders := postAgentSettings(t, env, map[string]any{
				"action":           action,
				"expected":         data["editor_revision"],
				"reviewers":        reviewerDraftPayload(),
				"reviewer_routing": reviewerRoutingPayload(),
				"builders":         nil,
			})
			if nullBuilders["ok"] != false || nullBuilders["code"] != "agent-settings-source-changed" || nullBuilders["error"] != "agent-settings-source-changed" {
				t.Fatalf("%s null: %#v", action, nullBuilders)
			}
		}
	})
}

func TestAgentSettingsReconcileGuards(t *testing.T) {
	t.Run("opencode off is refused", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeGeneralSettings(t, env, true, true, false, true)
		data := dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
		body := postAgentSettings(t, env, map[string]any{"action": "reconcile", "expected": data["editor_revision"]})
		if body["ok"] != false || body["error"] != "agent-disabled: opencode" {
			t.Fatalf("reconcile: %#v", body)
		}
	})
	t.Run("null builders is uninitialized", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeGeneralSettings(t, env, true, true, false, true)
		data := dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
		saved := postAgentSettings(t, env, map[string]any{
			"action":           "save",
			"expected":         data["editor_revision"],
			"reviewers":        reviewerDraftPayload(),
			"reviewer_routing": reviewerRoutingPayload(),
		})
		if saved["ok"] != true {
			t.Fatalf("save: %#v", saved)
		}
		writeGeneralSettings(t, env, true, true, true, true)
		writeOpencode(t, env, providerFixture())
		data = dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
		body := postAgentSettings(t, env, map[string]any{"action": "reconcile", "expected": data["editor_revision"]})
		if body["ok"] != false || body["error"] != "agent-settings-uninitialized" {
			t.Fatalf("reconcile: %#v", body)
		}
	})
	t.Run("v1 settings preserved on reconcile", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeGeneralSettings(t, env, true, true, true, true)
		writeOpencode(t, env, providerFixture())
		v1 := `{"schema_version":1,"revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","reviewers":{"claude":{"model":"sonnet","effort":"xhigh"},"codex":{"model":"gpt-5.6-luna","effort":"xhigh"}},"builders":{"default":{"connection":"conn","model":"m","effort":null,"credential":{"kind":"native"},"routing":null},"fallback":{"connection":"conn","model":"m","effort":null,"credential":{"kind":"native"},"routing":null}},"source_revisions":{"opencode.json":"absent","opencode.jsonc":"absent"}}`
		writeJaxosFile(t, env, "agent-settings.json", v1, 0o600)
		data := dataOf(t, env.do(t, "GET", "/api/agent-settings", "", nil))
		body := postAgentSettings(t, env, map[string]any{"action": "reconcile", "expected": data["editor_revision"]})
		if body["ok"] != true {
			t.Fatalf("reconcile: %#v", body)
		}
		raw, err := os.ReadFile(filepath.Join(env.jaxosHome, "agent-settings.json"))
		if err != nil {
			t.Fatal(err)
		}
		var parsed map[string]any
		if err := json.Unmarshal(raw, &parsed); err != nil {
			t.Fatal(err)
		}
		if parsed["schema_version"] != float64(1) {
			t.Fatalf("schema_version not preserved: %s", raw)
		}
		if _, hasRouting := parsed["reviewer_routing"]; hasRouting {
			t.Fatalf("v1 must not gain reviewer_routing: %s", raw)
		}
		reviewers := parsed["reviewers"].(map[string]any)
		if _, hasAgy := reviewers["agy"]; hasAgy {
			t.Fatalf("v1 must not gain reviewers.agy: %s", raw)
		}
	})
}

func TestAgentSettingsMalformedGeneralSettingsRefused(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.ModelLister = func(context.Context, string) map[string]map[string]any {
			t.Fatal("model lister must not be called")
			return nil
		}
	})
	writeJaxosFile(t, env, "settings.json", "{broken", 0o600)
	if err := os.MkdirAll(filepath.Join(env.userHome, ".config", "opencode", "opencode.json"), 0o700); err != nil {
		t.Fatal(err)
	}
	getBody := decodeBody(t, env.do(t, "GET", "/api/agent-settings", "", nil))
	if getBody["ok"] != false || getBody["error"] != "settings-malformed" {
		t.Fatalf("GET: %#v", getBody)
	}
	postBody := decodeBody(t, env.do(t, "POST", "/api/agent-settings", `{"action":"preview"}`, map[string]string{"Content-Type": "application/json"}))
	if postBody["ok"] != false || postBody["error"] != "settings-malformed" {
		t.Fatalf("POST: %#v", postBody)
	}
}

func TestAgentSettingsOpenCodeOffMalformedAgentSettingsRefused(t *testing.T) {
	env := newTestEnv(t, nil)
	writeGeneralSettings(t, env, true, true, false, true)
	writeJaxosFile(t, env, "agent-settings.json", "{broken", 0o600)
	body := decodeBody(t, env.do(t, "GET", "/api/agent-settings", "", nil))
	if body["ok"] != false || body["error"] != "agent-settings-malformed" {
		t.Fatalf("GET: %#v", body)
	}
}
