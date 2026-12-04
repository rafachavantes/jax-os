package httpapi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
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

func settingsPostBody(t *testing.T, env *testEnv, action string) string {
	t.Helper()
	rec := env.do(t, "GET", "/api/agent-settings", "", nil)
	data := dataOf(t, rec)
	expected := data["editor_revision"]
	payload := map[string]any{
		"action": action, "expected": expected,
		"reviewers": map[string]any{
			"claude": map[string]any{"model": "sonnet", "effort": "xhigh"},
			"codex":  map[string]any{"model": "gpt-5.6-luna", "effort": "xhigh"},
		},
		"builders": map[string]any{
			"default":  map[string]any{"connection": "conn", "model": "m", "effort": nil, "credential": map[string]any{"kind": "native"}, "routing": nil},
			"fallback": map[string]any{"connection": "conn", "model": "m", "effort": nil, "credential": map[string]any{"kind": "native"}, "routing": nil},
		},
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
	if !strings.Contains(string(settings), `"schema_version":1`) {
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
