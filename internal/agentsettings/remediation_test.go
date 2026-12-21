package agentsettings

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSnapshotSanitizesUnsafeBaseURL(t *testing.T) {
	paths := testPaths(t)
	writeNative(t, paths.OpenCodeJSON, `{
  "provider": {
    "conn": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {"baseURL": "https://user:secretpass@provider.example/v1?api_key=tok123"},
      "models": {"m": {"id": "m"}}
    }
  }
}
`)
	snapshot, err := SnapshotOf(paths, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(snapshot.Connections) != 1 {
		t.Fatalf("connections: %#v", snapshot.Connections)
	}
	if snapshot.Connections[0].BaseURL != nil {
		t.Fatalf("unsafe base URL leaked: %#v", snapshot.Connections[0].BaseURL)
	}
	encoded, err := json.Marshal(snapshot)
	if err != nil {
		t.Fatal(err)
	}
	text := string(encoded)
	if strings.Contains(text, "secretpass") || strings.Contains(text, "tok123") {
		t.Fatalf("credential leaked: %s", text)
	}
}

func TestSnapshotReadsEnvFileCredential(t *testing.T) {
	paths := testPaths(t)
	writeNative(t, paths.OpenCodeJSON, `{
  "provider": {
    "conn": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {"apiKey": "{env:OPENROUTER_API_KEY}"},
      "models": {"m": {"id": "m"}}
    }
  }
}
`)
	writeNative(t, paths.Env, "OPENROUTER_API_KEY=file-only-value\n")
	if err := os.Chmod(paths.Env, 0o600); err != nil {
		t.Fatal(err)
	}
	snapshot, err := SnapshotOf(paths, func(string) (string, bool) { return "", false })
	if err != nil {
		t.Fatal(err)
	}
	if len(snapshot.Connections) != 1 {
		t.Fatalf("connections: %#v", snapshot.Connections)
	}
	row := snapshot.Connections[0]
	if row.Health != "registered" || row.Credential == nil || row.Credential.Env != "OPENROUTER_API_KEY" {
		t.Fatalf("file-only credential not healthy: %#v", row)
	}
	if _, err := os.Stat(filepath.Join(paths.JaxosHome, "missing")); !os.IsNotExist(err) {
		t.Fatal(err)
	}
}

func TestRejectedSaveLeavesFilesUntouched(t *testing.T) {
	paths := testPaths(t)
	src := `{
  "provider": {
    "conn": {
      "npm": "@openrouter/ai-sdk-provider",
      "models": {"m": {"id": "m", "variants": {"high": {"reasoning": {"effort": "high"}}}}}
    }
  }
}
`
	writeNative(t, paths.OpenCodeJSON, src)
	revision := revisionOf(t, paths)
	reviewers, builders := validDraft()
	routing := validRouting()
	intent := Intent{Kind: "save-settings", Reviewers: &reviewers, ReviewerRouting: &routing, Builders: &builders}
	if _, err := Apply(paths, intent, revision, "99999999-9999-4999-8999-999999999999"); err == nil {
		t.Fatal("expected profile validation refusal")
	}
	raw, err := os.ReadFile(paths.OpenCodeJSON)
	if err != nil {
		t.Fatal(err)
	}
	if string(raw) != src {
		t.Fatalf("native file changed: %s", raw)
	}
	if _, err := os.Stat(paths.Settings); !os.IsNotExist(err) {
		t.Fatalf("settings should be absent: %v", err)
	}
	backups, err := filepath.Glob(filepath.Join(paths.OpenCodeDir, "*.bak-*"))
	if err != nil {
		t.Fatal(err)
	}
	if len(backups) != 0 {
		t.Fatalf("unexpected backups: %#v", backups)
	}
}

func TestParseVerboseModelsSkipsHeaderLines(t *testing.T) {
	text := "xai/grok-3\n{\"id\":\"grok-3\",\"name\":\"Grok 3\",\"limit\":{\"context\":131072,\"output\":8192},\"api\":{\"npm\":\"@ai-sdk/xai\"}}\nxai/grok-4\n{\"id\":\"grok-4\",\"variants\":{\"high\":{\"reasoningEffort\":\"high\"}}}\n"
	models := ParseVerboseModels(text)
	if len(models) != 2 {
		t.Fatalf("models: %#v", models)
	}
	if models["grok-3"]["name"] != "Grok 3" || models["grok-3"]["npm"] != "@ai-sdk/xai" {
		t.Fatalf("metadata: %#v", models["grok-3"])
	}
	if models["grok-4"]["variants"] == nil {
		t.Fatalf("variants: %#v", models["grok-4"])
	}
	if bad := ParseVerboseModels("xai/grok-3\n{\"name\":\"missing id\"}\n"); len(bad) != 0 {
		t.Fatalf("invalid shape should be empty: %#v", bad)
	}
}

func TestSnapshotModelListerPopulatesCatalogAndCaches(t *testing.T) {
	invalidateModelCatalog()
	paths := testPaths(t)
	writeNative(t, paths.OpenCodeJSON, `{"provider":{"conn":{"npm":"@ai-sdk/xai"}}}`)
	calls := 0
	lister := func(context.Context, string) map[string]map[string]any {
		calls++
		return map[string]map[string]any{
			"grok-3":                  {"id": "grok-3", "api": map[string]any{"npm": "@ai-sdk/xai"}},
			"jaxflow-builder-default": {"id": "jaxflow-builder-default"},
		}
	}
	options := SnapshotOptions{Context: context.Background(), ModelLister: lister}
	snapshot, err := SnapshotOfWithOptions(paths, options)
	if err != nil {
		t.Fatal(err)
	}
	if len(snapshot.Connections) != 1 {
		t.Fatalf("connections: %#v", snapshot.Connections)
	}
	models := snapshot.Connections[0].Models
	if len(models) != 1 || models[0].ID != "grok-3" || models[0].Origin != "catalog" {
		t.Fatalf("catalog models: %#v", models)
	}
	if _, err := SnapshotOfWithOptions(paths, options); err != nil {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Fatalf("catalog should be cached: calls=%d", calls)
	}
	revision, err := EditorRevisionOf(paths)
	if err != nil {
		t.Fatal(err)
	}
	model := map[string]any{"id": "m"}
	if _, err := Apply(paths, Intent{Kind: "save-model", Connection: &ConnectionDraft{ID: "conn"}, Model: model}, revision, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"); err != nil {
		t.Fatal(err)
	}
	if _, err := SnapshotOfWithOptions(paths, options); err != nil {
		t.Fatal(err)
	}
	if calls != 2 {
		t.Fatalf("cache should be invalidated on save-model: calls=%d", calls)
	}
}

func TestSnapshotOAuthWithoutExplicitNPMSkipsCatalogAndMarksIncompatible(t *testing.T) {
	invalidateModelCatalog()
	paths := testPaths(t)
	writeNative(t, paths.Auth, `{"openai":{"type":"oauth"}}`)
	writeNative(t, paths.OpenCodeJSON, `{"provider":{"openai":{"models":{"gpt-5":{"id":"gpt-5"}}}}}`)
	queried := []string{}
	lister := func(_ context.Context, cid string) map[string]map[string]any {
		queried = append(queried, cid)
		return map[string]map[string]any{
			"gpt-5": {"id": "gpt-5", "npm": "@ai-sdk/openai"},
		}
	}
	snapshot, err := SnapshotOfWithOptions(paths, SnapshotOptions{Context: context.Background(), ModelLister: lister})
	if err != nil {
		t.Fatal(err)
	}
	if len(queried) != 0 {
		t.Fatalf("oauth without explicit npm must not query catalog: %#v", queried)
	}
	if len(snapshot.Connections) != 1 {
		t.Fatalf("connections: %#v", snapshot.Connections)
	}
	conn := snapshot.Connections[0]
	if conn.Auth != "oauth" || conn.Adapter != nil {
		t.Fatalf("unexpected oauth connection: %#v", conn)
	}
	if len(conn.Models) != 1 || conn.Models[0].Compatible || conn.Models[0].Reason == nil || *conn.Models[0].Reason != "unsupported-transport" {
		t.Fatalf("override model should be incompatible: %#v", conn.Models)
	}
}

func TestSnapshotSortsEffortsSemantically(t *testing.T) {
	invalidateModelCatalog()
	paths := testPaths(t)
	writeNative(t, paths.OpenCodeJSON, `{
  "provider": {
    "conn": {
      "npm": "@ai-sdk/openai-compatible",
      "models": {
        "m": {
          "id": "m",
          "variants": {
            "high": {"reasoningEffort": "high"},
            "low": {"reasoningEffort": "low"},
            "max": {"reasoningEffort": "max"},
            "medium": {"reasoningEffort": "medium"},
            "minimal": {"reasoningEffort": "minimal"},
            "none": {"reasoningEffort": "none"},
            "xhigh": {"reasoningEffort": "xhigh"},
            "zeta": {"reasoningEffort": "zeta"},
            "alpha": {"reasoningEffort": "alpha"}
          }
        }
      }
    }
  }
}`)
	snapshot, err := SnapshotOf(paths, nil)
	if err != nil {
		t.Fatal(err)
	}
	got := snapshot.Connections[0].Models[0].Efforts
	want := []string{"none", "minimal", "low", "medium", "high", "xhigh", "max", "alpha", "zeta"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("efforts=%#v want=%#v", got, want)
	}
}

func TestSaveModelInheritsCatalogAndPrefersNativeOverride(t *testing.T) {
	invalidateModelCatalog()
	paths := testPaths(t)
	writeNative(t, paths.OpenCodeJSON, `{"provider":{"xai":{"npm":"@ai-sdk/xai"}}}`)
	lister := func(context.Context, string) map[string]map[string]any {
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
					"low":  map[string]any{"reasoningEffort": "low"},
					"high": map[string]any{"reasoningEffort": "high"},
				},
			},
		}
	}
	opts := MutationOptions{Context: context.Background(), ModelLister: lister}
	revision := revisionOf(t, paths)
	intent := Intent{
		Kind:       "save-model",
		Connection: &ConnectionDraft{ID: "xai"},
		Model:      map[string]any{"id": "grok-3", "label": "Grok Custom"},
	}
	if _, err := ApplyWithOptions(paths, intent, revision, "11111111-1111-4111-8111-111111111111", opts); err != nil {
		t.Fatalf("save-model from catalog: %v", err)
	}
	set, err := LoadSources(paths)
	if err != nil {
		t.Fatal(err)
	}
	grok := set.Values["opencode.json"]["provider"].(map[string]any)["xai"].(map[string]any)["models"].(map[string]any)["grok-3"].(map[string]any)
	if grok["name"] != "Grok Custom" {
		t.Fatalf("label not updated: %#v", grok)
	}
	limit, _ := grok["limit"].(map[string]any)
	if contextVal, ok := NumericInt(limit["context"]); !ok || contextVal != 131072 {
		t.Fatalf("limit not inherited from catalog: %#v", grok)
	}
	variants, _ := grok["variants"].(map[string]any)
	if len(variants) != 2 || variants["high"] == nil || variants["low"] == nil {
		t.Fatalf("variants not inherited from catalog: %#v", grok)
	}

	// Native override takes precedence over discovered catalog on save-settings.
	revision = revisionOf(t, paths)
	effort := "high"
	reviewers, builders := validDraft()
	builders.Default = BuilderProfile{Connection: "xai", Model: "grok-3", Effort: &effort, Credential: CredentialRef{Kind: "native"}}
	builders.Fallback = BuilderProfile{Connection: "xai", Model: "grok-3", Effort: &effort, Credential: CredentialRef{Kind: "native"}}
	if _, err := ApplyWithOptions(paths, Intent{Kind: "save-settings", Reviewers: &reviewers, ReviewerRouting: &ReviewerRouting{Claude: "codex", Codex: "claude", Agy: "codex"}, Builders: &builders}, revision, "22222222-2222-4222-8222-222222222222", opts); err != nil {
		t.Fatalf("save-settings with native override: %v", err)
	}
	set, err = LoadSources(paths)
	if err != nil {
		t.Fatal(err)
	}
	alias := set.Values["opencode.json"]["provider"].(map[string]any)["xai"].(map[string]any)["models"].(map[string]any)["jaxflow-builder-default"].(map[string]any)
	if alias["name"] != "Grok Custom" {
		t.Fatalf("native override should take precedence over catalog: %#v", alias)
	}
}

func TestRemoveModelBlacklistsDiscoveredCatalogModel(t *testing.T) {
	invalidateModelCatalog()
	paths := testPaths(t)
	writeNative(t, paths.OpenCodeJSON, `{"provider":{"xai":{"npm":"@ai-sdk/xai","models":{"grok-3":{"id":"grok-3"},"custom-only":{"id":"custom-only"}}}}}`)
	lister := func(context.Context, string) map[string]map[string]any {
		return map[string]map[string]any{
			"grok-3": {"id": "grok-3", "npm": "@ai-sdk/xai"},
		}
	}
	opts := MutationOptions{Context: context.Background(), ModelLister: lister}
	revision := revisionOf(t, paths)
	if _, err := ApplyWithOptions(paths, Intent{Kind: "remove-model", Connection: &ConnectionDraft{ID: "xai"}, ModelID: "custom-only"}, revision, "33333333-3333-4333-8333-333333333333", opts); err != nil {
		t.Fatal(err)
	}
	set, err := LoadSources(paths)
	if err != nil {
		t.Fatal(err)
	}
	xai := set.Values["opencode.json"]["provider"].(map[string]any)["xai"].(map[string]any)
	if bl, ok := xai["blacklist"]; ok {
		t.Fatalf("override-only model should not be blacklisted: %#v", bl)
	}
	revision = revisionOf(t, paths)
	if _, err := ApplyWithOptions(paths, Intent{Kind: "remove-model", Connection: &ConnectionDraft{ID: "xai"}, ModelID: "grok-3"}, revision, "44444444-4444-4444-8444-444444444444", opts); err != nil {
		t.Fatal(err)
	}
	set, err = LoadSources(paths)
	if err != nil {
		t.Fatal(err)
	}
	xai = set.Values["opencode.json"]["provider"].(map[string]any)["xai"].(map[string]any)
	bl, _ := xai["blacklist"].([]any)
	if len(bl) != 1 || bl[0] != "grok-3" {
		t.Fatalf("catalog model should be blacklisted on removal: %#v", xai["blacklist"])
	}
}
