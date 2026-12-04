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
	intent := Intent{Kind: "save-settings", Reviewers: &reviewers, Builders: &builders}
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
