package agentsettings

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func testPaths(t *testing.T) Paths {
	t.Helper()
	root := t.TempDir()
	jaxos := filepath.Join(root, "jaxos")
	home := filepath.Join(root, "home")
	paths := DefaultPaths(jaxos, home)
	paths.Auth = filepath.Join(root, "data", "opencode", "auth.json")
	if err := os.MkdirAll(filepath.Dir(paths.Auth), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(paths.OpenCodeDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(jaxos, 0o700); err != nil {
		t.Fatal(err)
	}
	return paths
}

func writeNative(t *testing.T, path, text string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
}

func revisionOf(t *testing.T, paths Paths) EditorRevision {
	t.Helper()
	revision, err := EditorRevisionOf(paths)
	if err != nil {
		t.Fatal(err)
	}
	return revision
}

func validDraft() (Reviewers, Builders) {
	effort := "high"
	return Reviewers{
			Claude: ReviewerSpec{Model: "sonnet", Effort: "xhigh"},
			Codex:  ReviewerSpec{Model: "gpt-5.6-luna", Effort: "xhigh"},
		}, Builders{
			Default: BuilderProfile{
				Connection: "conn", Model: "m", Effort: &effort,
				Credential: CredentialRef{Kind: "native"},
			},
			Fallback: BuilderProfile{
				Connection: "conn", Model: "m", Effort: &effort,
				Credential: CredentialRef{Kind: "native"},
			},
		}
}

func TestSaveConnectionPreservesJSONCComments(t *testing.T) {
	paths := testPaths(t)
	src := "{\n  // keep this\n  \"theme\": \"dark\",\n}\n"
	writeNative(t, paths.OpenCodeJSONC, src)
	revision := revisionOf(t, paths)
	draft, _ := ParseProviderConnection(map[string]any{"id": "conn", "adapter": "openai-compatible", "label": "Conn"})
	intent := Intent{Kind: "save-connection", Connection: draft}
	preview, err := Preview(paths, intent, revision)
	if err != nil {
		t.Fatal(err)
	}
	if preview["affected"].([]string)[0] != "opencode.jsonc" {
		t.Fatalf("unexpected affected: %#v", preview["affected"])
	}
	result, err := Apply(paths, intent, revision, "11111111-1111-1111-1111-111111111111")
	if err != nil {
		t.Fatal(err)
	}
	if result.Effect != "published" {
		t.Fatalf("effect: %#v", result)
	}
	if result.Settings != nil {
		t.Fatalf("native-only result settings: %#v", result.Settings)
	}
	wantRevision := revisionOf(t, paths)
	if result.EditorRevision == nil || *result.EditorRevision != wantRevision {
		t.Fatalf("editor revision: got %#v want %#v", result.EditorRevision, wantRevision)
	}
	if result.EditorRevision.Settings != "absent" {
		t.Fatalf("settings revision: %#v", result.EditorRevision)
	}
	raw, _ := os.ReadFile(paths.OpenCodeJSONC)
	if !strings.Contains(string(raw), "// keep this") {
		t.Fatalf("comment lost: %s", raw)
	}
	value, err := configedit.ParseJSONObject(string(raw), true)
	if err != nil {
		t.Fatal(err)
	}
	providers := value["provider"].(map[string]any)
	if providers["conn"].(map[string]any)["npm"] != "@ai-sdk/openai-compatible" {
		t.Fatalf("npm not written: %#v", providers)
	}
}

func TestSaveSettingsPublishesAliasesAndSanitizesSnapshot(t *testing.T) {
	paths := testPaths(t)
	src := `{
  "provider": {
    "conn": {
      "npm": "@ai-sdk/openai-compatible",
      "models": {
        "m": {"id": "m", "variants": {"high": {"reasoningEffort": "high"}}}
      }
    }
  }
}
`
	writeNative(t, paths.OpenCodeJSON, src)
	reviewers, builders := validDraft()
	intent := Intent{Kind: "save-settings", Reviewers: &reviewers, Builders: &builders}
	revision := revisionOf(t, paths)
	result, err := Apply(paths, intent, revision, "22222222-2222-2222-2222-222222222222")
	if err != nil {
		t.Fatal(err)
	}
	if result.Effect != "published" || result.Settings == nil {
		t.Fatalf("unexpected result: %#v", result)
	}
	if result.Settings.Revision != "22222222222222222222222222222222" {
		t.Fatalf("revision: %s", result.Settings.Revision)
	}
	settings, err := ReadSettings(paths.Settings)
	if err != nil || settings == nil {
		t.Fatalf("settings missing: %v", err)
	}
	if !reflect.DeepEqual(result.Settings, settings) {
		t.Fatalf("returned settings differ from persisted: got %#v want %#v", result.Settings, settings)
	}
	wantRevision := revisionOf(t, paths)
	if result.EditorRevision == nil || *result.EditorRevision != wantRevision {
		t.Fatalf("editor revision: got %#v want %#v", result.EditorRevision, wantRevision)
	}
	if settings.Builders.Default.Connection != "conn" {
		t.Fatalf("builder not persisted: %#v", settings.Builders)
	}
	snap, err := SnapshotOf(paths, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(snap.Connections) != 1 {
		t.Fatalf("connections: %#v", snap.Connections)
	}
	for _, model := range snap.Connections[0].Models {
		if strings.HasPrefix(model.ID, "jaxflow-builder-") {
			t.Fatalf("alias leaked: %#v", model)
		}
	}
	if len(snap.Connections[0].UsedBy) != 2 {
		t.Fatalf("used_by: %#v", snap.Connections[0].UsedBy)
	}
}

func TestBindCredentialAndProviderEditsKeepSettings(t *testing.T) {
	paths := testPaths(t)
	src := `{
  "provider": {
    "conn": {
      "npm": "@ai-sdk/openai-compatible",
      "models": {"m": {"id": "m", "variants": {"high": {"reasoningEffort": "high"}}}}
    }
  }
}
`
	writeNative(t, paths.OpenCodeJSON, src)
	reviewers, builders := validDraft()
	revision := revisionOf(t, paths)
	if _, err := Apply(paths, Intent{Kind: "save-settings", Reviewers: &reviewers, Builders: &builders}, revision, "33333333-3333-3333-3333-333333333333"); err != nil {
		t.Fatal(err)
	}
	revision = revisionOf(t, paths)
	bind := Intent{Kind: "bind-credential", Connection: &ConnectionDraft{ID: "conn"}, Credential: &CredentialRef{Kind: "env", Env: "OPENROUTER_API_KEY"}}
	if _, err := Apply(paths, bind, revision, "44444444-4444-4444-4444-444444444444"); err != nil {
		t.Fatal(err)
	}
	raw, _ := os.ReadFile(paths.OpenCodeJSON)
	if !strings.Contains(string(raw), `"{env:OPENROUTER_API_KEY}"`) {
		t.Fatalf("api key ref not written: %s", raw)
	}
	settings, err := ReadSettings(paths.Settings)
	if err != nil || settings == nil {
		t.Fatal(err)
	}
	if settings.Builders.Default.Credential.Kind != "env" || settings.Builders.Default.Credential.Env != "OPENROUTER_API_KEY" {
		t.Fatalf("credential not bound: %#v", settings.Builders.Default.Credential)
	}
}

func TestRepublishSettingsAvoidsExistingOperationBackup(t *testing.T) {
	paths := testPaths(t)
	src := `{"provider":{"conn":{"npm":"@ai-sdk/openai-compatible","models":{"m":{"id":"m","variants":{"high":{"reasoningEffort":"high"}}}}}}}`
	writeNative(t, paths.OpenCodeJSON, src)
	reviewers, builders := validDraft()
	revision := revisionOf(t, paths)
	operation := "55555555-5555-5555-5555-555555555555"
	if _, err := Apply(paths, Intent{Kind: "save-settings", Reviewers: &reviewers, Builders: &builders}, revision, operation); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.Settings+".bak-"+operation, []byte("older"), 0o600); err != nil {
		t.Fatal(err)
	}
	revision = revisionOf(t, paths)
	result, err := RepublishSettings(paths, revision, "66666666-6666-6666-6666-666666666666")
	if err != nil {
		t.Fatalf("reconcile republish failed: %v", err)
	}
	settings, err := ReadSettings(paths.Settings)
	if err != nil || settings == nil {
		t.Fatal(err)
	}
	if settings.Revision != "66666666666666666666666666666666" {
		t.Fatalf("fresh revision not published: %s", settings.Revision)
	}
	if !reflect.DeepEqual(result.Settings, settings) {
		t.Fatalf("returned settings differ from persisted: got %#v want %#v", result.Settings, settings)
	}
	wantRevision := revisionOf(t, paths)
	if result.EditorRevision == nil || *result.EditorRevision != wantRevision {
		t.Fatalf("editor revision: got %#v want %#v", result.EditorRevision, wantRevision)
	}
	if _, err := os.Stat(paths.Settings + ".bak-66666666-6666-6666-6666-666666666666"); err != nil {
		t.Fatalf("expected fresh backup: %v", err)
	}
}

func TestProviderConflictRefusals(t *testing.T) {
	paths := testPaths(t)
	src := `{"provider":{"conn":{"npm":"@ai-sdk/openai-compatible","models":{"m":{"id":"m","variants":{"high":{"reasoningEffort":"high"}}}}}}}`
	writeNative(t, paths.OpenCodeJSON, src)
	reviewers, builders := validDraft()
	revision := revisionOf(t, paths)
	if _, err := Apply(paths, Intent{Kind: "save-settings", Reviewers: &reviewers, Builders: &builders}, revision, "77777777-7777-7777-7777-777777777777"); err != nil {
		t.Fatal(err)
	}
	revision = revisionOf(t, paths)
	remove := Intent{Kind: "remove-model", Connection: &ConnectionDraft{ID: "conn"}, ModelID: "m"}
	if _, err := Apply(paths, remove, revision, "88888888-8888-8888-8888-888888888888"); err == nil {
		t.Fatal("expected referenced-model refusal")
	} else if code, _ := configedit.CodeOf(err); code != "agent-profile-conflict" {
		t.Fatalf("unexpected code: %v", err)
	}
}
