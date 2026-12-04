package httpapi

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/integrations"
	"github.com/rafachavantes/jax-os/internal/inventory"
)

func writeOpenCodeSettings(t *testing.T, env *testEnv) []byte {
	t.Helper()
	doc := `{"schema_version":1,"revision":"` + strings.Repeat("a", 32) + `","reviewers":{"claude":{"model":"sonnet","effort":"xhigh"},"codex":{"model":"gpt-5.6-luna","effort":"xhigh"}},"builders":{"default":{"connection":"c","model":"m","effort":null,"credential":{"kind":"native"},"routing":null},"fallback":{"connection":"c","model":"m","effort":null,"credential":{"kind":"native"},"routing":null}},"source_revisions":{"opencode.json":"absent","opencode.jsonc":"absent"}}`
	if err := os.MkdirAll(env.jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(env.jaxosHome, "agent-settings.json")
	if err := os.WriteFile(path, []byte(doc), 0o600); err != nil {
		t.Fatal(err)
	}
	return []byte(doc)
}

func writeOpenCodePermissionFixture(t *testing.T, env *testEnv) string {
	t.Helper()
	writeOpenCodeSettings(t, env)
	dir := filepath.Join(env.userHome, ".config", "opencode")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	source := `{
  // permission fixture
  "permission": {"skill": {"asked": "ask"}}
}
`
	if err := os.WriteFile(filepath.Join(dir, "opencode.jsonc"), []byte(source), 0o600); err != nil {
		t.Fatal(err)
	}
	return dir
}

func findInventoryItem(t *testing.T, env *testEnv, executor, name string) inventory.Item {
	t.Helper()
	roots := inventory.DefaultRoots(env.userHome, env.jaxosHome)
	for _, item := range inventory.Snapshot(roots).Executors[executor].Items {
		if item.Name == name {
			return item
		}
	}
	t.Fatalf("item %s missing from %s", name, executor)
	return inventory.Item{}
}

func previewInventory(t *testing.T, env *testEnv, itemID, change string) map[string]any {
	t.Helper()
	status, body := postInventory(t, env, map[string]any{"action": "preview", "itemId": itemID, "change": change})
	if status != 200 || body["ok"] != true {
		t.Fatalf("preview status=%d body=%#v", status, body)
	}
	return body["data"].(map[string]any)
}

func applyInventory(t *testing.T, env *testEnv, itemID, change, revision, operationID string) (int, map[string]any) {
	t.Helper()
	return postInventory(t, env, map[string]any{
		"action": "apply", "itemId": itemID, "change": change,
		"expectedRevision": revision, "operationId": operationID,
	})
}

func TestToolsMergedEnvelopeAndEmptyRecovery(t *testing.T) {
	env := newTestEnv(t, nil)
	writeToolFixtures(t, env)
	body := decodeBody(t, env.do(t, "GET", "/api/tools", "", nil))
	data := body["data"].(map[string]any)
	for _, key := range []string{"executors", "recovery", "claude", "codex", "opencode", "agy"} {
		if _, ok := data[key]; !ok {
			t.Fatalf("missing %s: %#v", key, data)
		}
	}
	if _, ok := data["recovery"].([]any); !ok {
		t.Fatalf("recovery is not an array: %#v", data["recovery"])
	}
	inventoryData := dataOf(t, env.do(t, "GET", "/api/tools/inventory", "", nil))
	if recovery, ok := inventoryData["recovery"].([]any); !ok || len(recovery) != 0 {
		t.Fatalf("inventory recovery: %#v", inventoryData["recovery"])
	}
}

func TestInventoryPartialPublicationRecoveryLifecycle(t *testing.T) {
	env := newTestEnv(t, nil)
	writeOpenCodePermissionFixture(t, env)
	settingsPath := filepath.Join(env.jaxosHome, "agent-settings.json")
	original, err := os.ReadFile(settingsPath)
	if err != nil {
		t.Fatal(err)
	}
	item := findInventoryItem(t, env, "opencode", "asked")
	preview := previewInventory(t, env, item.ID, "disable")
	operationID := "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"
	hookActive := true
	configedit.PublishRenameHook = func(kind, leaf string) {
		if hookActive && kind == "settings" && leaf == "agent-settings.json" {
			_ = os.Remove(settingsPath)
			_ = os.Mkdir(settingsPath, 0o700)
		}
	}
	status, applied := applyInventory(t, env, item.ID, "disable", preview["revision"].(string), operationID)
	hookActive = false
	configedit.PublishRenameHook = nil
	if status != 200 || applied["ok"] != true {
		t.Fatalf("apply status=%d body=%#v", status, applied)
	}
	if effect := applied["data"].(map[string]any)["effect"]; effect != "activation-pending" {
		t.Fatalf("apply effect: %#v", applied)
	}
	if err := os.Remove(settingsPath); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(settingsPath, original, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(settingsPath + ".bak-" + operationID); err != nil {
		t.Fatalf("expected operation backup: %v", err)
	}
	recheckStatus, rechecked := postInventory(t, env, map[string]any{"action": "recheck", "operationId": operationID})
	if recheckStatus != 200 || rechecked["ok"] != true {
		t.Fatalf("recheck: status=%d body=%#v", recheckStatus, rechecked)
	}
	view := rechecked["data"].(map[string]any)
	if view["stage"] != "activation-pending" {
		t.Fatalf("recheck stage: %#v", view)
	}
	previewStatus, previewReconcile := postInventory(t, env, map[string]any{"action": "preview-reconcile", "operationId": operationID})
	if previewStatus != 200 || previewReconcile["ok"] != true {
		t.Fatalf("preview-reconcile: status=%d body=%#v", previewStatus, previewReconcile)
	}
	confirmation := previewReconcile["data"].(map[string]any)["revision"].(string)
	reconcileStatus, reconciled := postInventory(t, env, map[string]any{
		"action": "reconcile", "operationId": operationID, "expectedRevision": confirmation,
	})
	if reconcileStatus != 200 || reconciled["ok"] != true {
		t.Fatalf("reconcile: status=%d body=%#v", reconcileStatus, reconciled)
	}
	opData := dataOf(t, env.do(t, "GET", "/api/tools/inventory?operation="+operationID, "", nil))
	if opData["stage"] != "applied" {
		t.Fatalf("operation not settled: %#v", opData)
	}
}

func TestInventoryConflictPaths(t *testing.T) {
	env := newTestEnv(t, nil)
	writeOpenCodePermissionFixture(t, env)
	item := findInventoryItem(t, env, "opencode", "asked")
	preview := previewInventory(t, env, item.ID, "disable")
	stale := strings.Repeat("0", 64)
	operationID := "bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb"
	status, body := applyInventory(t, env, item.ID, "disable", stale, operationID)
	if status != http.StatusConflict || body["effect"] != "not-applied" {
		t.Fatalf("stale: status=%d body=%#v", status, body)
	}
	view, err := db.ReadInventoryOperation(t.Context(), env.handle.Reader(), operationID)
	if err != nil || view != nil {
		t.Fatalf("stale apply must not persist: %#v %v", view, err)
	}
	status, body = applyInventory(t, env, item.ID, "disable", preview["revision"].(string), "cccccccc-3333-4333-8333-cccccccccccc")
	if status != 200 || body["ok"] != true {
		t.Fatalf("initial apply: status=%d body=%#v", status, body)
	}
	if status, body := postInventory(t, env, map[string]any{"action": "preview-reconcile", "operationId": "cccccccc-3333-4333-8333-cccccccccccc"}); status != http.StatusConflict {
		t.Fatalf("non-partial preview-reconcile: status=%d body=%#v", status, body)
	}
	if status, body := postInventory(t, env, map[string]any{"action": "reconcile", "operationId": "cccccccc-3333-4333-8333-cccccccccccc", "expectedRevision": strings.Repeat("a", 64)}); status != http.StatusConflict {
		t.Fatalf("non-partial reconcile: status=%d body=%#v", status, body)
	}
}

func TestInventoryUnconfirmedFailureIs500AndAudited(t *testing.T) {
	env := newTestEnv(t, nil)
	writeOpenCodePermissionFixture(t, env)
	item := findInventoryItem(t, env, "opencode", "asked")
	preview := previewInventory(t, env, item.ID, "disable")
	operationID := "dddddddd-4444-4444-8444-dddddddddddd"
	configedit.PublishRenameHook = func(kind, leaf string) {
		if kind == "native" && leaf == "opencode.jsonc" {
			path := filepath.Join(env.userHome, ".config", "opencode", "opencode.jsonc")
			_ = os.Remove(path)
			_ = os.Mkdir(path, 0o700)
		}
	}
	defer func() { configedit.PublishRenameHook = nil }()
	status, body := applyInventory(t, env, item.ID, "disable", preview["revision"].(string), operationID)
	if status != http.StatusInternalServerError {
		t.Fatalf("status=%d body=%#v", status, body)
	}
	if body["effect"] != "unconfirmed" {
		t.Fatalf("effect: %#v", body)
	}
	opData := dataOf(t, env.do(t, "GET", "/api/tools/inventory?operation="+operationID, "", nil))
	if opData["stage"] != "unconfirmed" {
		t.Fatalf("audit stage: %#v", opData)
	}
}

func TestCodexDirectorySkillInitialDisableEnable(t *testing.T) {
	env := newTestEnv(t, nil)
	writeToolFixtures(t, env)
	item := findInventoryItem(t, env, "codex", "install")
	preview := previewInventory(t, env, item.ID, "disable")
	operationID := "eeeeeeee-5555-4555-8555-eeeeeeeeeeee"
	status, body := applyInventory(t, env, item.ID, "disable", preview["revision"].(string), operationID)
	if status != 200 || body["ok"] != true {
		t.Fatalf("disable: status=%d body=%#v", status, body)
	}
	configPath := filepath.Join(env.codexDir, "config.toml")
	raw, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), "[[skills.config]]") || !strings.Contains(string(raw), "enabled = false") {
		t.Fatalf("entry not created: %s", raw)
	}
	item = findInventoryItem(t, env, "codex", "install")
	preview = previewInventory(t, env, item.ID, "enable")
	status, body = applyInventory(t, env, item.ID, "enable", preview["revision"].(string), "ffffffff-6666-4666-8666-ffffffffffff")
	if status != 200 || body["ok"] != true {
		t.Fatalf("enable: status=%d body=%#v", status, body)
	}
	raw, err = os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "[[skills.config]]") {
		t.Fatalf("entry not removed: %s", raw)
	}
}

func TestOpenCodeDirectorySkillInitialDisableEnable(t *testing.T) {
	env := newTestEnv(t, nil)
	writeOpenCodeSettings(t, env)
	dir := filepath.Join(env.userHome, ".config", "opencode")
	if err := os.MkdirAll(filepath.Join(dir, "skills", "dirskill"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "skills", "dirskill", "SKILL.md"), []byte("---\ndescription: Dir\n---\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	item := findInventoryItem(t, env, "opencode", "dirskill")
	preview := previewInventory(t, env, item.ID, "disable")
	status, body := applyInventory(t, env, item.ID, "disable", preview["revision"].(string), "abababab-7777-4777-8777-abababababab")
	if status != 200 || body["ok"] != true {
		t.Fatalf("disable: status=%d body=%#v", status, body)
	}
	count := 0
	for _, candidate := range inventory.Snapshot(inventory.DefaultRoots(env.userHome, env.jaxosHome)).Executors["opencode"].Items {
		if candidate.Name == "dirskill" {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("expected one joined item, got %d", count)
	}
	item = findInventoryItem(t, env, "opencode", "dirskill")
	preview = previewInventory(t, env, item.ID, "enable")
	status, body = applyInventory(t, env, item.ID, "enable", preview["revision"].(string), "cdcdcdcd-8888-4888-8888-cdcdcdcdcdcd")
	if status != 200 || body["ok"] != true {
		t.Fatalf("enable: status=%d body=%#v", status, body)
	}
}

func TestOpenRouterNativeCredentialRevisionRotates(t *testing.T) {
	var calls int32
	var lastAuth atomic.Value
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&calls, 1)
		lastAuth.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":{"endpoints":[{"tag":"a","provider_name":"A","pricing":{"prompt":"0.000001","completion":"0.000002"}}]}}`))
	}))
	defer server.Close()
	env := newTestEnv(t, func(opts *Options) {
		opts.OpenRouterClient = integrations.NewOpenRouterClientWithOrigin(server.Client(), nil, server.URL)
	})
	dataHome := filepath.Join(env.userHome, "data")
	t.Setenv("XDG_DATA_HOME", dataHome)
	dir := filepath.Join(env.userHome, ".config", "opencode")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	source := `{"provider":{"conn":{"npm":"@openrouter/ai-sdk-provider","models":{"author/model":{"id":"author/model"}}}}}`
	if err := os.WriteFile(filepath.Join(dir, "opencode.json"), []byte(source), 0o600); err != nil {
		t.Fatal(err)
	}
	authPath := filepath.Join(dataHome, "opencode", "auth.json")
	if err := os.MkdirAll(filepath.Dir(authPath), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(authPath, []byte(`{"conn":{"type":"api","key":"token-one"}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	get := func() map[string]any {
		return dataOf(t, env.do(t, "GET", "/api/opencode-providers/endpoints?connection=conn&model=author/model", "", nil))
	}
	get()
	if atomic.LoadInt32(&calls) != 1 || lastAuth.Load() != "Bearer token-one" {
		t.Fatalf("first call: calls=%d auth=%v", calls, lastAuth.Load())
	}
	if err := os.WriteFile(authPath, []byte(`{"conn":{"type":"api","key":"token-two"}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	get()
	if atomic.LoadInt32(&calls) != 2 || lastAuth.Load() != "Bearer token-two" {
		t.Fatalf("rotation did not bust cache: calls=%d auth=%v", calls, lastAuth.Load())
	}
}

func TestInventoryPerItemPendingConflict(t *testing.T) {
	env := newTestEnv(t, nil)
	writeOpenCodePermissionFixture(t, env)
	item := findInventoryItem(t, env, "opencode", "asked")
	if _, err := db.InsertMutation(t.Context(), env.handle.Writer(), db.MutationEntry{
		"ts": core.FormatTS(env.now), "kind": db.InventoryKind,
		"operationId": "99887766-1111-4222-8333-998877665544", "itemId": item.ID,
		"change": "disable", "stage": "pending", "outcome": "pending",
	}, env.now); err != nil {
		t.Fatal(err)
	}
	preview := previewInventory(t, env, item.ID, "disable")
	status, body := applyInventory(t, env, item.ID, "disable", preview["revision"].(string), "99887766-2222-4222-8333-998877665544")
	if status != http.StatusConflict {
		t.Fatalf("per-item pending: status=%d body=%#v", status, body)
	}
}

func TestInventoryAuditFinalizationFailureIs500WithData(t *testing.T) {
	env := newTestEnv(t, nil)
	writeToolFixtures(t, env)
	item := findInventoryItem(t, env, "claude", "p@market")
	preview := previewInventory(t, env, item.ID, "disable")
	env.write(t, func(tx *db.Tx) error {
		_, err := tx.ExecContext(t.Context(), `CREATE TRIGGER fail_inventory_audit BEFORE UPDATE ON mutations WHEN NEW.ok IS NOT NULL BEGIN SELECT RAISE(ABORT, 'audit boom'); END`)
		return err
	})
	operationID := "12345678-9999-4999-8999-123456789abc"
	status, body := applyInventory(t, env, item.ID, "disable", preview["revision"].(string), operationID)
	if status != http.StatusInternalServerError {
		t.Fatalf("status=%d body=%#v", status, body)
	}
	data, ok := body["data"].(map[string]any)
	if !ok || data["effect"] != "applied" {
		t.Fatalf("required data missing: %#v", body)
	}
	if body["audit"] != "pending" {
		t.Fatalf("audit state: %#v", body)
	}
	env.write(t, func(tx *db.Tx) error {
		_, err := tx.ExecContext(t.Context(), `DROP TRIGGER fail_inventory_audit`)
		return err
	})
	view, err := db.ReadInventoryOperation(t.Context(), env.handle.Reader(), operationID)
	if err != nil || view == nil {
		t.Fatalf("audit row missing: %#v %v", view, err)
	}
}
