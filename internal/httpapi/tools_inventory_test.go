package httpapi

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/inventory"
)

func writeToolFixtures(t *testing.T, env *testEnv) inventory.Data {
	t.Helper()
	if err := os.MkdirAll(env.claudeDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(env.claudeDir, "settings.json"), []byte(`{"enabledPlugins":{"p@market":true}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	install := filepath.Join(env.codexDir, "skills", "install")
	if err := os.MkdirAll(install, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(install, "SKILL.md"), []byte("---\ndescription: Install me\n---\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	return inventory.Snapshot(inventory.DefaultRoots(env.userHome, env.jaxosHome))
}

func postInventory(t *testing.T, env *testEnv, body map[string]any) (int, map[string]any) {
	t.Helper()
	encoded, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	rec := env.do(t, "POST", "/api/tools/inventory", string(encoded), nil)
	return rec.Code, decodeBody(t, rec)
}

func TestToolsAndInventoryReads(t *testing.T) {
	env := newTestEnv(t, nil)
	writeToolFixtures(t, env)
	body := decodeBody(t, env.do(t, "GET", "/api/tools", "", nil))
	if body["ok"] != true {
		t.Fatalf("tools: %#v", body)
	}
	data := body["data"].(map[string]any)
	claude := data["claude"].(map[string]any)
	plugins := claude["plugins"].([]any)
	if len(plugins) != 1 || plugins[0].(map[string]any)["name"] != "p" {
		t.Fatalf("plugins: %#v", plugins)
	}
	inventoryData := dataOf(t, env.do(t, "GET", "/api/tools/inventory", "", nil))
	executors := inventoryData["executors"].(map[string]any)
	if executors["claude"].(map[string]any)["ok"] != true {
		t.Fatalf("inventory: %#v", inventoryData)
	}
}

func TestInventoryDisableLifecycleAndStatuses(t *testing.T) {
	env := newTestEnv(t, nil)
	data := writeToolFixtures(t, env)
	var plugin inventory.Item
	for _, item := range data.Executors["claude"].Items {
		if item.Kind == inventory.KindPlugin {
			plugin = item
		}
	}
	if plugin.ID == "" {
		t.Fatal("plugin fixture missing")
	}
	previewStatus, preview := postInventory(t, env, map[string]any{
		"action": "preview", "itemId": plugin.ID, "change": "disable",
	})
	if previewStatus != 200 || preview["ok"] != true {
		t.Fatalf("preview status=%d body=%#v", previewStatus, preview)
	}
	previewData := preview["data"].(map[string]any)
	if _, leaked := previewData["restoration"]; leaked {
		t.Fatalf("restoration leaked: %#v", previewData)
	}
	operationID := "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
	applyStatus, applied := postInventory(t, env, map[string]any{
		"action": "apply", "itemId": plugin.ID, "change": "disable",
		"expectedRevision": previewData["revision"], "operationId": operationID,
	})
	if applyStatus != 200 || applied["ok"] != true {
		t.Fatalf("apply status=%d body=%#v", applyStatus, applied)
	}
	// idempotent retry returns the existing operation
	retryStatus, retried := postInventory(t, env, map[string]any{
		"action": "apply", "itemId": plugin.ID, "change": "disable",
		"expectedRevision": previewData["revision"], "operationId": operationID,
	})
	if retryStatus != 200 || retried["ok"] != true || retried["data"].(map[string]any)["operationId"] != operationID {
		t.Fatalf("retry: status=%d body=%#v", retryStatus, retried)
	}
	recheckStatus, rechecked := postInventory(t, env, map[string]any{"action": "recheck", "operationId": operationID})
	if recheckStatus != 200 || rechecked["ok"] != true {
		t.Fatalf("recheck: status=%d body=%#v", recheckStatus, rechecked)
	}
	view := rechecked["data"].(map[string]any)
	if view["ok"] != true || view["stage"] != "applied" {
		t.Fatalf("rechecked view: %#v", view)
	}
	opData := dataOf(t, env.do(t, "GET", "/api/tools/inventory?operation="+operationID, "", nil))
	if opData["operationId"] != operationID {
		t.Fatalf("operation view: %#v", opData)
	}

	// 400 / 404 statuses
	if status, body := postInventory(t, env, map[string]any{"action": "preview", "itemId": "bad", "change": "disable"}); status != 400 || body["error"] != "invalid payload" {
		t.Fatalf("bad item: status=%d body=%#v", status, body)
	}
	if status, body := postInventory(t, env, map[string]any{"action": "nope"}); status != 400 || body["error"] != "invalid payload" {
		t.Fatalf("bad action: status=%d body=%#v", status, body)
	}
	rec := env.do(t, "POST", "/api/tools/inventory", strings.Repeat("x", 17*1024), nil)
	if rec.Code != 400 {
		t.Fatalf("oversize status: %d", rec.Code)
	}
	rec = env.do(t, "GET", "/api/tools/inventory?operation=not-a-uuid", "", nil)
	if rec.Code != 400 {
		t.Fatalf("invalid operation status: %d", rec.Code)
	}
	rec = env.do(t, "GET", "/api/tools/inventory?operation=bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb", "", nil)
	if rec.Code != 404 {
		t.Fatalf("unknown operation status: %d", rec.Code)
	}
	if status, body := postInventory(t, env, map[string]any{"action": "recheck", "operationId": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"}); status != 404 {
		t.Fatalf("recheck unknown: status=%d body=%#v", status, body)
	}
	if status, body := postInventory(t, env, map[string]any{"action": "preview-reconcile", "operationId": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"}); status != 404 {
		t.Fatalf("preview-reconcile unknown: status=%d body=%#v", status, body)
	}
	if status, body := postInventory(t, env, map[string]any{"action": "reconcile", "operationId": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb", "expectedRevision": strings.Repeat("a", 64)}); status != 404 {
		t.Fatalf("reconcile unknown: status=%d body=%#v", status, body)
	}
}

func TestOperationIDFrom(t *testing.T) {
	first, ok := operationIDFrom(map[string]any{})
	if !ok || !agentsettings.ValidUUID(first) {
		t.Fatalf("generated id: got=%q ok=%v", first, ok)
	}
	second, ok := operationIDFrom(map[string]any{})
	if !ok || !agentsettings.ValidUUID(second) || first == second {
		t.Fatalf("second generated id: got=%q ok=%v first=%q", second, ok, first)
	}
	for _, id := range []string{first, second} {
		if id[14] != '4' {
			t.Fatalf("uuid version byte: %s", id)
		}
		if !strings.ContainsRune("89ab", rune(id[19])) {
			t.Fatalf("uuid variant byte: %s", id)
		}
	}
	supplied := "12345678-1234-4123-8123-123456789abc"
	got, ok := operationIDFrom(map[string]any{"operation_id": supplied})
	if !ok || got != supplied {
		t.Fatalf("supplied id: got=%q ok=%v", got, ok)
	}
	for _, invalid := range []any{"", "not-a-uuid", 42, nil} {
		if _, ok := operationIDFrom(map[string]any{"operation_id": invalid}); ok {
			t.Fatalf("expected refusal for %#v", invalid)
		}
	}
}

func TestInventoryCSRFBlocked(t *testing.T) {
	env := newTestEnv(t, nil)
	rec := env.do(t, "POST", "/api/tools/inventory", `{"action":"preview"}`, map[string]string{"Sec-Fetch-Site": "cross-site"})
	body := decodeBody(t, rec)
	if rec.Code != 200 || body["error"] != "cross-site request blocked" {
		t.Fatalf("csrf: status=%d body=%#v", rec.Code, body)
	}
}
