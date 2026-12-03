package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

func ruleContentOf(docs core.RuleDocs, slot string) string {
	switch slot {
	case "global":
		return docs.Global
	case "claude":
		return docs.Claude
	case "codex":
		return docs.Codex
	case "opencode":
		return docs.Opencode
	default:
		return docs.Agy
	}
}

func seedRuleDocsForHTTP(t *testing.T, env *testEnv) core.RuleDocs {
	t.Helper()
	docs := core.RuleDocs{Global: "global\n", Claude: "claude\n", Codex: "codex\n", Opencode: "opencode\n", Agy: "agy\n"}
	env.write(t, func(tx *db.Tx) error {
		for _, slot := range core.RuleSlots {
			if _, err := tx.ExecContext(context.Background(),
				"INSERT INTO rule_docs (slot, content, updated_at) VALUES (?, ?, 't')", slot, ruleContentOf(docs, slot)); err != nil {
				return err
			}
		}
		return nil
	})
	return docs
}

func revisionMap(docs core.RuleDocs) map[string]string {
	return sourceRevisions(docs)
}

func appsOf(t *testing.T, data map[string]any) map[string]any {
	t.Helper()
	apps, ok := data["apps"].(map[string]any)
	if !ok {
		t.Fatalf("apps = %v", data["apps"])
	}
	return apps
}

func TestRulesGet(t *testing.T) {
	t.Run("missing files", func(t *testing.T) {
		env := newTestEnv(t, nil)
		docs := seedRuleDocsForHTTP(t, env)
		data := dataOf(t, env.do(t, "GET", "/api/rules", "", nil))
		if data["canonical"] != docs.Global {
			t.Fatalf("canonical = %v", data["canonical"])
		}
		exceptions := data["exceptions"].(map[string]any)
		if exceptions["claude"] != docs.Claude || exceptions["agy"] != docs.Agy {
			t.Fatalf("exceptions = %v", exceptions)
		}
		revisions := data["sourceRevisions"].(map[string]any)
		if len(revisions) != 5 || revisions["global"] != core.SHA256Hex([]byte(docs.Global)) {
			t.Fatalf("sourceRevisions = %v", revisions)
		}
		apps := appsOf(t, data)
		for _, app := range core.AppKeys {
			info := apps[app].(map[string]any)
			if info["status"] != "missing" || info["diskHash"] != "absent" {
				t.Fatalf("%s = %v", app, info)
			}
			if _, present := info["disk"]; !present || info["disk"] != nil {
				t.Fatalf("%s disk must be present null: %v", app, info)
			}
			if !strings.HasPrefix(info["path"].(string), "~/") {
				t.Fatalf("%s path = %v", app, info["path"])
			}
		}
	})

	t.Run("synced and drifted", func(t *testing.T) {
		env := newTestEnv(t, nil)
		docs := seedRuleDocsForHTTP(t, env)
		composed := core.Compose(docs.Claude, docs.Global)
		if err := os.MkdirAll(env.claudeDir, 0o700); err != nil {
			t.Fatal(err)
		}
		target := filepath.Join(env.claudeDir, "CLAUDE.md")
		if err := os.WriteFile(target, []byte(composed), 0o600); err != nil {
			t.Fatal(err)
		}
		apps := appsOf(t, dataOf(t, env.do(t, "GET", "/api/rules", "", nil)))
		claude := apps["claude"].(map[string]any)
		if claude["status"] != "synced" || claude["disk"] != composed || claude["diskHash"] != core.SHA256Hex([]byte(composed)) {
			t.Fatalf("claude = %v", claude)
		}
		if err := os.WriteFile(target, []byte("other\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		apps = appsOf(t, dataOf(t, env.do(t, "GET", "/api/rules", "", nil)))
		if apps["claude"].(map[string]any)["status"] != "drifted" {
			t.Fatalf("drifted = %v", apps["claude"])
		}
	})

	t.Run("symlink is isolated", func(t *testing.T) {
		env := newTestEnv(t, nil)
		seedRuleDocsForHTTP(t, env)
		if err := os.MkdirAll(env.codexDir, 0o700); err != nil {
			t.Fatal(err)
		}
		target := filepath.Join(env.codexDir, "AGENTS.md")
		if err := os.Symlink(filepath.Join(env.userHome, "missing"), target); err != nil {
			t.Fatal(err)
		}
		apps := appsOf(t, dataOf(t, env.do(t, "GET", "/api/rules", "", nil)))
		codex := apps["codex"].(map[string]any)
		if codex["error"] != "target is a symlink" {
			t.Fatalf("codex = %v", codex)
		}
		for _, key := range []string{"status", "disk", "diskHash"} {
			if _, present := codex[key]; present {
				t.Fatalf("codex must not carry %s: %v", key, codex)
			}
		}
		if apps["claude"].(map[string]any)["status"] != "missing" {
			t.Fatalf("claude = %v", apps["claude"])
		}
	})

	t.Run("does not gate on settings", func(t *testing.T) {
		env := newTestEnv(t, nil)
		seedRuleDocsForHTTP(t, env)
		writeSettingsFile(t, env.jaxosHome, "{")
		if body := decodeBody(t, env.do(t, "GET", "/api/rules", "", nil)); body["ok"] != true {
			t.Fatalf("body = %v", body)
		}
	})

	t.Run("unseeded fails closed", func(t *testing.T) {
		env := newTestEnv(t, nil)
		body := decodeBody(t, env.do(t, "GET", "/api/rules", "", nil))
		if body["ok"] != false || body["error"] != "rule-docs-uninitialized" {
			t.Fatalf("body = %v", body)
		}
	})
}

func TestRulesCanonical(t *testing.T) {
	env := newTestEnv(t, nil)
	docs := seedRuleDocsForHTTP(t, env)
	rev := core.SHA256Hex([]byte(docs.Global))

	for _, def := range []struct{ body string }{
		{`{"content":"x","expectedRevision":"` + rev + `"}`},
	} {
		resp := decodeBody(t, env.do(t, "POST", "/api/rules/canonical", def.body, map[string]string{"Sec-Fetch-Site": "cross-site"}))
		if resp["error"] != "cross-site request blocked" {
			t.Fatalf("csrf = %v", resp)
		}
	}

	bigBody := `{"content":"x","expectedRevision":"` + rev + `","pad":"` + strings.Repeat("x", rulesBodyCap) + `"}`
	if resp := decodeBody(t, env.do(t, "POST", "/api/rules/canonical", bigBody, nil)); resp["error"] != "request too large" {
		t.Fatalf("big body = %v", resp)
	}
	if rec := env.do(t, "POST", "/api/rules/canonical", "{", nil); rec.Code != http.StatusBadRequest {
		t.Fatalf("invalid JSON status = %d", rec.Code)
	}
	invalidContent := []string{
		`{"content":123,"expectedRevision":"` + rev + `"}`,
		`{"content":"` + strings.Repeat("x", rulesContentCap+1) + `","expectedRevision":"` + rev + `"}`,
	}
	for _, body := range invalidContent {
		rec := env.do(t, "POST", "/api/rules/canonical", body, nil)
		if rec.Code != http.StatusBadRequest || decodeBody(t, rec)["error"] != "invalid content" {
			t.Fatalf("invalid content = %d %v", rec.Code, rec.Body.String())
		}
	}
	invalidRevisions := []string{
		`{"content":"x","expectedRevision":"abc"}`,
		`{"content":"x","expectedRevision":"` + strings.ToUpper(rev) + `"}`,
	}
	for _, body := range invalidRevisions {
		rec := env.do(t, "POST", "/api/rules/canonical", body, nil)
		if rec.Code != http.StatusBadRequest || decodeBody(t, rec)["error"] != "invalid expectedRevision" {
			t.Fatalf("invalid revision = %d %v", rec.Code, rec.Body.String())
		}
	}

	staleBody := `{"content":"x","expectedRevision":"` + strings.Repeat("0", 64) + `"}`
	rec := env.do(t, "POST", "/api/rules/canonical", staleBody, nil)
	if rec.Code != http.StatusConflict {
		t.Fatalf("stale status = %d", rec.Code)
	}
	stale := decodeBody(t, rec)
	if stale["ok"] != false || stale["code"] != "stale-revision" || stale["error"] != "rule source changed since it was read" {
		t.Fatalf("stale = %v", stale)
	}

	rec = env.do(t, "POST", "/api/rules/canonical", `{"content":"  hello\r\n\r\n","expectedRevision":"`+rev+`"}`, nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("edit status = %d", rec.Code)
	}
	edited := dataOf(t, rec)
	if edited["content"] != "  hello\n" || edited["revision"] != core.SHA256Hex([]byte("  hello\n")) {
		t.Fatalf("edited = %v", edited)
	}
	if got := mutationCount(t, env, "rules-edit"); got != 1 {
		t.Fatalf("rules-edit = %d", got)
	}

	current, err := db.GetRuleDocs(context.Background(), env.handle.Reader())
	if err != nil {
		t.Fatal(err)
	}
	emptyBody := `{"content":"","expectedRevision":"` + core.SHA256Hex([]byte(current.Global)) + `"}`
	empty := dataOf(t, env.do(t, "POST", "/api/rules/canonical", emptyBody, nil))
	if empty["content"] != "\n" {
		t.Fatalf("empty normalized = %q", empty["content"])
	}
}

func TestRulesException(t *testing.T) {
	env := newTestEnv(t, nil)
	docs := seedRuleDocsForHTTP(t, env)
	claudeRev := core.SHA256Hex([]byte(docs.Claude))

	resp := decodeBody(t, env.do(t, "POST", "/api/rules/exception", `{"app":"claude","content":"x","expectedRevision":"`+claudeRev+`"}`, map[string]string{"Sec-Fetch-Site": "cross-site"}))
	if resp["error"] != "cross-site request blocked" {
		t.Fatalf("csrf = %v", resp)
	}
	for _, body := range []string{
		`{"app":"bogus","content":"x","expectedRevision":"` + claudeRev + `"}`,
		`{"content":"x","expectedRevision":"` + claudeRev + `"}`,
		`{"app":"claude","content":1,"expectedRevision":"` + claudeRev + `"}`,
	} {
		rec := env.do(t, "POST", "/api/rules/exception", body, nil)
		if rec.Code != http.StatusBadRequest || decodeBody(t, rec)["error"] != "invalid payload" {
			t.Fatalf("invalid = %d %v", rec.Code, rec.Body.String())
		}
	}
	rec := env.do(t, "POST", "/api/rules/exception", `{"app":"claude","content":"x","expectedRevision":"nope"}`, nil)
	if rec.Code != http.StatusBadRequest || decodeBody(t, rec)["error"] != "invalid expectedRevision" {
		t.Fatalf("revision = %d %v", rec.Code, rec.Body.String())
	}

	rec = env.do(t, "POST", "/api/rules/exception", `{"app":"claude","content":"x","expectedRevision":"`+strings.Repeat("0", 64)+`"}`, nil)
	if rec.Code != http.StatusConflict || decodeBody(t, rec)["code"] != "stale-revision" {
		t.Fatalf("stale = %d %v", rec.Code, rec.Body.String())
	}

	rec = env.do(t, "POST", "/api/rules/exception", `{"app":"claude","content":"","expectedRevision":"`+claudeRev+`"}`, nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("empty status = %d", rec.Code)
	}
	empty := dataOf(t, rec)
	if empty["content"] != "" {
		t.Fatalf("empty sentinel = %v", empty)
	}
	if got := mutationCount(t, env, "rules-exception-edit"); got != 1 {
		t.Fatalf("rules-exception-edit = %d", got)
	}

	current, err := db.GetRuleDocs(context.Background(), env.handle.Reader())
	if err != nil {
		t.Fatal(err)
	}
	rec = env.do(t, "POST", "/api/rules/exception", `{"app":"claude","content":"line","expectedRevision":"`+core.SHA256Hex([]byte(current.Claude))+`"}`, nil)
	edited := dataOf(t, rec)
	if edited["content"] != "line\n" || edited["revision"] != core.SHA256Hex([]byte("line\n")) {
		t.Fatalf("edited = %v", edited)
	}
}

type applySetup struct {
	env    *testEnv
	docs   core.RuleDocs
	target string
}

func newApplySetup(t *testing.T) *applySetup {
	t.Helper()
	env := newTestEnv(t, nil)
	docs := seedRuleDocsForHTTP(t, env)
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"agents":{"claude":true,"codex":true,"opencode":true,"agy":true}}}`)
	return &applySetup{env: env, docs: docs, target: filepath.Join(env.claudeDir, "CLAUDE.md")}
}

func (a *applySetup) body(app, diskHash string) string {
	revisions := revisionMap(a.docs)
	return fmt.Sprintf(`{"app":%q,"diskHash":%q,"applySourceRevisions":{"global":%q,"exception":%q}}`,
		app, diskHash, revisions["global"], revisions[app])
}

func (a *applySetup) composed() string {
	return core.Compose(a.docs.Claude, a.docs.Global)
}

func TestRulesApplyValidation(t *testing.T) {
	setup := newApplySetup(t)
	env := setup.env
	body := setup.body("claude", core.AbsentHash)

	resp := decodeBody(t, env.do(t, "POST", "/api/rules/apply", body, map[string]string{"Sec-Fetch-Site": "cross-site"}))
	if resp["error"] != "cross-site request blocked" {
		t.Fatalf("csrf = %v", resp)
	}
	for _, bad := range []string{"{", strings.Repeat("x", 4097), `{"app":"bogus","diskHash":"absent","applySourceRevisions":{}}`,
		`{"app":"claude","applySourceRevisions":{}}`} {
		rec := env.do(t, "POST", "/api/rules/apply", bad, nil)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("%q status = %d", bad, rec.Code)
		}
	}

	revisions := revisionMap(setup.docs)
	fiveKeys := fmt.Sprintf(`{"app":"claude","diskHash":"absent","applySourceRevisions":{"global":%q,"exception":%q,"claude":%q,"codex":%q,"opencode":%q}}`,
		revisions["global"], revisions["claude"], revisions["claude"], revisions["codex"], revisions["opencode"])
	rec := env.do(t, "POST", "/api/rules/apply", fiveKeys, nil)
	if rec.Code != http.StatusBadRequest || decodeBody(t, rec)["error"] != "invalid applySourceRevisions" {
		t.Fatalf("five keys = %d %v", rec.Code, rec.Body.String())
	}

	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"agents":{"claude":false}}}`)
	mutationsBefore := mutationCount(t, env, "rules-apply")
	rec = env.do(t, "POST", "/api/rules/apply", body, nil)
	if rec.Code != http.StatusConflict || decodeBody(t, rec)["error"] != "agent-disabled" {
		t.Fatalf("disabled = %d %v", rec.Code, rec.Body.String())
	}
	if got := mutationCount(t, env, "rules-apply"); got != mutationsBefore {
		t.Fatalf("disabled wrote mutations: %d", got)
	}

	if err := os.Remove(filepath.Join(env.jaxosHome, "settings.json")); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(env.jaxosHome, "settings.json"), 0o700); err != nil {
		t.Fatal(err)
	}
	rec = env.do(t, "POST", "/api/rules/apply", body, nil)
	if rec.Code != http.StatusConflict || decodeBody(t, rec)["error"] != "settings-unreadable" {
		t.Fatalf("unreadable = %d %v", rec.Code, rec.Body.String())
	}

	if err := os.RemoveAll(filepath.Join(env.jaxosHome, "settings.json")); err != nil {
		t.Fatal(err)
	}
	writeSettingsFile(t, env.jaxosHome, "{")
	rec = env.do(t, "POST", "/api/rules/apply", body, nil)
	if rec.Code != http.StatusConflict || decodeBody(t, rec)["error"] != "settings-malformed" {
		t.Fatalf("malformed = %d %v", rec.Code, rec.Body.String())
	}
}

func TestRulesApplyStaleness(t *testing.T) {
	setup := newApplySetup(t)
	env := setup.env
	revisions := revisionMap(setup.docs)

	staleCanonical := fmt.Sprintf(`{"app":"claude","diskHash":"absent","applySourceRevisions":{"global":%q,"exception":%q}}`,
		strings.Repeat("0", 64), revisions["claude"])
	rec := env.do(t, "POST", "/api/rules/apply", staleCanonical, nil)
	if rec.Code != http.StatusConflict || decodeBody(t, rec)["error"] != "canonical source changed since preview" {
		t.Fatalf("stale canonical = %d %v", rec.Code, rec.Body.String())
	}

	staleException := fmt.Sprintf(`{"app":"claude","diskHash":"absent","applySourceRevisions":{"global":%q,"exception":%q}}`,
		revisions["global"], strings.Repeat("0", 64))
	rec = env.do(t, "POST", "/api/rules/apply", staleException, nil)
	if rec.Code != http.StatusConflict || decodeBody(t, rec)["error"] != "exception source changed since preview" {
		t.Fatalf("stale exception = %d %v", rec.Code, rec.Body.String())
	}

	rec = env.do(t, "POST", "/api/rules/apply", setup.body("claude", core.SHA256Hex([]byte("old\n"))), nil)
	if rec.Code != http.StatusConflict || decodeBody(t, rec)["error"] != "file changed on disk since diskHash was read" {
		t.Fatalf("stale disk = %d %v", rec.Code, rec.Body.String())
	}

	if err := os.MkdirAll(env.claudeDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(env.userHome, "elsewhere"), setup.target); err != nil {
		t.Fatal(err)
	}
	rec = env.do(t, "POST", "/api/rules/apply", setup.body("claude", core.AbsentHash), nil)
	if rec.Code != http.StatusBadRequest || decodeBody(t, rec)["error"] != "refused: symlink in target path" {
		t.Fatalf("symlink = %d %v", rec.Code, rec.Body.String())
	}
	if info, err := os.Lstat(setup.target); err != nil || info.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("target changed: %v %v", info, err)
	}
}

func TestRulesApplySymlinkParent(t *testing.T) {
	root := t.TempDir()
	realDir := filepath.Join(root, "real")
	linkDir := filepath.Join(root, "link")
	if err := os.MkdirAll(realDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(realDir, linkDir); err != nil {
		t.Fatal(err)
	}
	env := newTestEnv(t, func(opts *Options) { opts.ClaudeConfigDir = linkDir })
	docs := seedRuleDocsForHTTP(t, env)
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"agents":{"claude":true}}}`)
	revisions := revisionMap(docs)
	body := fmt.Sprintf(`{"app":"claude","diskHash":"absent","applySourceRevisions":{"global":%q,"exception":%q}}`,
		revisions["global"], revisions["claude"])
	rec := env.do(t, "POST", "/api/rules/apply", body, nil)
	if rec.Code != http.StatusBadRequest || decodeBody(t, rec)["error"] != "refused: symlink in target path" {
		t.Fatalf("parent symlink = %d %v", rec.Code, rec.Body.String())
	}
	if _, err := os.Stat(filepath.Join(realDir, "CLAUDE.md")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("target must stay untouched: %v", err)
	}
}

func TestRulesApplyHappyPaths(t *testing.T) {
	t.Run("fresh file", func(t *testing.T) {
		setup := newApplySetup(t)
		env := setup.env
		rec := env.do(t, "POST", "/api/rules/apply", setup.body("claude", core.AbsentHash), nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d %v", rec.Code, rec.Body.String())
		}
		data := dataOf(t, rec)
		if data["bytes"] != float64(len(setup.composed())) {
			t.Fatalf("bytes = %v", data["bytes"])
		}
		if _, present := data["backup"]; !present || data["backup"] != nil {
			t.Fatalf("backup = %v", data["backup"])
		}
		raw, err := os.ReadFile(setup.target)
		if err != nil || string(raw) != setup.composed() {
			t.Fatalf("target = %q,%v", raw, err)
		}
		info, err := os.Stat(setup.target)
		if err != nil || info.Mode().Perm() != 0o600 {
			t.Fatalf("mode = %v,%v", info.Mode(), err)
		}
		page, err := db.QueryMutations(context.Background(), env.handle.Reader(), db.MutationQuery{Kind: "rules-apply", Limit: 10})
		if err != nil || len(page.Rows) != 1 {
			t.Fatalf("mutations = %v,%v", page, err)
		}
		payload := page.Rows[0].Payload.(map[string]any)
		if payload["outcome"] != "done" || payload["bytes"] != float64(len(setup.composed())) {
			t.Fatalf("payload = %v", payload)
		}
	})

	t.Run("existing file preserves mode and backs up", func(t *testing.T) {
		setup := newApplySetup(t)
		env := setup.env
		if err := os.MkdirAll(env.claudeDir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(setup.target, []byte("old\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(setup.target, 0o644); err != nil {
			t.Fatal(err)
		}
		rec := env.do(t, "POST", "/api/rules/apply", setup.body("claude", core.SHA256Hex([]byte("old\n"))), nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d %v", rec.Code, rec.Body.String())
		}
		data := dataOf(t, rec)
		backup, ok := data["backup"].(string)
		if !ok || !strings.HasPrefix(backup, ".bak-jaxrules-") || strings.Contains(backup, "/") {
			t.Fatalf("backup = %v", data["backup"])
		}
		raw, err := os.ReadFile(filepath.Join(env.claudeDir, backup))
		if err != nil || string(raw) != "old\n" {
			t.Fatalf("backup content = %q,%v", raw, err)
		}
		info, err := os.Stat(filepath.Join(env.claudeDir, backup))
		if err != nil || info.Mode().Perm() != 0o600 {
			t.Fatalf("backup mode = %v,%v", info.Mode(), err)
		}
		targetInfo, err := os.Stat(setup.target)
		if err != nil || targetInfo.Mode().Perm() != 0o644 {
			t.Fatalf("target mode = %v,%v", targetInfo.Mode(), err)
		}
		raw, err = os.ReadFile(setup.target)
		if err != nil || string(raw) != setup.composed() {
			t.Fatalf("target = %q,%v", raw, err)
		}
	})

	t.Run("busy lock refuses", func(t *testing.T) {
		setup := newApplySetup(t)
		env := setup.env
		env.srv.ruleApplier.mu.Lock()
		env.srv.ruleApplier.busy[setup.target] = struct{}{}
		env.srv.ruleApplier.mu.Unlock()
		defer func() {
			env.srv.ruleApplier.mu.Lock()
			delete(env.srv.ruleApplier.busy, setup.target)
			env.srv.ruleApplier.mu.Unlock()
		}()
		rec := env.do(t, "POST", "/api/rules/apply", setup.body("claude", core.AbsentHash), nil)
		if rec.Code != http.StatusConflict || decodeBody(t, rec)["error"] != "file changed on disk since diskHash was read" {
			t.Fatalf("busy = %d %v", rec.Code, rec.Body.String())
		}
		if _, err := os.Stat(setup.target); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("target must stay untouched: %v", err)
		}
	})
}

func TestRulesApplyAuditFinalizationFailure(t *testing.T) {
	setup := newApplySetup(t)
	env := setup.env
	env.write(t, func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			"CREATE TRIGGER fail_mutation_update BEFORE UPDATE ON mutations BEGIN SELECT RAISE(ABORT, 'injected finalization fail'); END")
		return err
	})
	rec := env.do(t, "POST", "/api/rules/apply", setup.body("claude", core.AbsentHash), nil)
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d %v", rec.Code, rec.Body.String())
	}
	body := decodeBody(t, rec)
	if body["ok"] != false || body["code"] != "audit-finalization-failed" ||
		body["effect"] != "applied" || body["audit"] != "pending" {
		t.Fatalf("body = %v", body)
	}
	for _, key := range []string{"status", "value"} {
		if _, present := body[key]; present {
			t.Fatalf("body must not carry %s: %v", key, body)
		}
	}
	data, ok := body["data"].(map[string]any)
	if !ok || data["bytes"] != float64(len(setup.composed())) {
		t.Fatalf("data = %v", body["data"])
	}
	if _, present := data["backup"]; !present || data["backup"] != nil {
		t.Fatalf("backup = %v", data["backup"])
	}
	raw, err := os.ReadFile(setup.target)
	if err != nil || string(raw) != setup.composed() {
		t.Fatalf("target = %q,%v", raw, err)
	}
}

func TestRuleFileApplierFailurePaths(t *testing.T) {
	now := newTestEnv(t, nil).now

	t.Run("temp collision leaves peer file intact", func(t *testing.T) {
		dir := t.TempDir()
		target := filepath.Join(dir, "AGENTS.md")
		if err := os.WriteFile(target, []byte("orig"), 0o600); err != nil {
			t.Fatal(err)
		}
		peer := filepath.Join(dir, ".tmp-jaxrules-deadbe")
		if err := os.WriteFile(peer, []byte("peer-owned"), 0o600); err != nil {
			t.Fatal(err)
		}
		applier := newRuleFileApplier()
		applier.randHex = func() (string, error) { return "deadbe", nil }
		result := applier.Apply(target, "new\n", hashOrAbsent([]byte("orig")), now)
		if result.OK || result.Reason != "fs-error" {
			t.Fatalf("result = %+v", result)
		}
		raw, err := os.ReadFile(target)
		if err != nil || string(raw) != "orig" {
			t.Fatalf("target = %q,%v", raw, err)
		}
		peerRaw, err := os.ReadFile(peer)
		if err != nil || string(peerRaw) != "peer-owned" {
			t.Fatalf("peer = %q,%v", peerRaw, err)
		}
	})

	t.Run("rename failure cleans its temp", func(t *testing.T) {
		dir := t.TempDir()
		target := filepath.Join(dir, "AGENTS.md")
		if err := os.WriteFile(target, []byte("orig"), 0o600); err != nil {
			t.Fatal(err)
		}
		applier := newRuleFileApplier()
		applier.rename = func(string, string) error { return errors.New("boom") }
		result := applier.Apply(target, "new\n", hashOrAbsent([]byte("orig")), now)
		if result.OK || result.Reason != "fs-error" {
			t.Fatalf("result = %+v", result)
		}
		raw, err := os.ReadFile(target)
		if err != nil || string(raw) != "orig" {
			t.Fatalf("target = %q,%v", raw, err)
		}
		leftovers, err := filepath.Glob(filepath.Join(dir, ".tmp-jaxrules-*"))
		if err != nil {
			t.Fatal(err)
		}
		if len(leftovers) != 0 {
			t.Fatalf("leftover temps = %v", leftovers)
		}
	})
}

func TestRulesApplyRefusesRelativeParentSymlink(t *testing.T) {
	workDir := t.TempDir()
	outsideDir := t.TempDir()
	if err := os.Symlink(outsideDir, filepath.Join(workDir, "relcfg")); err != nil {
		t.Fatal(err)
	}
	t.Chdir(workDir)

	env := newTestEnv(t, func(o *Options) {
		o.ClaudeConfigDir = "relcfg"
	})
	docs := seedRuleDocsForHTTP(t, env)
	revs := revisionMap(docs)
	cfg := core.DefaultSettings(env.userHome)
	cfg.Integrations.Agents.Claude = true
	if err := core.WriteSettingsFileAtomic(env.jaxosHome, cfg); err != nil {
		t.Fatal(err)
	}

	body := fmt.Sprintf(`{"app":"claude","diskHash":"absent","applySourceRevisions":{"global":%q,"exception":%q}}`, revs["global"], revs["claude"])
	rec := env.do(t, "POST", "/api/rules/apply", body, nil)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d body=%s", rec.Code, rec.Body.String())
	}
	got := decodeBody(t, rec)
	if got["error"] != "refused: symlink in target path" {
		t.Fatalf("error = %v", got["error"])
	}
	if _, err := os.Lstat(filepath.Join(outsideDir, "CLAUDE.md")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("outside destination should be untouched, lstat err = %v", err)
	}
}
