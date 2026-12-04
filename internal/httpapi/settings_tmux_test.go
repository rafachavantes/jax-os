package httpapi

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

func writeSettingsFile(t *testing.T, jaxosHome, raw string) {
	t.Helper()
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(jaxosHome, "settings.json"), []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestSettingsGetFresh(t *testing.T) {
	env := newTestEnv(t, nil)
	rec := env.do(t, "GET", "/api/settings", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	body := decodeBody(t, rec)
	if body["ok"] != true {
		t.Fatalf("body = %v", body)
	}
	data := body["data"].(map[string]any)
	if data["locale"] != "en-US" || data["ownerName"] != "" {
		t.Fatalf("data = %v", data)
	}
	if body["webhookConfigured"] != false {
		t.Fatalf("webhookConfigured = %v", body["webhookConfigured"])
	}
	creds := body["credentialsConfigured"].(map[string]any)
	for _, key := range []string{"claude", "codex", "opencodeGo", "agy"} {
		if creds[key] != false {
			t.Fatalf("credentials %s = %v", key, creds[key])
		}
	}
	if body["envFileState"] != "missing" {
		t.Fatalf("envFileState = %v", body["envFileState"])
	}
}

func writeEnvFile(t *testing.T, jaxosHome string, lines ...string) {
	t.Helper()
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(jaxosHome, ".env"), []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestSettingsGetWebhookFromEnvFile(t *testing.T) {
	env := newTestEnv(t, nil)
	writeEnvFile(t, env.jaxosHome, "NOTIFICATION_WEBHOOK_URL=https://example.test/hook", "NOTIFICATION_WEBHOOK_SECRET=s3cret")
	body := decodeBody(t, env.do(t, "GET", "/api/settings", "", nil))
	if body["webhookConfigured"] != true || body["envFileState"] != "ok" {
		t.Fatalf("body = %v", body)
	}
}

func TestSettingsGetExplicitEmptySecretWins(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.LookupEnv = func(key string) (string, bool) {
			if key == "NOTIFICATION_WEBHOOK_SECRET" {
				return "", true
			}
			return "", false
		}
	})
	writeEnvFile(t, env.jaxosHome, "NOTIFICATION_WEBHOOK_URL=https://example.test/hook", "NOTIFICATION_WEBHOOK_SECRET=s3cret")
	body := decodeBody(t, env.do(t, "GET", "/api/settings", "", nil))
	if body["webhookConfigured"] != false {
		t.Fatalf("webhookConfigured = %v", body["webhookConfigured"])
	}
}

func TestSettingsGetMalformedHasNoSiblings(t *testing.T) {
	env := newTestEnv(t, nil)
	writeSettingsFile(t, env.jaxosHome, "{")
	body := decodeBody(t, env.do(t, "GET", "/api/settings", "", nil))
	if body["ok"] != false || body["error"] != "settings-malformed" || len(body) != 2 {
		t.Fatalf("body = %v", body)
	}
}

func mutationCount(t *testing.T, env *testEnv, kind string) int {
	t.Helper()
	var count int
	env.write(t, func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), "SELECT COUNT(*) FROM mutations WHERE kind = ?", kind).Scan(&count)
	})
	return count
}

func TestSettingsPut(t *testing.T) {
	t.Run("csrf", func(t *testing.T) {
		env := newTestEnv(t, nil)
		rec := env.do(t, "PUT", "/api/settings", `{"ownerName":"Ada"}`, map[string]string{"Sec-Fetch-Site": "cross-site"})
		body := decodeBody(t, rec)
		if body["ok"] != false || body["error"] != "cross-site request blocked" {
			t.Fatalf("body = %v", body)
		}
	})

	t.Run("too large", func(t *testing.T) {
		env := newTestEnv(t, nil)
		body := decodeBody(t, env.do(t, "PUT", "/api/settings", strings.Repeat("x", smallJSONCap+1), nil))
		if body["ok"] != false || body["error"] != "request too large" {
			t.Fatalf("body = %v", body)
		}
	})

	t.Run("partial merge ignores unknown top-level key", func(t *testing.T) {
		env := newTestEnv(t, nil)
		rec := env.do(t, "PUT", "/api/settings", `{"ownerName":"Ada","extraIgnoredKey":123}`, nil)
		body := decodeBody(t, rec)
		if body["ok"] != true {
			t.Fatalf("body = %v", body)
		}
		if body["data"].(map[string]any)["ownerName"] != "Ada" {
			t.Fatalf("data = %v", body["data"])
		}
		stored, err := core.ReadGeneralSettings(env.jaxosHome, env.userHome)
		if err != nil || stored.OwnerName != "Ada" {
			t.Fatalf("stored = %+v,%v", stored, err)
		}
		if got := mutationCount(t, env, "general-settings-write"); got != 1 {
			t.Fatalf("audit rows = %d", got)
		}
	})

	t.Run("malformed current file refuses a partial PUT and repairs only from a full 6-key payload", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeSettingsFile(t, env.jaxosHome, "{")
		body := decodeBody(t, env.do(t, "PUT", "/api/settings", `{"ownerName":"Ada"}`, nil))
		if body["ok"] != false || body["error"] != "settings-malformed" {
			t.Fatalf("body = %v", body)
		}
		if raw, _ := os.ReadFile(filepath.Join(env.jaxosHome, "settings.json")); string(raw) != "{" {
			t.Fatalf("file must stay byte-identical: %q", raw)
		}
		if got := mutationCount(t, env, "general-settings-write"); got != 0 {
			t.Fatalf("audit rows = %d", got)
		}
		full := `{"ownerName":"Ada","locale":"en-US","reposRoot":"/tmp/repos","vaultPath":null,"monitoredUnits":{"user":[],"system":[]},"integrations":{"linear":false,"ttyd":false,"webhook":false,"classifier":false,"github":false,"vault":false,"agents":{"claude":false,"codex":false,"opencode":false,"agy":false}}}`
		body = decodeBody(t, env.do(t, "PUT", "/api/settings", full, nil))
		if body["ok"] != true {
			t.Fatalf("repair body = %v", body)
		}
		stored, err := core.ReadGeneralSettings(env.jaxosHome, env.userHome)
		if err != nil || stored.OwnerName != "Ada" || stored.ReposRoot != "/tmp/repos" {
			t.Fatalf("stored = %+v,%v", stored, err)
		}
	})

	t.Run("unreadable refuses", func(t *testing.T) {
		env := newTestEnv(t, nil)
		if err := os.MkdirAll(filepath.Join(env.jaxosHome, "settings.json"), 0o700); err != nil {
			t.Fatal(err)
		}
		body := decodeBody(t, env.do(t, "PUT", "/api/settings", `{"ownerName":"Ada"}`, nil))
		if body["ok"] != false || body["error"] != "settings-unreadable" {
			t.Fatalf("body = %v", body)
		}
	})

	t.Run("unknown nested key is malformed", func(t *testing.T) {
		env := newTestEnv(t, nil)
		body := decodeBody(t, env.do(t, "PUT", "/api/settings", `{"integrations":{"bogus":true}}`, nil))
		if body["ok"] != false || body["error"] != "settings-malformed" {
			t.Fatalf("body = %v", body)
		}
	})
}

func TestTmuxConfig(t *testing.T) {
	var hits atomic.Int64
	var handler http.HandlerFunc
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		handler(w, r)
	}))
	defer server.Close()

	t.Run("disabled makes zero calls", func(t *testing.T) {
		hits.Store(0)
		env := newTestEnv(t, func(opts *Options) {
			opts.LookupEnv = func(key string) (string, bool) {
				if key == "TTYD_RO_URL" {
					return server.URL, true
				}
				if key == "TTYD_RW_URL" {
					return server.URL, true
				}
				return "", false
			}
		})
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != false || data["reachable"] != false {
			t.Fatalf("data = %v", data)
		}
		if hits.Load() != 0 {
			t.Fatalf("outbound calls = %d", hits.Load())
		}
	})

	t.Run("missing urls", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true}}`)
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != false || data["reachable"] != false {
			t.Fatalf("data = %v", data)
		}
	})

	t.Run("reachable", func(t *testing.T) {
		hits.Store(0)
		handler = func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) }
		env := newTestEnv(t, func(opts *Options) {
			opts.LookupEnv = func(key string) (string, bool) {
				if key == "TTYD_RO_URL" {
					return server.URL, true
				}
				if key == "TTYD_RW_URL" {
					return server.URL + "/rw", true
				}
				return "", false
			}
		})
		writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true}}`)
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != true || data["reachable"] != true || data["roUrl"] != server.URL || data["rwUrl"] != server.URL+"/rw" {
			t.Fatalf("data = %v", data)
		}
		if hits.Load() != 1 {
			t.Fatalf("hits = %d", hits.Load())
		}
	})

	t.Run("503 is unreachable", func(t *testing.T) {
		handler = func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusServiceUnavailable) }
		env := newTestEnv(t, func(opts *Options) {
			opts.LookupEnv = func(key string) (string, bool) {
				if key == "TTYD_RO_URL" {
					return server.URL, true
				}
				if key == "TTYD_RW_URL" {
					return server.URL, true
				}
				return "", false
			}
		})
		writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true}}`)
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != true || data["reachable"] != false {
			t.Fatalf("data = %v", data)
		}
	})

	t.Run("hang is unreachable", func(t *testing.T) {
		block := make(chan struct{})
		defer close(block)
		handler = func(w http.ResponseWriter, r *http.Request) { <-block }
		env := newTestEnv(t, func(opts *Options) {
			opts.HTTPClient = &http.Client{Timeout: 50 * time.Millisecond}
			opts.LookupEnv = func(key string) (string, bool) {
				if key == "TTYD_RO_URL" {
					return server.URL, true
				}
				if key == "TTYD_RW_URL" {
					return server.URL, true
				}
				return "", false
			}
		})
		writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true}}`)
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != true || data["reachable"] != false {
			t.Fatalf("data = %v", data)
		}
	})
}

func putRaw(env *testEnv, raw []byte) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPut, "/api/settings", bytes.NewReader(raw))
	rec := httptest.NewRecorder()
	env.srv.Handler().ServeHTTP(rec, req)
	return rec
}

func TestSettingsPutValidationTable(t *testing.T) {
	invalidJSON := [][]byte{
		{0x7b, 0x22, 0x61, 0x22, 0x3a, 0x22, 0xff, 0x22, 0x7d},
		append([]byte{0xEF, 0xBB, 0xBF}, []byte(`{"ownerName":"x"}`)...),
		[]byte(""),
		[]byte("   "),
		[]byte("nope"),
		[]byte("{"),
		[]byte("{}{}"),
		[]byte(strings.Repeat("[", 65) + strings.Repeat("]", 65)),
		[]byte(`{"a":1,"a":2,"b":` + strings.Repeat("[", 64) + strings.Repeat("]", 64) + `}`),
	}
	for _, raw := range invalidJSON {
		env := newTestEnv(t, nil)
		rec := putRaw(env, raw)
		body := decodeBody(t, rec)
		if rec.Code != http.StatusOK || body["ok"] != false || body["error"] != "invalid JSON" {
			t.Fatalf("raw %q -> %d %v", raw, rec.Code, body)
		}
		if _, err := os.Stat(filepath.Join(env.jaxosHome, "settings.json")); !os.IsNotExist(err) {
			t.Fatalf("invalid PUT must not create settings.json")
		}
	}

	for _, raw := range []string{"[]", "null", "42", `"str"`} {
		env := newTestEnv(t, nil)
		body := decodeBody(t, putRaw(env, []byte(raw)))
		if body["ok"] != false || body["error"] != "invalid payload" {
			t.Fatalf("raw %q -> %v", raw, body)
		}
	}

	duplicates := []string{
		`{"ownerName":"a","ownerName":"b"}`,
		`{"integrations":{"ttyd":true,"ttyd":false}}`,
		`{"integrations":{"agents":{"claude":true},"subscriptions":{"claude":true,"claude":false}}}`,
		`{"integrations":{"agents":{"\u0063laude":true,"claude":false}}}`,
		`{"integrations":{"agents":{"claude":true},"subscriptions":[{"a":1,"a":2}]}}`,
		`{"integrations":{"agents":{"claude":true},"subscriptions":[{"\ud800":1,"\ud801":2}]}}`,
	}
	for _, raw := range duplicates {
		env := newTestEnv(t, nil)
		body := decodeBody(t, putRaw(env, []byte(raw)))
		if body["ok"] != false || body["error"] != "settings-malformed" {
			t.Fatalf("raw %q -> %v", raw, body)
		}
	}

	// Depth <= 64 passes syntax/depth and fails only the schema.
	env := newTestEnv(t, nil)
	body := decodeBody(t, putRaw(env, []byte(`{"ownerName":`+strings.Repeat("[", 63)+strings.Repeat("]", 63)+`}`)))
	if body["ok"] != false || body["error"] != "settings-malformed" {
		t.Fatalf("depth 64 -> %v", body)
	}

	// Escaped lone surrogate in a value is normalized to U+FFFD on write and read.
	env = newTestEnv(t, nil)
	body = decodeBody(t, putRaw(env, []byte(`{"ownerName":"\ud800"}`)))
	if body["ok"] != true || body["data"].(map[string]any)["ownerName"] != "\uFFFD" {
		t.Fatalf("surrogate body = %v", body)
	}
	stored, err := core.ReadGeneralSettings(env.jaxosHome, env.userHome)
	if err != nil || stored.OwnerName != "\uFFFD" {
		t.Fatalf("stored = %q,%v", stored.OwnerName, err)
	}
}

func TestSettingsPutPartialSubscriptionsAndMonitoredUnits(t *testing.T) {
	env := newTestEnv(t, nil)
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"linear":true,"ttyd":true,"webhook":false,"classifier":true,"github":false,"vault":false,"agents":{"claude":true,"codex":false,"opencode":true,"agy":false}},"monitoredUnits":{"user":["a.service"],"system":["b.service"]}}`)
	body := decodeBody(t, env.do(t, "PUT", "/api/settings", `{"integrations":{"subscriptions":{"claude":false}}}`, nil))
	if body["ok"] != true {
		t.Fatalf("body = %v", body)
	}
	stored, err := core.ReadGeneralSettings(env.jaxosHome, env.userHome)
	if err != nil {
		t.Fatal(err)
	}
	if !stored.Integrations.Linear || !stored.Integrations.Ttyd || !stored.Integrations.Classifier {
		t.Fatalf("unrelated flags lost: %+v", stored.Integrations)
	}
	if stored.Integrations.Agents != (core.AgentIntegrations{Claude: true, Opencode: true}) {
		t.Fatalf("agents lost: %+v", stored.Integrations.Agents)
	}
	want := core.SubscriptionIntegrations{Claude: false, Codex: false, OpencodeGo: true, Agy: false}
	if stored.Integrations.Subscriptions == nil || *stored.Integrations.Subscriptions != want {
		t.Fatalf("subscriptions = %+v", stored.Integrations.Subscriptions)
	}

	body = decodeBody(t, env.do(t, "PUT", "/api/settings", `{"monitoredUnits":{"system":["c.service"]}}`, nil))
	if body["ok"] != true {
		t.Fatalf("units body = %v", body)
	}
	stored, err = core.ReadGeneralSettings(env.jaxosHome, env.userHome)
	if err != nil {
		t.Fatal(err)
	}
	if len(stored.MonitoredUnits.User) != 1 || stored.MonitoredUnits.User[0] != "a.service" {
		t.Fatalf("user list lost: %v", stored.MonitoredUnits.User)
	}
	if len(stored.MonitoredUnits.System) != 1 || stored.MonitoredUnits.System[0] != "c.service" {
		t.Fatalf("system list = %v", stored.MonitoredUnits.System)
	}
}

func TestSettingsPutSerializesIntraProcess(t *testing.T) {
	env := newTestEnv(t, nil)
	readStarted := make(chan struct{})
	releaseFirst := make(chan struct{})
	var calls atomic.Int32
	var secondOnce sync.Once
	secondEntered := make(chan struct{})
	env.srv.settingsAfterReadHook = func() {
		if calls.Add(1) == 1 {
			close(readStarted)
			<-releaseFirst
			return
		}
		secondOnce.Do(func() { close(secondEntered) })
	}

	firstDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		firstDone <- env.do(t, "PUT", "/api/settings", `{"integrations":{"ttyd":true}}`, nil)
	}()
	select {
	case <-readStarted:
	case <-time.After(10 * time.Second):
		t.Fatal("first request never reached the transaction")
	}

	secondDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		secondDone <- env.do(t, "PUT", "/api/settings", `{"integrations":{"subscriptions":{"claude":true}}}`, nil)
	}()
	select {
	case <-secondEntered:
		t.Fatal("second request entered the transaction while the first held it")
	case <-time.After(150 * time.Millisecond):
	}
	close(releaseFirst)

	select {
	case <-secondEntered:
	case <-time.After(10 * time.Second):
		t.Fatal("second request never entered after the first committed")
	}
	for _, done := range []<-chan *httptest.ResponseRecorder{firstDone, secondDone} {
		select {
		case rec := <-done:
			body := decodeBody(t, rec)
			if body["ok"] != true {
				t.Fatalf("body = %v", body)
			}
		case <-time.After(10 * time.Second):
			t.Fatal("request timed out")
		}
	}
	stored, err := core.ReadGeneralSettings(env.jaxosHome, env.userHome)
	if err != nil {
		t.Fatal(err)
	}
	if !stored.Integrations.Ttyd {
		t.Fatalf("ttyd lost: %+v", stored.Integrations)
	}
	if stored.Integrations.Subscriptions == nil || !stored.Integrations.Subscriptions.Claude {
		t.Fatalf("subscriptions lost: %+v", stored.Integrations.Subscriptions)
	}
}

func TestSettingsPutSerializesCrossProcessWithNodeTS(t *testing.T) {
	env := newTestEnv(t, nil)
	if err := os.MkdirAll(env.jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	fileHandle, err := db.OpenFile(context.Background(), filepath.Join(env.jaxosHome, "jaxos.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = fileHandle.Close() }()
	env.srv.opts.DB = fileHandle
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"agents":{"claude":false,"codex":false,"opencode":false,"agy":false}}}`)

	readStarted := make(chan struct{})
	releaseFirst := make(chan struct{})
	env.srv.settingsAfterReadHook = func() {
		select {
		case <-readStarted:
		default:
			close(readStarted)
		}
		<-releaseFirst
	}

	firstDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		firstDone <- env.do(t, "PUT", "/api/settings", `{"integrations":{"ttyd":true}}`, nil)
	}()
	select {
	case <-readStarted:
	case <-time.After(10 * time.Second):
		t.Fatal("go request never held the lock")
	}

	_, file, _, _ := runtime.Caller(0)
	repoRoot := filepath.Dir(filepath.Dir(filepath.Dir(file)))
	scratchRoot := filepath.Join(repoRoot, ".local", "scratch")
	if err := os.MkdirAll(scratchRoot, 0o755); err != nil {
		t.Fatal(err)
	}
	scratch, err := os.MkdirTemp(scratchRoot, "settings-crossproc-")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.RemoveAll(scratch) }()
	child := `import { writeFileSync } from "node:fs";
import Database from "better-sqlite3";
import { it } from "vitest";
import { PUT } from "@/app/api/settings/route";
import { getDb } from "@/server/db";

it("races the Go settings writer across processes via real Next.js PUT handler", async () => {
  const home = process.env.JAXOS_HOME!;
  const signal = process.env.CHILD_SIGNAL_DIR!;
  const probe = new Database(home + "/jaxos.db");
  probe.pragma("busy_timeout = 50");
  let busy = false;
  try {
    probe.exec("BEGIN IMMEDIATE");
    probe.exec("ROLLBACK");
  } catch (error) {
    busy = (error as { code?: string }).code === "SQLITE_BUSY";
  }
  probe.close();
  if (!busy) throw new Error("expected SQLITE_BUSY while Go holds the lock");
  writeFileSync(signal + "/contended", "1");
  try {
    const req = new Request("http://127.0.0.1:3100/api/settings", {
      method: "PUT",
      headers: { "content-type": "application/json", origin: "http://127.0.0.1:3100" },
      body: JSON.stringify({ integrations: { subscriptions: { claude: true } } }),
    });
    const res = await PUT(req);
    const body = await res.json() as { ok?: boolean; data?: { integrations?: { ttyd?: boolean; subscriptions?: { claude?: boolean } } }; error?: string };
    if (body.ok !== true || body.data?.integrations?.ttyd !== true || body.data?.integrations?.subscriptions?.claude !== true) {
      throw new Error("unexpected PUT response: " + JSON.stringify(body));
    }
    writeFileSync(signal + "/done", "1");
  } finally {
    try { getDb().close(); } catch { /* ignore */ }
  }
});
`
	if err := os.WriteFile(filepath.Join(scratch, "child.test.ts"), []byte(child), 0o600); err != nil {
		t.Fatal(err)
	}
	rel, err := filepath.Rel(repoRoot, scratch)
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("pnpm", "exec", "vitest", "run", "--dir", rel)
	cmd.Dir = repoRoot
	var childEnv []string
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "HOME=") || strings.HasPrefix(kv, "JAXOS_HOME=") || strings.HasPrefix(kv, "CHILD_SIGNAL_DIR=") {
			continue
		}
		childEnv = append(childEnv, kv)
	}
	cmd.Env = append(childEnv, "HOME="+env.userHome, "JAXOS_HOME="+env.jaxosHome, "CHILD_SIGNAL_DIR="+scratch)
	var output bytes.Buffer
	cmd.Stdout = &output
	cmd.Stderr = &output
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(90 * time.Second)
	for {
		if _, err := os.Stat(filepath.Join(scratch, "contended")); err == nil {
			break
		}
		if time.Now().After(deadline) {
			_ = cmd.Process.Kill()
			t.Fatalf("child never reported contention: %s", output.String())
		}
		time.Sleep(20 * time.Millisecond)
	}
	// Give the child time to enter its real PUT and block on the held lock.
	time.Sleep(300 * time.Millisecond)
	close(releaseFirst)

	select {
	case rec := <-firstDone:
		if body := decodeBody(t, rec); body["ok"] != true {
			t.Fatalf("go response = %v", body)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("go request timed out")
	}
	if err := cmd.Wait(); err != nil {
		t.Fatalf("child failed: %v\n%s", err, output.String())
	}
	if _, err := os.Stat(filepath.Join(scratch, "done")); err != nil {
		t.Fatalf("child never completed its write: %s", output.String())
	}
	stored, err := core.ReadGeneralSettings(env.jaxosHome, env.userHome)
	if err != nil {
		t.Fatal(err)
	}
	if !stored.Integrations.Ttyd {
		t.Fatalf("go edit lost: %+v", stored.Integrations)
	}
	if stored.Integrations.Subscriptions == nil || !stored.Integrations.Subscriptions.Claude {
		t.Fatalf("ts edit lost: %+v", stored.Integrations.Subscriptions)
	}
	var auditRows int
	if err := fileHandle.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), "SELECT COUNT(*) FROM mutations WHERE kind = 'general-settings-write'").Scan(&auditRows)
	}); err != nil {
		t.Fatal(err)
	}
	if auditRows != 2 {
		t.Fatalf("audit rows = %d", auditRows)
	}
}
