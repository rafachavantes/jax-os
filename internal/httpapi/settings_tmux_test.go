package httpapi

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"modernc.org/sqlite"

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
	env.srv.settingsUpdateErrHook = func(err error) {
		t.Fatalf("settingsUpdateErrHook must not fire on GET: %v", err)
	}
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

type lockedBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.b.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.b.String()
}

func writeSignalFile(t *testing.T, path string) {
	t.Helper()
	if err := os.WriteFile(path, []byte("1"), 0o600); err != nil {
		t.Fatalf("write signal %s: %v", path, err)
	}
}

func waitSignalForTest(t *testing.T, path string, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(path); err == nil {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", path)
}

func waitSignalOrChildExit(t *testing.T, path string, timeout time.Duration, childDone <-chan struct{}, childErr *error, childOut *lockedBuffer) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(path); err == nil {
			return
		}
		select {
		case <-childDone:
			t.Fatalf("child exited before %s: %v\n%s", path, *childErr, childOut.String())
		default:
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", path)
}

func doSettingsPut(handler http.Handler, body string) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, request(http.MethodPut, "/api/settings", body))
	return rec
}

func TestSettingsPutSerializesCrossProcess(t *testing.T) {
	root := t.TempDir()
	jaxosHome := filepath.Join(root, "jaxos")
	userHome := filepath.Join(root, "home")
	signalDir := filepath.Join(root, "signals")
	for _, dir := range []string{jaxosHome, userHome, signalDir} {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	dbPath := filepath.Join(jaxosHome, "jaxos.db")
	fileHandle, err := db.OpenFile(context.Background(), dbPath)
	if err != nil {
		t.Fatal(err)
	}
	writeSettingsFile(t, jaxosHome, `{"integrations":{"agents":{"claude":false,"codex":false,"opencode":false,"agy":false}}}`)

	ctx, cancel := context.WithCancel(context.Background())
	releaseFirst := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseFirst) }) }

	childOut := &lockedBuffer{}
	var cmd *exec.Cmd
	var childErr error
	var childStarted bool
	childDone := make(chan struct{})

	var firstRec *httptest.ResponseRecorder
	var firstStarted bool
	firstDone := make(chan struct{})

	t.Cleanup(func() {
		release()
		cancel()
		if childStarted {
			select {
			case <-childDone:
			default:
				_ = cmd.Process.Kill()
			}
			<-childDone
		}
		if firstStarted {
			<-firstDone
		}
		_ = fileHandle.Close()
	})

	cmd = exec.CommandContext(ctx, os.Args[0], "-test.run=^TestSettingsPutCrossProcessChild$")
	cmd.Env = append(os.Environ(),
		"JAXOS_TEST_SETTINGS_CHILD=1",
		"JAXOS_TEST_SETTINGS_JAXOS_HOME="+jaxosHome,
		"JAXOS_TEST_SETTINGS_USER_HOME="+userHome,
		"JAXOS_TEST_SETTINGS_DB="+dbPath,
		"JAXOS_TEST_SETTINGS_SIGNAL_DIR="+signalDir,
	)
	cmd.Stdout = childOut
	cmd.Stderr = childOut
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	childStarted = true
	go func() {
		childErr = cmd.Wait()
		close(childDone)
	}()

	waitSignalOrChildExit(t, filepath.Join(signalDir, "ready"), 10*time.Second, childDone, &childErr, childOut)

	parentSrv := New(Options{
		DB:        fileHandle,
		JaxosHome: jaxosHome,
		UserHome:  userHome,
		LookupEnv: func(string) (string, bool) { return "", false },
		Now:       time.Now,
	})
	var firstHookErr error
	parentSrv.settingsAfterReadHook = func() {
		if err := os.WriteFile(filepath.Join(signalDir, "parent_locked"), []byte("1"), 0o600); err != nil {
			firstHookErr = err
			release()
			return
		}
		<-releaseFirst
	}
	firstStarted = true
	go func() {
		defer close(firstDone)
		firstRec = doSettingsPut(parentSrv.Handler(), `{"integrations":{"ttyd":true}}`)
	}()
	parentLockedPath := filepath.Join(signalDir, "parent_locked")
	lockDeadline := time.Now().Add(10 * time.Second)
	for {
		if _, err := os.Stat(parentLockedPath); err == nil {
			break
		}
		select {
		case <-firstDone:
			if firstHookErr != nil {
				t.Fatalf("write signal %s: %v", parentLockedPath, firstHookErr)
			}
			t.Fatal("parent PUT 1 exited before writing parent_locked")
		case <-childDone:
			t.Fatalf("child exited before %s: %v\n%s", parentLockedPath, childErr, childOut.String())
		default:
		}
		if time.Now().After(lockDeadline) {
			t.Fatalf("timed out waiting for %s", parentLockedPath)
		}
		time.Sleep(5 * time.Millisecond)
	}

	waitSignalOrChildExit(t, filepath.Join(signalDir, "child_default_entering"), 10*time.Second, childDone, &childErr, childOut)
	select {
	case <-childDone:
		t.Fatalf("child exited during lock hold: %v\n%s", childErr, childOut.String())
	case <-time.After(250 * time.Millisecond):
	}
	release()

	select {
	case <-firstDone:
	case <-time.After(10 * time.Second):
		t.Fatal("parent PUT 1 timed out")
	}
	if firstHookErr != nil {
		t.Fatalf("write signal %s: %v", parentLockedPath, firstHookErr)
	}
	if body := decodeBody(t, firstRec); body["ok"] != true {
		t.Fatalf("parent PUT 1 = %v", body)
	}
	writeSignalFile(t, filepath.Join(signalDir, "parent_committed"))

	select {
	case <-childDone:
	case <-time.After(10 * time.Second):
		t.Fatal("child did not finish")
	}
	if childErr != nil {
		t.Fatalf("child failed: %v\n%s", childErr, childOut.String())
	}
	if _, err := os.Stat(filepath.Join(signalDir, "done")); err != nil {
		t.Fatalf("child never completed its write: %s", childOut.String())
	}
	stored, err := core.ReadGeneralSettings(jaxosHome, userHome)
	if err != nil {
		t.Fatal(err)
	}
	if !stored.Integrations.Ttyd {
		t.Fatalf("parent edit lost: %+v", stored.Integrations)
	}
	if stored.Integrations.Subscriptions == nil || !stored.Integrations.Subscriptions.Claude {
		t.Fatalf("child edit lost: %+v", stored.Integrations.Subscriptions)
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

func TestSettingsPutCrossProcessChild(t *testing.T) {
	if os.Getenv("JAXOS_TEST_SETTINGS_CHILD") != "1" {
		t.Skip("helper subprocess for TestSettingsPutSerializesCrossProcess")
	}
	jaxosHome := os.Getenv("JAXOS_TEST_SETTINGS_JAXOS_HOME")
	userHome := os.Getenv("JAXOS_TEST_SETTINGS_USER_HOME")
	dbPath := os.Getenv("JAXOS_TEST_SETTINGS_DB")
	signalDir := os.Getenv("JAXOS_TEST_SETTINGS_SIGNAL_DIR")
	if jaxosHome == "" || userHome == "" || dbPath == "" || signalDir == "" {
		t.Fatal("missing child environment")
	}
	ctx := context.Background()
	shortDB, err := db.OpenFileWithBusyTimeout(ctx, dbPath, 150*time.Millisecond)
	if err != nil {
		t.Fatalf("open short db: %v", err)
	}
	defer func() { _ = shortDB.Close() }()
	normalDB, err := db.OpenFile(ctx, dbPath)
	if err != nil {
		t.Fatalf("open normal db: %v", err)
	}
	defer func() { _ = normalDB.Close() }()

	var busyTimeout int
	if err := normalDB.Writer().WriteTx(ctx, func(tx *db.Tx) error {
		return tx.QueryRowContext(ctx, "PRAGMA busy_timeout").Scan(&busyTimeout)
	}); err != nil {
		t.Fatalf("read busy_timeout: %v", err)
	}
	if busyTimeout != 5000 {
		t.Fatalf("busy_timeout = %d, want 5000", busyTimeout)
	}
	writeSignalFile(t, filepath.Join(signalDir, "ready"))
	waitSignalForTest(t, filepath.Join(signalDir, "parent_locked"), 10*time.Second)

	shortSrv := New(Options{
		DB:        shortDB,
		JaxosHome: jaxosHome,
		UserHome:  userHome,
		LookupEnv: func(string) (string, bool) { return "", false },
		Now:       time.Now,
	})
	var capturedErr error
	shortSrv.settingsUpdateErrHook = func(err error) { capturedErr = err }
	rec := doSettingsPut(shortSrv.Handler(), `{"integrations":{"subscriptions":{"claude":true}}}`)
	body := decodeBody(t, rec)
	if body["ok"] != false || body["error"] != "settings-audit-unavailable" {
		t.Fatalf("short-timeout PUT = %v", body)
	}
	var sqliteErr *sqlite.Error
	if !errors.As(capturedErr, &sqliteErr) || sqliteErr.Code()&0xff != 5 {
		t.Fatalf("captured error = %v, want SQLITE_BUSY", capturedErr)
	}

	normalSrv := New(Options{
		DB:        normalDB,
		JaxosHome: jaxosHome,
		UserHome:  userHome,
		LookupEnv: func(string) (string, bool) { return "", false },
		Now:       time.Now,
	})
	normalDB.Writer().BeforeBeginImmediate = func() {
		writeSignalFile(t, filepath.Join(signalDir, "child_default_entering"))
	}
	var sawTtyd bool
	normalSrv.settingsAfterReadHook = func() {
		settings, err := core.ReadGeneralSettings(jaxosHome, userHome)
		if err == nil {
			sawTtyd = settings.Integrations.Ttyd
		}
	}
	rec = doSettingsPut(normalSrv.Handler(), `{"integrations":{"subscriptions":{"claude":true}}}`)
	body = decodeBody(t, rec)
	if body["ok"] != true {
		t.Fatalf("default-timeout PUT = %v", body)
	}
	data, ok := body["data"].(map[string]any)
	if !ok {
		t.Fatalf("PUT data = %v", body)
	}
	integrations, ok := data["integrations"].(map[string]any)
	if !ok || integrations["ttyd"] != true {
		t.Fatalf("PUT integrations = %v", data["integrations"])
	}
	subscriptions, ok := integrations["subscriptions"].(map[string]any)
	if !ok || subscriptions["claude"] != true {
		t.Fatalf("PUT subscriptions = %v", integrations["subscriptions"])
	}
	if !sawTtyd {
		t.Fatal("PUT 2 did not observe the parent's committed ttyd edit")
	}
	waitSignalForTest(t, filepath.Join(signalDir, "parent_committed"), 10*time.Second)
	writeSignalFile(t, filepath.Join(signalDir, "done"))
}
