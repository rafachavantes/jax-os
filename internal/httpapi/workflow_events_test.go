package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/rafachavantes/jax-os/internal/db"
)

func enableWorkflowSettings(t *testing.T, env *testEnv) {
	t.Helper()
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"webhook":true,"classifier":true}}`)
	if err := db.SetAfk(context.Background(), env.handle.Writer(), true, env.now); err != nil {
		t.Fatal(err)
	}
}

func questionJSON(tool, pane string) string {
	return fmt.Sprintf(`{"project":"proj","role":"lead","type":"question","source":"deterministic","emitter":"claude-pretool","pane":%q,"tmux_incarnation":"100:200","payload":{"tool_use_id":%q,"questions":[{"question":"q?","options":[{"label":"a"},{"label":"b"}]}]}}`, pane, tool)
}

func turnStoppedJSON(pane, messageTail string) string {
	return fmt.Sprintf(`{"project":"proj","role":"lead","type":"turn-stopped","source":"deterministic","emitter":"claude-stop","pane":%q,"tmux_incarnation":"100:200","payload":{"message_tail":%q}}`, pane, messageTail)
}

func eventID(t *testing.T, rec *httptest.ResponseRecorder) int64 {
	t.Helper()
	data := dataOf(t, rec)
	id, ok := data["id"].(float64)
	if !ok {
		t.Fatalf("no id: %v", data)
	}
	return int64(id)
}

func TestWorkflowEventsPostValidation(t *testing.T) {
	env := newTestEnv(t, nil)
	resp := decodeBody(t, env.do(t, "POST", "/api/workflow/events", `{"project":"p"}`, nil))
	if resp["ok"] != false || !strings.HasPrefix(resp["error"].(string), "invalid event:") {
		t.Fatalf("resp = %v", resp)
	}
	internal := `{"project":"proj","role":"lead","type":"attention-needed","source":"deterministic","emitter":"jaxos","pane":"%1","tmux_incarnation":"1:2","payload":{"reason":"x"}}`
	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/events", internal, nil))
	if resp["error"] != "emitter jaxos is internal" {
		t.Fatalf("internal resp = %v", resp)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/events", questionJSON("tu", "%1"), map[string]string{"Sec-Fetch-Site": "cross-site"}))
	if resp["error"] != "cross-site request blocked" {
		t.Fatalf("csrf resp = %v", resp)
	}
	big := questionJSON("tu", "%1") + strings.Repeat(" ", 70*1024)
	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/events", big, nil))
	if resp["error"] != "request too large" {
		t.Fatalf("big resp = %v", resp)
	}
}

func TestWorkflowEventsDuplicateRunFinished(t *testing.T) {
	env := newTestEnv(t, nil)
	event := `{"project":"proj","run_id":"aaaaaaaaaaaa","role":"builder","type":"run-finished","source":"deterministic","emitter":"wrapper","payload":{"phase":"p","exit_code":0,"contract_status":"ok","report_path":"/r","summary":"ok","head_sha":null,"result":"success"}}`
	first := env.do(t, "POST", "/api/workflow/events", event, nil)
	if first.Code != http.StatusOK {
		t.Fatalf("first status = %d", first.Code)
	}
	second := env.do(t, "POST", "/api/workflow/events", event, nil)
	if second.Code != http.StatusConflict {
		t.Fatalf("second status = %d body=%s", second.Code, second.Body.String())
	}
	resp := decodeBody(t, second)
	if resp["error"] != db.RunAlreadyFinished {
		t.Fatalf("second resp = %v", resp)
	}
}

func TestWorkflowEventsForwardAndPoll(t *testing.T) {
	var captured []byte
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		captured, _ = io.ReadAll(r.Body)
		if r.Header.Get("X-Hub-Signature-256") == "" {
			t.Errorf("missing signature")
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()
	env := newTestEnv(t, func(opts *Options) {
		opts.LookupEnv = func(key string) (string, bool) {
			switch key {
			case "NOTIFICATION_WEBHOOK_URL":
				return server.URL, true
			case "NOTIFICATION_WEBHOOK_SECRET":
				return "s3cret", true
			}
			return "", false
		}
	})
	enableWorkflowSettings(t, env)
	rec := env.do(t, "POST", "/api/workflow/events", questionJSON("tu-1", "%1"), nil)
	body := decodeBody(t, rec)
	if body["ok"] != true || body["forwarded"] != true {
		t.Fatalf("body = %v", body)
	}
	data := body["data"].(map[string]any)
	if data["delivery"] != "delivered" {
		t.Fatalf("delivery = %v", data)
	}
	if len(captured) == 0 || !strings.Contains(string(captured), "Workflow event #") {
		t.Fatalf("captured = %s", captured)
	}
	var forward map[string]any
	if err := json.Unmarshal(captured, &forward); err != nil {
		t.Fatal(err)
	}
	payload := forward["payload"].(map[string]any)
	if _, ok := payload["tool_use_id"]; ok {
		t.Fatalf("forward payload leaked tool_use_id: %v", payload)
	}

	// Poll fallback: pending only, pending=1 required, LOCAL_ONLY stripped.
	withTargets := newTestEnv(t, nil)
	enableWorkflowSettings(t, withTargets)
	rec = withTargets.do(t, "POST", "/api/workflow/events", questionJSON("tu-2", "%2"), nil)
	if decodeBody(t, rec)["forwarded"] != false {
		t.Fatalf("no target must stay pending: %s", rec.Body.String())
	}
	resp := decodeBody(t, withTargets.do(t, "GET", "/api/workflow/events", "", nil))
	if resp["error"] != "pending=1 required" {
		t.Fatalf("poll without pending = %v", resp)
	}
	rec = withTargets.do(t, "GET", "/api/workflow/events?pending=1", "", nil)
	poll := decodeBody(t, rec)
	rows := poll["data"].([]any)
	if len(rows) != 1 {
		t.Fatalf("rows = %v", rows)
	}
	row := rows[0].(map[string]any)
	if _, ok := row["payload"].(map[string]any)["tool_use_id"]; ok {
		t.Fatalf("poll leaked tool_use_id: %v", row)
	}
	if !strings.Contains(row["message"].(string), "Workflow event #") {
		t.Fatalf("message = %v", row["message"])
	}
	id := int64(row["event_id"].(float64))
	ack := dataOf(t, withTargets.do(t, "POST", "/api/workflow/events/ack", fmt.Sprintf(`{"ids":[%d]}`, id), nil))
	if ack["acked"] != float64(1) {
		t.Fatalf("ack = %v", ack)
	}
}

func TestWorkflowEventsDeferredClassifyAndSessions(t *testing.T) {
	env := newTestEnv(t, nil)
	enableWorkflowSettings(t, env)
	rec := env.do(t, "POST", "/api/workflow/events", turnStoppedJSON("%1", "ambiguous prose"), nil)
	if decodeBody(t, rec)["ok"] != true {
		t.Fatalf("insert failed: %s", rec.Body.String())
	}
	id := eventID(t, rec)
	rec = env.do(t, "GET", "/api/workflow/events/deferred", "", nil)
	deferred := decodeBody(t, rec)["data"].([]any)
	if len(deferred) != 1 || deferred[0].(map[string]any)["message_tail"] != "ambiguous prose" {
		t.Fatalf("deferred = %v", deferred)
	}
	for attempt := 1; attempt <= 4; attempt++ {
		settled := dataOf(t, env.do(t, "POST", "/api/workflow/events/classify", fmt.Sprintf(`{"id":%d,"failed":true}`, id), nil))
		if settled["settled"] != true {
			t.Fatalf("attempt %d = %v", attempt, settled)
		}
	}
	rule := scanHTTP(t, env, "SELECT json_extract(payload, '$.capsule_rule') FROM workflow_events WHERE id = ?", id)
	if rule != "deferred" {
		t.Fatalf("attempt 4 rule = %v", rule)
	}
	dataOf(t, env.do(t, "POST", "/api/workflow/events/classify", fmt.Sprintf(`{"id":%d,"failed":true}`, id), nil))
	rule = scanHTTP(t, env, "SELECT json_extract(payload, '$.capsule_rule') FROM workflow_events WHERE id = ?", id)
	if rule != "abandoned" {
		t.Fatalf("attempt 5 rule = %v", rule)
	}
	resp := decodeBody(t, env.do(t, "POST", "/api/workflow/events/classify", fmt.Sprintf(`{"id":%d,"capsule_status":"unknown"}`, id), nil))
	if resp["error"] != "capsule_status not allowed" {
		t.Fatalf("unknown status = %v", resp)
	}

	session := dataOf(t, env.do(t, "POST", "/api/workflow/sessions", `{"project":"proj","session":"sess","pane":"%1","role":"lead","tmux_incarnation":"100:200"}`, nil))
	if session["session"] != "sess" || session["role"] != "lead" {
		t.Fatalf("session = %v", session)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/sessions", `{"project":"proj","session":"sess","pane":"%1","role":"builder","tmux_incarnation":"100:200"}`, nil))
	if resp["ok"] != false {
		t.Fatalf("invalid session = %v", resp)
	}
}

func scanHTTP(t *testing.T, env *testEnv, query string, args ...any) any {
	t.Helper()
	var value any
	env.write(t, func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), query, args...).Scan(&value)
	})
	return value
}

func TestDashboardMuxIsolatesAgyCallbackRoutes(t *testing.T) {
	paths := []string{
		"/agy-endpoint",
		"/agy-callback",
		"/agy-delivered",
		"/api/workflow/agy-endpoint",
		"/api/workflow/agy-callback",
		"/api/workflow/agy-delivered",
	}

	env := newTestEnv(t, nil)
	for _, p := range paths {
		for _, method := range []string{http.MethodPost, http.MethodGet} {
			rec := env.do(t, method, p, `{}`, nil)
			if rec.Code != http.StatusNotFound {
				t.Fatalf("no-SPA %s %s = %d, want 404 (body=%q)", method, p, rec.Code, rec.Body.String())
			}
		}
	}

	spaEnv := newTestEnv(t, func(opts *Options) {
		opts.WebFS = fstest.MapFS{
			"index.html": {Data: []byte("<html></html>")},
		}
	})
	for _, p := range paths {
		rec := spaEnv.do(t, http.MethodPost, p, `{}`, nil)
		if strings.HasPrefix(p, "/api/") {
			if rec.Code != http.StatusNotFound {
				t.Fatalf("SPA POST %s = %d, want 404", p, rec.Code)
			}
		} else if rec.Code != http.StatusMethodNotAllowed {
			t.Fatalf("SPA POST %s = %d, want 405", p, rec.Code)
		}
	}
}
