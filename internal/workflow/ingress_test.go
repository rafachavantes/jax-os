package workflow

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const testSHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

func baseEvent(eventType, emitter, role string) map[string]any {
	return map[string]any{
		"project": "proj", "type": eventType, "emitter": emitter, "role": role,
		"source": core.SourceByEmitter[emitter],
	}
}

func withPane(ev map[string]any) map[string]any {
	ev["pane"] = "%1"
	ev["tmux_incarnation"] = "100:200"
	return ev
}

func withRun(ev map[string]any) map[string]any {
	ev["run_id"] = "aaaaaaaaaaaa"
	return ev
}

func validEvents() map[string]map[string]any {
	runStarted := withRun(baseEvent("run-started", "wrapper", "builder"))
	runStarted["payload"] = map[string]any{
		"phase": "p1", "runtime": "codex", "kind": "spec", "target": "x", "caller": "codex",
		"caller_session": "s", "model": "m", "effort": "high", "session": "sess", "repo": "repo",
	}
	runFinished := withRun(baseEvent("run-finished", "wrapper", "builder"))
	runFinished["payload"] = map[string]any{
		"phase": "p1", "exit_code": 0, "contract_status": "ok", "report_path": "/r",
		"summary": "ok", "head_sha": testSHA, "result": "success",
	}
	question := withPane(baseEvent("question", "claude-pretool", "lead"))
	question["payload"] = map[string]any{"tool_use_id": "tu_1", "questions": []any{
		map[string]any{"question": "q?", "options": []any{map[string]any{"label": "a"}}},
	}}
	resolved := withPane(baseEvent("question-resolved", "claude-posttool", "lead"))
	resolved["payload"] = map[string]any{"tool_use_id": "tu_1"}
	attention := withPane(baseEvent("attention-needed", "claude-notification", "lead"))
	attention["payload"] = map[string]any{"reason": "needs input"}
	stopped := withPane(baseEvent("turn-stopped", "claude-stop", "lead"))
	stopped["payload"] = map[string]any{"message_tail": "some text"}
	tagged := withPane(baseEvent("turn-stopped", "claude-stop", "lead"))
	tagged["payload"] = map[string]any{"capsule_rule": "tag", "capsule_status": "done"}
	started := withPane(baseEvent("turn-started", "claude-userprompt", "lead"))
	started["payload"] = map[string]any{}
	answered := baseEvent("question-answered", "jaxos", "lead")
	answered["payload"] = map[string]any{"kind": "structured", "question_event_id": 1, "tool_use_id": "tu_1", "mutation_id": 2, "ok": true}
	merge := baseEvent("merge-approved", "wrapper", "lead")
	merge["payload"] = map[string]any{
		"phase": "Wave 2C", "branch": "feat/x", "sha": testSHA, "target": "main",
		"approved_by": "owner", "merge_sha": testSHA,
	}
	gc := baseEvent("gc-removed", "wrapper", "lead")
	gc["payload"] = map[string]any{"run_id": "aaaaaaaaaaaa", "branch": "b", "worktree": "/w", "reason": "aged", "age_days": 1.5}
	tool := withPane(baseEvent("tool-used", "claude-toolused", "lead"))
	tool["payload"] = map[string]any{"tool": "Read"}
	subStart := withPane(baseEvent("subagent-started", "claude-subagentstart", "lead"))
	subStart["payload"] = map[string]any{"agent_id": "a", "agent_type": "explore"}
	subStop := withPane(baseEvent("subagent-stopped", "claude-subagentstop", "lead"))
	subStop["payload"] = map[string]any{"agent_id": "a"}
	missionStatus := baseEvent("mission-status-updated", "wrapper", "lead")
	missionStatus["payload"] = map[string]any{"missionId": 1, "missionName": "M", "missionStatusLine": "", "milestonesDone": 1, "milestonesTotal": 2}
	missionDone := baseEvent("mission-finished", "wrapper", "lead")
	missionDone["payload"] = map[string]any{"missionId": 1, "missionName": "M", "outcome": "done"}
	pr := baseEvent("pr-opened", "wrapper", "lead")
	pr["payload"] = map[string]any{
		"repo": "r", "branch": "b", "sha": testSHA, "base": "main", "pr_number": 3,
		"pr_url": "https://github.com/owner/repo/pull/3", "kind": "feature",
	}
	launched := withRun(baseEvent("builder-launched", "wrapper", "builder"))
	launched["payload"] = map[string]any{"launched_at": "2026-12-03T10:00:00Z", "worktree": "/w", "runtime_model": "opencode-builder", "model": "m", "profile": "default"}
	return map[string]map[string]any{
		"run-started": runStarted, "run-finished": runFinished, "question": question,
		"question-resolved": resolved, "attention-needed": attention, "turn-stopped": stopped,
		"tagged": tagged, "turn-started": started, "question-answered": answered,
		"merge-approved": merge, "gc-removed": gc, "tool-used": tool,
		"subagent-started": subStart, "subagent-stopped": subStop,
		"mission-status-updated": missionStatus, "mission-finished": missionDone,
		"pr-opened": pr, "builder-launched": launched,
	}
}

func TestParseIngressAllEventTypes(t *testing.T) {
	for name, raw := range validEvents() {
		ev, err := ParseIngress(raw)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if ev.Type == "" || ev.Project != "proj" {
			t.Fatalf("%s: %#v", name, ev)
		}
	}
}

func TestParseIngressRejectsUnknownKeysAndEmitter(t *testing.T) {
	raw := validEvents()["turn-started"]
	raw["extra"] = 1
	if _, err := ParseIngress(raw); err == nil || !strings.Contains(err.Error(), "unknown key extra") {
		t.Fatalf("err = %v", err)
	}
	bad := validEvents()["turn-started"]
	bad["emitter"] = "codex-stop"
	bad["source"] = "deterministic"
	if _, err := ParseIngress(bad); err == nil || !strings.Contains(err.Error(), "cannot emit") {
		t.Fatalf("err = %v", err)
	}
	internal := validEvents()["turn-started"]
	internal["emitter"] = "jaxos"
	if _, err := ParseIngress(internal); err == nil {
		t.Fatal("jaxos emitter must be rejected by the matrix for turn-started")
	}
}

func TestParseIngressPaneIdentityRules(t *testing.T) {
	claude := baseEvent("turn-started", "claude-userprompt", "lead")
	claude["payload"] = map[string]any{}
	if _, err := ParseIngress(claude); err == nil || !strings.Contains(err.Error(), "pane required") {
		t.Fatalf("claude err = %v", err)
	}
	codex := withPane(baseEvent("turn-started", "codex-userprompt", "lead"))
	codex["payload"] = map[string]any{}
	if _, err := ParseIngress(codex); err == nil || !strings.Contains(err.Error(), "canonical session uuid") {
		t.Fatalf("codex err = %v", err)
	}
	codex["harness_session"] = "0191f0aa-dddd-7000-8000-00000000000d"
	if _, err := ParseIngress(codex); err != nil {
		t.Fatalf("codex valid: %v", err)
	}
	agy := withPane(baseEvent("turn-started", "agy-userprompt", "lead"))
	agy["payload"] = map[string]any{}
	if _, err := ParseIngress(agy); err == nil || !strings.Contains(err.Error(), "canonical session uuid") {
		t.Fatalf("agy err = %v", err)
	}
	builder := withPane(baseEvent("run-started", "wrapper", "builder"))
	builder["run_id"] = "aaaaaaaaaaaa"
	builder["payload"] = validEvents()["run-started"]["payload"]
	if _, err := ParseIngress(builder); err == nil || !strings.Contains(err.Error(), "pane only") {
		t.Fatalf("builder err = %v", err)
	}
}

func TestParseIngressPayloadCap(t *testing.T) {
	raw := validEvents()["question"]
	questions := []any{}
	for i := 0; i < 9; i++ {
		questions = append(questions, map[string]any{
			"question": strings.Repeat("x", 2000),
			"options":  []any{map[string]any{"label": "a"}},
		})
	}
	raw["payload"] = map[string]any{"tool_use_id": "tu", "questions": questions}
	if _, err := ParseIngress(raw); err == nil || !strings.Contains(err.Error(), "payload exceeds") {
		t.Fatalf("err = %v", err)
	}
}

func TestParseIngressTurnStoppedShapes(t *testing.T) {
	merge := validEvents()["turn-stopped"]
	merge["payload"] = map[string]any{
		"capsule_rule": "merge-question", "capsule_status": "needs_input", "capsule_attempts": 0,
		"merge_ask": 1, "merge_branch": "feat/x", "merge_target": "main", "merge_head_sha": nil,
	}
	if _, err := ParseIngress(merge); err != nil {
		t.Fatalf("merge: %v", err)
	}
	mixed := validEvents()["tagged"]
	mixed["payload"] = map[string]any{"capsule_rule": "tag", "capsule_status": "done", "message_tail": "x"}
	if _, err := ParseIngress(mixed); err == nil || !strings.Contains(err.Error(), "message_tail cannot accompany") {
		t.Fatalf("mixed err = %v", err)
	}
	attempts := validEvents()["turn-stopped"]
	attempts["payload"] = map[string]any{"message_tail": "x", "capsule_attempts": 1}
	if _, err := ParseIngress(attempts); err == nil {
		t.Fatal("producer-supplied capsule_attempts must be rejected")
	}
}

func TestParseIngressStripsInvalidFindings(t *testing.T) {
	raw := withRun(baseEvent("run-finished", "wrapper", "reviewer"))
	raw["payload"] = map[string]any{
		"phase": "p1", "exit_code": 0, "contract_status": "ok", "report_path": "/r",
		"summary": "ok", "verdict": "approve",
		"findings": map[string]any{"high": 1, "medium": 0, "low": 1000},
	}
	ev, err := ParseIngress(raw)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := ev.Payload["findings"]; ok {
		t.Fatalf("findings not stripped: %v", ev.Payload)
	}
}

func TestParseSessionAndAnswerBody(t *testing.T) {
	sess, err := ParseSessionBody(map[string]any{
		"project": "p", "session": "sess", "pane": "%1", "role": "lead", "tmux_incarnation": "1:2",
	})
	if err != nil || sess.Session != "sess" || sess.Role != "lead" {
		t.Fatalf("sess = %#v err = %v", sess, err)
	}
	if _, err := ParseSessionBody(map[string]any{"project": "p", "session": "s", "pane": "%1", "role": "builder", "tmux_incarnation": "1:2"}); err == nil {
		t.Fatal("role must be lead/adhoc")
	}
	answer, err := ParseAnswerBody(map[string]any{"event_id": 7, "reply": "1: 2\n2: hello"})
	if err != nil || answer.QuestionEventID != 7 {
		t.Fatalf("answer = %#v err = %v", answer, err)
	}
	for _, body := range []map[string]any{
		{"event_id": 1, "question_event_id": 2, "reply": "1: 1"},
		{"event_id": 0, "reply": "1: 1"},
		{"event_id": 1, "reply": ""},
		{"event_id": 1, "reply": "a\tb"},
		{"event_id": 1, "reply": strings.Repeat("1: a\n", 11)},
	} {
		if _, err := ParseAnswerBody(body); err == nil {
			t.Fatalf("body %v unexpectedly accepted", body)
		}
	}
}

func TestRenderMessageAndForwardBody(t *testing.T) {
	row := core.WorkflowEventRow{
		ID: 4, Ts: "t", Type: "question", Project: "proj", Role: "lead", Source: "deterministic",
		Emitter: "claude-pretool", Payload: map[string]any{
			"tool_use_id": "tu", "questions": []any{map[string]any{
				"question": "ship?", "multiSelect": true,
				"options": []any{map[string]any{"label": "yes", "description": "do it"}},
			}},
		},
	}
	msg := RenderMessage(row, "", "")
	if !strings.Contains(msg, "Q1: ship? (choose one or more)") || !strings.Contains(msg, "1) yes — do it") {
		t.Fatalf("msg = %q", msg)
	}
	body := ToForwardBody(row, "http://v", "sess")
	if body.EventID != 4 || !strings.HasPrefix(body.Message, "Workflow event #4\n") {
		t.Fatalf("body = %#v", body)
	}
	if _, ok := body.Payload["tool_use_id"]; ok {
		t.Fatal("forward payload must be projected")
	}
}

func TestSignBodyVector(t *testing.T) {
	mac := hmac.New(sha256.New, []byte("secret"))
	_, _ = mac.Write([]byte(`{"a":1}`))
	want := "sha256=" + hex.EncodeToString(mac.Sum(nil))
	if got := SignBody([]byte(`{"a":1}`), "secret"); got != want {
		t.Fatalf("got %s want %s", got, want)
	}
}

func TestForwardNotification(t *testing.T) {
	var captured []byte
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Content-Type") != "application/json" {
			t.Errorf("content-type = %s", r.Header.Get("Content-Type"))
		}
		captured, _ = io.ReadAll(r.Body)
		if r.Header.Get("X-Hub-Signature-256") != SignBody(captured, "s3cret") {
			t.Errorf("bad signature")
		}
		w.WriteHeader(http.StatusAccepted)
	}))
	defer server.Close()
	target := NotificationTarget{URL: server.URL, Secret: "s3cret"}
	res := ForwardNotification(context.Background(), server.Client(), []byte(`{"x":"y"}`), target)
	if !res.OK || res.Status != http.StatusAccepted || string(captured) != `{"x":"y"}` {
		t.Fatalf("res = %#v captured = %s", res, captured)
	}
	failing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(500) }))
	defer failing.Close()
	if res := ForwardNotification(context.Background(), failing.Client(), []byte("{}"), NotificationTarget{URL: failing.URL, Secret: "s"}); res.OK {
		t.Fatal("500 must not be ok")
	}
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(200 * time.Millisecond)
	}))
	defer slow.Close()
	client := &http.Client{Timeout: 10 * time.Millisecond}
	if res := ForwardNotification(context.Background(), client, []byte("{}"), NotificationTarget{URL: slow.URL, Secret: "s"}); res.OK {
		t.Fatal("timeout must not be ok")
	}
}

func TestResolveWebhookTarget(t *testing.T) {
	home := t.TempDir()
	if _, ok := ResolveWebhookTarget(home, func(string) (string, bool) { return "", false }, false); ok {
		t.Fatal("integration off must fail closed")
	}
	env := map[string]string{"NOTIFICATION_WEBHOOK_URL": "http://x", "NOTIFICATION_WEBHOOK_SECRET": "s"}
	target, ok := ResolveWebhookTarget(home, func(k string) (string, bool) { v, ok := env[k]; return v, ok }, true)
	if !ok || target.URL != "http://x" || target.Secret != "s" {
		t.Fatalf("target = %#v ok = %v", target, ok)
	}
	if _, ok := ResolveWebhookTarget(home, func(string) (string, bool) { return "", false }, true); ok {
		t.Fatal("missing env must fail closed")
	}
}

func TestParseIngressJSONRoundTripSafety(t *testing.T) {
	// A payload decoded from JSON uses float64 numbers; ensure the validator accepts it.
	raw := validEvents()["question-answered"]
	encoded, _ := json.Marshal(raw)
	var decoded map[string]any
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatal(err)
	}
	if _, err := ParseIngress(decoded); err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(decoded["payload"]); got == "" {
		t.Fatal("payload missing")
	}
	if !reflect.DeepEqual(decoded["type"], "question-answered") {
		t.Fatal("type changed")
	}
}
