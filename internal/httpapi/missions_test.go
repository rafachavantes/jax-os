package httpapi

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/db"
)

func startTestMission(t *testing.T, env *testEnv, body string) map[string]any {
	t.Helper()
	return dataOf(t, env.do(t, "POST", "/api/mission", body, nil))
}

func eventDelivery(t *testing.T, env *testEnv, eventType string) string {
	t.Helper()
	var delivery string
	env.write(t, func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(),
			"SELECT delivery FROM workflow_events WHERE type = ? ORDER BY id DESC LIMIT 1", eventType).Scan(&delivery)
	})
	return delivery
}

func TestMissionStart(t *testing.T) {
	env := newTestEnv(t, nil)
	if body := decodeBody(t, env.do(t, "GET", "/api/mission/current", "", nil)); body["ok"] != true || body["data"] != nil {
		t.Fatalf("current = %v", body)
	}

	mission := startTestMission(t, env, `{"name":"Mission","goal":"Goal","milestones":["Build","Ship"]}`)
	if mission["statusLine"] != "" || mission["state"] != "active" || mission["autonomous"] != false {
		t.Fatalf("mission = %v", mission)
	}
	milestones := mission["milestones"].([]any)
	if len(milestones) != 2 || milestones[0].(map[string]any)["state"] != "pending" {
		t.Fatalf("milestones = %v", milestones)
	}
	if got := mutationCount(t, env, "mission-start"); got != 1 {
		t.Fatalf("mission-start = %d", got)
	}
	var events int
	env.write(t, func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), "SELECT COUNT(*) FROM workflow_events").Scan(&events)
	})
	if events != 0 {
		t.Fatalf("events = %d", events)
	}
	current := dataOf(t, env.do(t, "GET", "/api/mission/current", "", nil))
	if current["id"] != mission["id"] {
		t.Fatalf("current = %v", current)
	}

	resp := decodeBody(t, env.do(t, "POST", "/api/mission", `{"name":"Again","goal":"G","milestones":["a"]}`, nil))
	if resp["ok"] != false || resp["error"] != "mission-active" {
		t.Fatalf("second start = %v", resp)
	}
}

func TestMissionStartValidationOrder(t *testing.T) {
	env := newTestEnv(t, nil)
	utf16Long := strings.Repeat("x", 61)
	cases := []struct {
		body string
		key  string
	}{
		{`{"goal":"G","milestones":["a"]}`, "malformed name"},
		{`{"name":"M","milestones":["a"]}`, "malformed goal"},
		{`{"name":"M","goal":"G","autonomous":"yes","milestones":[]}`, "malformed autonomous"},
		{`{"name":"M","goal":"G","milestones":[]}`, "malformed milestone"},
		{`{"name":"M","goal":"G","milestones":["1"]}`, "malformed milestone"},
		{`{"name":"M","goal":"G","milestones":["Build","  build "]}`, "malformed milestone"},
		{`{"name":"M","goal":"G","milestones":["\uFEFFShip"]}`, "malformed milestone"},
		{`{"name":"M","goal":"G","milestones":["` + utf16Long + `"]}`, "malformed milestone"},
		{`{"name":"M","goal":"G","milestones":` + thirteenMilestones() + `}`, "too-many-milestones"},
		{`null`, "malformed name"},
	}
	for _, tc := range cases {
		resp := decodeBody(t, env.do(t, "POST", "/api/mission", tc.body, nil))
		if resp["ok"] != false || resp["error"] != tc.key {
			t.Fatalf("%s resp = %v", tc.body, resp)
		}
	}
}

func thirteenMilestones() string {
	items := make([]string, 13)
	for i := range items {
		items[i] = `"m` + string(rune('a'+i)) + `"`
	}
	return "[" + strings.Join(items, ",") + "]"
}

func TestMissionStatus(t *testing.T) {
	env := newTestEnv(t, nil)
	resp := decodeBody(t, env.do(t, "POST", "/api/mission/status", `{"status_line":"on track"}`, nil))
	if resp["ok"] != false || resp["error"] != "no-active-mission" {
		t.Fatalf("no active = %v", resp)
	}
	startTestMission(t, env, `{"name":"Mission","goal":"Goal","milestones":["Build"]}`)

	for _, body := range []string{`{"status_line":""}`, `{"status_line":"` + strings.Repeat("x", 281) + `"}`, `[]`, `null`} {
		resp := decodeBody(t, env.do(t, "POST", "/api/mission/status", body, nil))
		if resp["ok"] != false || resp["error"] != "malformed status" {
			t.Fatalf("%s resp = %v", body, resp)
		}
	}

	updated := dataOf(t, env.do(t, "POST", "/api/mission/status", `{"status_line":"on track"}`, nil))
	if updated["statusLine"] != "on track" {
		t.Fatalf("updated = %v", updated)
	}
	if got := mutationCount(t, env, "mission-status"); got != 1 {
		t.Fatalf("mission-status = %d", got)
	}
	if delivery := eventDelivery(t, env, "mission-status-updated"); delivery != "local" {
		t.Fatalf("delivery = %q", delivery)
	}
}

func TestMissionStatusDeliveryPending(t *testing.T) {
	env := newTestEnv(t, nil)
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"webhook":true}}`)
	if err := db.SetAfk(context.Background(), env.handle.Writer(), true, env.now); err != nil {
		t.Fatal(err)
	}
	if err := db.SetForwardTypes(context.Background(), env.handle.Writer(), []string{"mission-status-updated"}, env.now); err != nil {
		t.Fatal(err)
	}
	startTestMission(t, env, `{"name":"Mission","goal":"Goal","milestones":["Build"]}`)
	dataOf(t, env.do(t, "POST", "/api/mission/status", `{"status_line":"on track"}`, nil))
	if delivery := eventDelivery(t, env, "mission-status-updated"); delivery != "pending" {
		t.Fatalf("delivery = %q", delivery)
	}
}

func TestMissionMilestone(t *testing.T) {
	env := newTestEnv(t, nil)
	resp := decodeBody(t, env.do(t, "POST", "/api/mission/milestone", `{"milestone":"1","state":"done"}`, nil))
	if resp["error"] != "no-active-mission" {
		t.Fatalf("no active = %v", resp)
	}
	startTestMission(t, env, `{"name":"Mission","goal":"Goal","milestones":["Build","Ship"]}`)

	for _, body := range []string{`{"state":"done"}`, `{"milestone":"","state":"done"}`, `{"milestone":"1","state":"pending"}`, `{"milestone":"Nope","state":"done"}`, `{"milestone":"9","state":"done"}`} {
		resp := decodeBody(t, env.do(t, "POST", "/api/mission/milestone", body, nil))
		want := "unknown-milestone"
		if body == `{"milestone":"1","state":"pending"}` {
			want = "malformed state"
		}
		if resp["ok"] != false || resp["error"] != want {
			t.Fatalf("%s resp = %v", body, resp)
		}
	}

	updated := dataOf(t, env.do(t, "POST", "/api/mission/milestone", `{"milestone":"1","state":"done"}`, nil))
	milestones := updated["milestones"].([]any)
	if milestones[0].(map[string]any)["state"] != "done" || milestones[1].(map[string]any)["state"] != "pending" {
		t.Fatalf("by index = %v", updated)
	}
	updated = dataOf(t, env.do(t, "POST", "/api/mission/milestone", `{"milestone":"Ship","state":"in-progress"}`, nil))
	milestones = updated["milestones"].([]any)
	if milestones[1].(map[string]any)["state"] != "in-progress" {
		t.Fatalf("by title = %v", updated)
	}
	if got := mutationCount(t, env, "mission-milestone"); got != 2 {
		t.Fatalf("mission-milestone = %d", got)
	}
	if delivery := eventDelivery(t, env, "mission-status-updated"); delivery != "local" {
		t.Fatalf("delivery = %q", delivery)
	}
}

func TestMissionFinish(t *testing.T) {
	env := newTestEnv(t, nil)
	resp := decodeBody(t, env.do(t, "POST", "/api/mission/finish", `{"outcome":"done"}`, nil))
	if resp["error"] != "no-active-mission" {
		t.Fatalf("no active = %v", resp)
	}
	startTestMission(t, env, `{"name":"Mission","goal":"Goal","milestones":["Build"]}`)

	resp = decodeBody(t, env.do(t, "POST", "/api/mission/finish", `{"outcome":"bogus"}`, nil))
	if resp["ok"] != false || resp["error"] != "malformed outcome" {
		t.Fatalf("bad outcome = %v", resp)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/mission/finish", strings.Repeat("x", 257), nil))
	if resp["error"] != "request too large" {
		t.Fatalf("big body = %v", resp)
	}
	for _, body := range []string{`[]`, `null`, `{}`} {
		resp = decodeBody(t, env.do(t, "POST", "/api/mission/finish", body, nil))
		if resp["error"] != "malformed outcome" {
			t.Fatalf("%s body = %v", body, resp)
		}
	}

	finished := dataOf(t, env.do(t, "POST", "/api/mission/finish", `{"outcome":"done"}`, nil))
	if finished["state"] != "done" || finished["endedAt"] == nil {
		t.Fatalf("finished = %v", finished)
	}
	if got := mutationCount(t, env, "mission-finish"); got != 1 {
		t.Fatalf("mission-finish = %d", got)
	}
	if delivery := eventDelivery(t, env, "mission-finished"); delivery != "local" {
		t.Fatalf("delivery = %q", delivery)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/mission/finish", `{"outcome":"done"}`, nil))
	if resp["error"] != "no-active-mission" {
		t.Fatalf("repeat finish = %v", resp)
	}
}

func TestMissionCSRF(t *testing.T) {
	env := newTestEnv(t, nil)
	cases := []struct {
		target string
		body   string
	}{
		{"/api/mission", `{"name":"M","goal":"G","milestones":["a"]}`},
		{"/api/mission/status", `{"status_line":"x"}`},
		{"/api/mission/milestone", `{"milestone":"1","state":"done"}`},
		{"/api/mission/finish", `{"outcome":"done"}`},
	}
	for _, tc := range cases {
		resp := decodeBody(t, env.do(t, "POST", tc.target, tc.body, map[string]string{"Sec-Fetch-Site": "cross-site"}))
		if resp["ok"] != false || resp["error"] != "cross-site request blocked" {
			t.Fatalf("%s resp = %v", tc.target, resp)
		}
	}
}

func TestMissionCurrentNullWhenNone(t *testing.T) {
	env := newTestEnv(t, nil)
	var body map[string]any
	rec := env.do(t, "GET", "/api/mission/current", "", nil)
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if body["ok"] != true || body["data"] != nil {
		t.Fatalf("body = %v", body)
	}
}
