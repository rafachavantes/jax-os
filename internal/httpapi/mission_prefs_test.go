package httpapi

import (
	"strings"
	"testing"
)

func TestMissionSettings(t *testing.T) {
	env := newTestEnv(t, nil)
	get := dataOf(t, env.do(t, "GET", "/api/mission/settings", "", nil))
	if get["archiveAfterDays"] != float64(14) {
		t.Fatalf("default = %v", get)
	}

	post := dataOf(t, env.do(t, "POST", "/api/mission/settings", `{"archiveAfterDays":7}`, nil))
	if post["archiveAfterDays"] != float64(7) {
		t.Fatalf("post = %v", post)
	}
	if got := mutationCount(t, env, "mission-archive-after-days"); got != 1 {
		t.Fatalf("audit rows = %d", got)
	}

	for _, body := range []string{`{"archiveAfterDays":7.5}`, `{"archiveAfterDays":"7"}`, `{}`, `[]`} {
		resp := decodeBody(t, env.do(t, "POST", "/api/mission/settings", body, nil))
		if resp["ok"] != false || resp["error"] != "invalid payload" {
			t.Fatalf("%s resp = %v", body, resp)
		}
	}
	for _, days := range []string{"0", "31"} {
		resp := decodeBody(t, env.do(t, "POST", "/api/mission/settings", `{"archiveAfterDays":`+days+`}`, nil))
		if resp["ok"] != false || resp["error"] != "archive_after_days must be an integer 1-30" {
			t.Fatalf("days %s resp = %v", days, resp)
		}
	}
	big := `{"archiveAfterDays":7,"x":"` + strings.Repeat("x", 1024) + `"}`
	resp := decodeBody(t, env.do(t, "POST", "/api/mission/settings", big, nil))
	if resp["error"] != "request too large" {
		t.Fatalf("big resp = %v", resp)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/mission/settings", `{"archiveAfterDays":7}`, map[string]string{"Sec-Fetch-Site": "cross-site"}))
	if resp["error"] != "cross-site request blocked" {
		t.Fatalf("csrf resp = %v", resp)
	}
}

func TestMissionPrefs(t *testing.T) {
	env := newTestEnv(t, nil)
	data := dataOf(t, env.do(t, "POST", "/api/mission/prefs", `{"project":"jax-os","pinned":true}`, nil))
	if data["pinned"] != true || data["hiddenAt"] != nil {
		t.Fatalf("data = %v", data)
	}
	if len(data) != 2 {
		t.Fatalf("keys = %v", data)
	}
	if got := mutationCount(t, env, "mission-prefs"); got != 1 {
		t.Fatalf("audit rows = %d", got)
	}

	invalid := []string{
		`{"project":"../bad","pinned":true}`,
		`{"project":"jax-os"}`,
		`{"project":"jax-os","pinned":"yes"}`,
		`{"project":"jax-os","hidden":1}`,
		`{"pinned":true}`,
	}
	for _, body := range invalid {
		resp := decodeBody(t, env.do(t, "POST", "/api/mission/prefs", body, nil))
		if resp["ok"] != false || resp["error"] != "invalid payload" {
			t.Fatalf("%s resp = %v", body, resp)
		}
	}
	resp := decodeBody(t, env.do(t, "POST", "/api/mission/prefs", `{"project":"jax-os","pinned":true}`, map[string]string{"Sec-Fetch-Site": "same-site"}))
	if resp["error"] != "cross-site request blocked" {
		t.Fatalf("csrf resp = %v", resp)
	}
}

func TestCockpitPrefs(t *testing.T) {
	env := newTestEnv(t, nil)
	defaults := dataOf(t, env.do(t, "GET", "/api/mission/cockpit-prefs", "", nil))
	if defaults["revision"] != float64(1) || defaults["layout"] != nil || defaults["prScope"] != "mine" {
		t.Fatalf("defaults = %v", defaults)
	}

	saveBody := `{"action":"layout-save","expectedRevision":1,"projects":[{"project":"a","width":"third"}]}`
	rec := env.do(t, "POST", "/api/mission/cockpit-prefs", saveBody, nil)
	if !strings.Contains(rec.Body.String(), `"conflict":false`) {
		t.Fatalf("conflict must be literally present: %s", rec.Body.String())
	}
	saved := dataOf(t, rec)
	snapshot := saved["snapshot"].(map[string]any)
	if saved["conflict"] != false || snapshot["revision"] != float64(2) {
		t.Fatalf("saved = %v", saved)
	}
	mutationsBefore := mutationCount(t, env, "cockpit-layout-save")

	stale := dataOf(t, env.do(t, "POST", "/api/mission/cockpit-prefs", saveBody, nil))
	if stale["conflict"] != true || stale["snapshot"].(map[string]any)["revision"] != float64(2) {
		t.Fatalf("stale = %v", stale)
	}
	if got := mutationCount(t, env, "cockpit-layout-save"); got != mutationsBefore {
		t.Fatalf("stale save wrote mutations")
	}

	for _, body := range []string{
		`{"action":"layout-save","expectedRevision":2,"projects":[{"project":"a","width":"third"}],"extra":1}`,
		`{"action":"layout-save","expectedRevision":2,"projects":[{"project":"a","width":"third","extra":1}]}`,
		`{"action":"layout-save","expectedRevision":-1,"projects":[]}`,
	} {
		resp := decodeBody(t, env.do(t, "POST", "/api/mission/cockpit-prefs", body, nil))
		if resp["ok"] != false || resp["error"] != "invalid payload" {
			t.Fatalf("%s resp = %v", body, resp)
		}
	}

	reset := dataOf(t, env.do(t, "POST", "/api/mission/cockpit-prefs", `{"action":"layout-reset","expectedRevision":2}`, nil))
	if reset["conflict"] != false || reset["snapshot"].(map[string]any)["revision"] != float64(3) {
		t.Fatalf("reset = %v", reset)
	}
	staleReset := dataOf(t, env.do(t, "POST", "/api/mission/cockpit-prefs", `{"action":"layout-reset","expectedRevision":1}`, nil))
	if staleReset["conflict"] != true {
		t.Fatalf("stale reset = %v", staleReset)
	}

	scope := dataOf(t, env.do(t, "POST", "/api/mission/cockpit-prefs", `{"action":"pr-scope","scope":"all"}`, nil))
	if scope["prScope"] != "all" || scope["revision"] != float64(3) || scope["conflict"] != nil {
		t.Fatalf("scope = %v", scope)
	}
	resp := decodeBody(t, env.do(t, "POST", "/api/mission/cockpit-prefs", `{"action":"pr-scope","scope":"bogus"}`, nil))
	if resp["error"] != "invalid payload" {
		t.Fatalf("bad scope = %v", resp)
	}

	big := `{"action":"layout-save","expectedRevision":3,"projects":[]} ` + strings.Repeat("x", cockpitWriteCap)
	resp = decodeBody(t, env.do(t, "POST", "/api/mission/cockpit-prefs", big, nil))
	if resp["error"] != "request too large" {
		t.Fatalf("big resp = %v", resp)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/mission/cockpit-prefs", `{"action":"pr-scope","scope":"all"}`, map[string]string{"Sec-Fetch-Site": "cross-site"}))
	if resp["error"] != "cross-site request blocked" {
		t.Fatalf("csrf resp = %v", resp)
	}
}

func TestWorkflowAfk(t *testing.T) {
	env := newTestEnv(t, nil)
	defaults := dataOf(t, env.do(t, "GET", "/api/workflow/afk", "", nil))
	if defaults["enabled"] != false {
		t.Fatalf("defaults = %v", defaults)
	}
	types := defaults["forwardTypes"].([]any)
	if len(types) != 3 || types[0] != "question" || types[1] != "attention-needed" || types[2] != "mission-finished" {
		t.Fatalf("forwardTypes = %v", types)
	}

	resp := decodeBody(t, env.do(t, "POST", "/api/workflow/afk", `{}`, nil))
	if resp["ok"] != false || resp["error"] != "enabled or forwardTypes required" {
		t.Fatalf("empty resp = %v", resp)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/afk", `{"enabled":"yes"}`, nil))
	if resp["ok"] != false || resp["error"] != "enabled must be a boolean" {
		t.Fatalf("enabled resp = %v", resp)
	}

	for _, body := range []string{
		`{"enabled":true,"forwardTypes":["question","question"]}`,
		`{"enabled":true,"forwardTypes":["bogus"]}`,
		`{"forwardTypes":[1]}`,
		`{"forwardTypes":"question"}`,
	} {
		resp := decodeBody(t, env.do(t, "POST", "/api/workflow/afk", body, nil))
		if resp["ok"] != false || resp["error"] != "forwardTypes must be an array of forwardable event types with no duplicates" {
			t.Fatalf("%s resp = %v", body, resp)
		}
	}
	state := dataOf(t, env.do(t, "GET", "/api/workflow/afk", "", nil))
	if state["enabled"] != false {
		t.Fatalf("enabled must not partially commit: %v", state)
	}
	if got := mutationCount(t, env, "workflow-afk-toggle"); got != 0 {
		t.Fatalf("afk mutations = %d", got)
	}
	if got := mutationCount(t, env, "workflow-forward-types"); got != 0 {
		t.Fatalf("forward mutations = %d", got)
	}

	updated := dataOf(t, env.do(t, "POST", "/api/workflow/afk", `{"enabled":true,"forwardTypes":["question","run-finished"]}`, nil))
	if updated["enabled"] != true {
		t.Fatalf("updated = %v", updated)
	}
	updatedTypes := updated["forwardTypes"].([]any)
	if len(updatedTypes) != 2 || updatedTypes[0] != "question" || updatedTypes[1] != "run-finished" {
		t.Fatalf("updated types = %v", updatedTypes)
	}
	if got := mutationCount(t, env, "workflow-afk-toggle"); got != 1 {
		t.Fatalf("afk mutations = %d", got)
	}
	if got := mutationCount(t, env, "workflow-forward-types"); got != 1 {
		t.Fatalf("forward mutations = %d", got)
	}

	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/afk", `{"enabled":false}`, map[string]string{"Sec-Fetch-Site": "cross-site"}))
	if resp["error"] != "cross-site request blocked" {
		t.Fatalf("csrf resp = %v", resp)
	}
}
