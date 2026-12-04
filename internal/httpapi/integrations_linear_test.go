package httpapi

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/rafachavantes/jax-os/internal/integrations"
)

type linearHTTPCall struct {
	Query     string         `json:"query"`
	Variables map[string]any `json:"variables"`
}

func defaultLinearRespond(query string) string {
	switch {
	case strings.Contains(query, "teams"):
		return `{"data":{"teams":{"nodes":[{"id":"t","key":"K","name":"N"}]}}}`
	case strings.Contains(query, "Board("):
		return `{"data":{"team":{"states":{"nodes":[]},"issues":{"nodes":[]}}}}`
	case strings.Contains(query, "IssueDetail"):
		return `{"data":{"issue":{"id":"i","identifier":"ENG-1","title":"T","priority":1,"url":"u",
			"createdAt":"c","updatedAt":"u","state":{"id":"s"},
			"team":{"id":"t","states":{"nodes":[{"id":"s","name":"S","color":"#1","position":1,"type":"unstarted"}]}},
			"labels":{"nodes":[]},
			"children":{"nodes":[],"pageInfo":{"hasNextPage":false,"endCursor":null}},
			"comments":{"nodes":[],"pageInfo":{"hasNextPage":false,"endCursor":null}}}}}`
	case strings.Contains(query, "Members"):
		return `{"data":{"team":{"members":{"nodes":[{"id":"m","displayName":"M"}]}}}}`
	case strings.Contains(query, "Labels"):
		return `{"data":{"team":{"labels":{"nodes":[]}}}}`
	case strings.Contains(query, "issues(first: 250"):
		return `{"data":{"issues":{"nodes":[{"project":{"name":"P"}}]}}}`
	case strings.Contains(query, "commentCreate"):
		return `{"data":{"commentCreate":{"success":true}}}`
	case strings.Contains(query, "issueUpdate"):
		return `{"data":{"issueUpdate":{"success":true}}}`
	case strings.Contains(query, "issueCreate"):
		return `{"data":{"issueCreate":{"success":true,"issue":{"id":"new-id","identifier":"ENG-9"}}}}`
	}
	return `{"errors":[{"message":"unexpected query"}]}`
}

func newLinearHTTPEnv(t *testing.T, respond func(t *testing.T, call linearHTTPCall) (int, string)) (*testEnv, *int32) {
	t.Helper()
	var calls int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&calls, 1)
		var call linearHTTPCall
		if err := json.NewDecoder(r.Body).Decode(&call); err != nil {
			t.Errorf("decode call: %v", err)
		}
		status, body := http.StatusOK, ""
		if respond != nil {
			status, body = respond(t, call)
		} else {
			body = defaultLinearRespond(call.Query)
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	client := integrations.NewLinearClient(srv.Client(), func() string { return "raw-key" })
	client.Endpoint = srv.URL
	env := newTestEnv(t, func(opts *Options) { opts.LinearClient = client })
	return env, &calls
}

func enableLinear(t *testing.T, env *testEnv) {
	t.Helper()
	writeSettingsFile(t, env.jaxosHome, `{"integrations":{"linear":true}}`)
}

func TestKanbanRoutesDisabledGateFirst(t *testing.T) {
	env, calls := newLinearHTTPEnv(t, nil)
	routes := []struct {
		method string
		path   string
		body   string
	}{
		{"GET", "/api/kanban/teams", ""},
		{"GET", "/api/kanban/board", ""},
		{"GET", "/api/kanban/issue", ""},
		{"GET", "/api/kanban/labels", ""},
		{"GET", "/api/kanban/members", ""},
		{"GET", "/api/kanban/project-counts", ""},
		{"POST", "/api/kanban/comment", "{}"},
		{"POST", "/api/kanban/create", "{}"},
		{"POST", "/api/kanban/move", "{}"},
		{"POST", "/api/kanban/update", "{}"},
	}
	for _, route := range routes {
		body := decodeBody(t, env.do(t, route.method, route.path, route.body, map[string]string{"Sec-Fetch-Site": "cross-site"}))
		if body["ok"] != false || body["error"] != "disabled" {
			t.Fatalf("%s %s = %v", route.method, route.path, body)
		}
	}
	if got := atomic.LoadInt32(calls); got != 0 {
		t.Fatalf("disabled routes called upstream %d times", got)
	}
}

func TestKanbanMissingAndOversizedParams(t *testing.T) {
	env, _ := newLinearHTTPEnv(t, nil)
	enableLinear(t, env)
	for _, path := range []string{"/api/kanban/board", "/api/kanban/labels", "/api/kanban/members"} {
		body := decodeBody(t, env.do(t, "GET", path, "", nil))
		if body["error"] != "missing team" {
			t.Fatalf("%s = %v", path, body)
		}
	}
	if body := decodeBody(t, env.do(t, "GET", "/api/kanban/issue", "", nil)); body["error"] != "missing id" {
		t.Fatalf("issue = %v", body)
	}
	long := strings.Repeat("x", 257)
	if body := decodeBody(t, env.do(t, "GET", "/api/kanban/board?team="+long, "", nil)); body["error"] != "invalid payload" {
		t.Fatalf("team bound = %v", body)
	}
	if body := decodeBody(t, env.do(t, "GET", "/api/kanban/issue?id="+long, "", nil)); body["error"] != "invalid payload" {
		t.Fatalf("id bound = %v", body)
	}
}

func TestKanbanIssueNotFoundCode(t *testing.T) {
	env, _ := newLinearHTTPEnv(t, func(t *testing.T, call linearHTTPCall) (int, string) {
		return 200, `{"data":{"issue":null}}`
	})
	enableLinear(t, env)
	body := decodeBody(t, env.do(t, "GET", "/api/kanban/issue?id=missing", "", nil))
	if body["ok"] != false || body["error"] != "issue-not-found" || body["code"] != "issue-not-found" {
		t.Fatalf("body = %v", body)
	}
}

func TestKanbanPostRoutesCSRF(t *testing.T) {
	env, calls := newLinearHTTPEnv(t, nil)
	enableLinear(t, env)
	for _, path := range []string{"/api/kanban/comment", "/api/kanban/create", "/api/kanban/move", "/api/kanban/update"} {
		body := decodeBody(t, env.do(t, "POST", path, `{"issueId":"i","stateId":"s"}`, map[string]string{"Sec-Fetch-Site": "cross-site"}))
		if body["error"] != "cross-site request blocked" {
			t.Fatalf("%s = %v", path, body)
		}
	}
	if got := atomic.LoadInt32(calls); got != 0 {
		t.Fatalf("blocked posts called upstream %d times", got)
	}
}

func TestKanbanCommentValidation(t *testing.T) {
	env, _ := newLinearHTTPEnv(t, nil)
	enableLinear(t, env)
	cases := []string{
		`{}`,
		`{"issueId":"i"}`,
		`{"issueId":"i","body":""}`,
		`{"issueId":"i","body":"   "}`,
		`{"issueId":"","body":"hi"}`,
		`{"issueId":"` + strings.Repeat("x", 257) + `","body":"hi"}`,
		`{"issueId":"i","body":"` + strings.Repeat("a", linearCommentCap+1) + `"}`,
	}
	for _, raw := range cases {
		body := decodeBody(t, env.do(t, "POST", "/api/kanban/comment", raw, nil))
		if body["ok"] != false || body["error"] != "invalid payload" {
			t.Fatalf("payload %.40q = %v", raw, body)
		}
	}
	body := decodeBody(t, env.do(t, "POST", "/api/kanban/comment", `{"issueId":"i","body":"hi"}`, nil))
	if body["ok"] != true {
		t.Fatalf("valid comment = %v", body)
	}
}

func TestKanbanCreateValidation(t *testing.T) {
	env, _ := newLinearHTTPEnv(t, nil)
	enableLinear(t, env)
	invalid := []string{
		`{}`,
		`{"teamId":"t"}`,
		`{"teamId":"t","title":""}`,
		`{"teamId":"t","title":"` + strings.Repeat("x", 256) + `"}`,
		`{"teamId":"t","title":"T","description":null}`,
		`{"teamId":"t","title":"T","stateId":null}`,
		`{"teamId":"t","title":"T","priority":-1}`,
		`{"teamId":"t","title":"T","priority":5}`,
		`{"teamId":"t","title":"T","priority":1.5}`,
		`{"teamId":"t","title":"T","priority":"2"}`,
		`{"teamId":"t","title":"T","labelIds":null}`,
		`{"teamId":"t","title":"T","labelIds":[1]}`,
		`{"teamId":"t","title":"T","labelIds":["` + strings.Repeat("x", 257) + `"]}`,
	}
	tooMany := make([]string, 0, 101)
	for i := 0; i < 101; i++ {
		tooMany = append(tooMany, `"l"`)
	}
	invalid = append(invalid, `{"teamId":"t","title":"T","labelIds":[`+strings.Join(tooMany, ",")+`]}`)
	for _, raw := range invalid {
		body := decodeBody(t, env.do(t, "POST", "/api/kanban/create", raw, nil))
		if body["ok"] != false || body["error"] != "invalid payload" {
			t.Fatalf("payload %.60q = %v", raw, body)
		}
	}

	valid := []string{
		`{"teamId":"t","title":"` + strings.Repeat("x", 255) + `"}`,
		`{"teamId":"t","title":"T","description":""}`,
		`{"teamId":"t","title":"T","projectId":null,"assigneeId":null}`,
		`{"teamId":"t","title":"T","priority":0}`,
		`{"teamId":"t","title":"T","priority":4}`,
		`{"teamId":"t","title":"T","labelIds":[]}`,
	}
	hundred := make([]string, 0, 100)
	for i := 0; i < 100; i++ {
		hundred = append(hundred, `"l"`)
	}
	valid = append(valid, `{"teamId":"t","title":"T","labelIds":[`+strings.Join(hundred, ",")+`]}`)
	for _, raw := range valid {
		body := decodeBody(t, env.do(t, "POST", "/api/kanban/create", raw, nil))
		if body["ok"] != true || body["id"] != "new-id" || body["identifier"] != "ENG-9" {
			t.Fatalf("payload %.60q = %v", raw, body)
		}
	}
}

func TestKanbanCreateForwardsInputVariables(t *testing.T) {
	var captured []map[string]any
	env, _ := newLinearHTTPEnv(t, func(t *testing.T, call linearHTTPCall) (int, string) {
		if !strings.Contains(call.Query, "issueCreate") {
			t.Errorf("unexpected query: %s", call.Query)
			return http.StatusInternalServerError, `{"errors":[{"message":"unexpected query"}]}`
		}
		if len(call.Variables) != 1 {
			t.Errorf("variables = %#v", call.Variables)
			return http.StatusInternalServerError, `{"errors":[{"message":"unexpected variables"}]}`
		}
		input, ok := call.Variables["input"].(map[string]any)
		if !ok {
			t.Errorf("variables.input = %#v", call.Variables["input"])
			return http.StatusInternalServerError, `{"errors":[{"message":"missing input"}]}`
		}
		captured = append(captured, input)
		return http.StatusOK, defaultLinearRespond(call.Query)
	})
	enableLinear(t, env)

	cases := []struct {
		name string
		body string
		want map[string]any
	}{
		{
			name: "required fields only",
			body: `{"teamId":"team-1","title":"Ship it"}`,
			want: map[string]any{
				"teamId": "team-1",
				"title":  "Ship it",
			},
		},
		{
			name: "required optional and explicit null fields",
			body: `{"teamId":"team-1","title":"Full issue","description":"Details","projectId":null,"stateId":"state-1","priority":2,"assigneeId":null,"labelIds":["lbl-1","lbl-2"]}`,
			want: map[string]any{
				"teamId":      "team-1",
				"title":       "Full issue",
				"description": "Details",
				"projectId":   nil,
				"stateId":     "state-1",
				"priority":    float64(2),
				"assigneeId":  nil,
				"labelIds":    []any{"lbl-1", "lbl-2"},
			},
		},
		{
			name: "non-null projectId and assigneeId",
			body: `{"teamId":"team-2","title":"Assigned","projectId":"proj-1","assigneeId":"user-1"}`,
			want: map[string]any{
				"teamId":     "team-2",
				"title":      "Assigned",
				"projectId":  "proj-1",
				"assigneeId": "user-1",
			},
		},
	}

	for i, tc := range cases {
		body := decodeBody(t, env.do(t, "POST", "/api/kanban/create", tc.body, nil))
		if body["ok"] != true || body["id"] != "new-id" || body["identifier"] != "ENG-9" {
			t.Fatalf("%s: response = %v", tc.name, body)
		}
		if len(captured) != i+1 {
			t.Fatalf("%s: captured %d calls, want %d", tc.name, len(captured), i+1)
		}
		if !reflect.DeepEqual(captured[i], tc.want) {
			t.Fatalf("%s: variables.input = %#v, want %#v", tc.name, captured[i], tc.want)
		}
	}
}

func TestKanbanMoveValidation(t *testing.T) {
	env, _ := newLinearHTTPEnv(t, nil)
	enableLinear(t, env)
	for _, raw := range []string{`{}`, `{"issueId":"i"}`, `{"issueId":"i","stateId":null}`, `{"issueId":"i","stateId":""}`} {
		body := decodeBody(t, env.do(t, "POST", "/api/kanban/move", raw, nil))
		if body["ok"] != false || body["error"] != "invalid payload" {
			t.Fatalf("payload %q = %v", raw, body)
		}
	}
	body := decodeBody(t, env.do(t, "POST", "/api/kanban/move", `{"issueId":"i","stateId":"s"}`, nil))
	if body["ok"] != true {
		t.Fatalf("valid move = %v", body)
	}
}

func TestKanbanUpdateValidation(t *testing.T) {
	env, _ := newLinearHTTPEnv(t, nil)
	enableLinear(t, env)
	patchError := []string{
		`{"issueId":"i","patch":{}}`,
		`{"issueId":"i","patch":{"priority":1,"title":"T"}}`,
		`{"issueId":"i","patch":{"nope":1}}`,
	}
	for _, raw := range patchError {
		body := decodeBody(t, env.do(t, "POST", "/api/kanban/update", raw, nil))
		if body["error"] != "patch must set exactly one allowed field" {
			t.Fatalf("payload %q = %v", raw, body)
		}
	}
	for _, raw := range []string{`{}`, `{"issueId":"i"}`, `{"issueId":"i","patch":null}`, `{"issueId":"i","patch":[]}`} {
		body := decodeBody(t, env.do(t, "POST", "/api/kanban/update", raw, nil))
		if body["error"] != "invalid payload" {
			t.Fatalf("payload %q = %v", raw, body)
		}
	}
	invalid := []string{
		`{"issueId":"i","patch":{"priority":-1}}`,
		`{"issueId":"i","patch":{"priority":5}}`,
		`{"issueId":"i","patch":{"priority":"1"}}`,
		`{"issueId":"i","patch":{"assigneeId":"` + strings.Repeat("x", 257) + `"}}`,
		`{"issueId":"i","patch":{"title":"` + strings.Repeat("x", 256) + `"}}`,
		`{"issueId":"i","patch":{"description":null}}`,
		`{"issueId":"i","patch":{"labelIds":null}}`,
	}
	for _, raw := range invalid {
		body := decodeBody(t, env.do(t, "POST", "/api/kanban/update", raw, nil))
		if body["ok"] != false || body["error"] != "invalid payload" {
			t.Fatalf("payload %.60q = %v", raw, body)
		}
	}
	valid := []string{
		`{"issueId":"i","patch":{"priority":0}}`,
		`{"issueId":"i","patch":{"priority":4}}`,
		`{"issueId":"i","patch":{"assigneeId":null}}`,
		`{"issueId":"i","patch":{"title":"` + strings.Repeat("x", 255) + `"}}`,
		`{"issueId":"i","patch":{"description":""}}`,
		`{"issueId":"i","patch":{"labelIds":[]}}`,
	}
	for _, raw := range valid {
		body := decodeBody(t, env.do(t, "POST", "/api/kanban/update", raw, nil))
		if body["ok"] != true {
			t.Fatalf("payload %.60q = %v", raw, body)
		}
	}
}

func TestKanbanBodyCaps(t *testing.T) {
	env, _ := newLinearHTTPEnv(t, nil)
	enableLinear(t, env)
	huge := `{"issueId":"i","stateId":"s","pad":"` + strings.Repeat("x", smallJSONCap) + `"}`
	body := decodeBody(t, env.do(t, "POST", "/api/kanban/move", huge, nil))
	if body["error"] != "request too large" {
		t.Fatalf("move cap = %v", body)
	}
	huge = `{"issueId":"i","body":"hi","pad":"` + strings.Repeat("x", linearCommentJSONCap) + `"}`
	body = decodeBody(t, env.do(t, "POST", "/api/kanban/comment", huge, nil))
	if body["error"] != "request too large" {
		t.Fatalf("comment cap = %v", body)
	}
}

func TestKanbanAuditRowsAndCacheClear(t *testing.T) {
	var boardCalls int32
	env, _ := newLinearHTTPEnv(t, func(t *testing.T, call linearHTTPCall) (int, string) {
		if strings.Contains(call.Query, "Board(") {
			atomic.AddInt32(&boardCalls, 1)
		}
		return 200, defaultLinearRespond(call.Query)
	})
	enableLinear(t, env)

	if body := decodeBody(t, env.do(t, "GET", "/api/kanban/board?team=t", "", nil)); body["ok"] != true {
		t.Fatalf("board = %v", body)
	}
	if body := decodeBody(t, env.do(t, "GET", "/api/kanban/board?team=t", "", nil)); body["ok"] != true {
		t.Fatalf("board = %v", body)
	}
	if got := atomic.LoadInt32(&boardCalls); got != 1 {
		t.Fatalf("board cache calls = %d", got)
	}

	if body := decodeBody(t, env.do(t, "POST", "/api/kanban/move", `{"issueId":"i","stateId":"s"}`, nil)); body["ok"] != true {
		t.Fatalf("move = %v", body)
	}
	rows := mutationRows(t, env, "linear-move")
	if len(rows) != 1 || rows[0]["ok"] != true {
		t.Fatalf("audit rows = %+v", rows)
	}
	if rows[0]["issueId"] != "i" || rows[0]["stateId"] != "s" || rows[0]["outcome"] != "done" {
		t.Fatalf("payload = %v", rows[0])
	}

	if body := decodeBody(t, env.do(t, "GET", "/api/kanban/board?team=t", "", nil)); body["ok"] != true {
		t.Fatalf("board = %v", body)
	}
	if got := atomic.LoadInt32(&boardCalls); got != 2 {
		t.Fatalf("mutation must clear the cache: %d", got)
	}

	longBody := strings.Repeat("a", 250)
	if body := decodeBody(t, env.do(t, "POST", "/api/kanban/comment", `{"issueId":"i","body":"`+longBody+`"}`, nil)); body["ok"] != true {
		t.Fatalf("comment = %v", body)
	}
	rows = mutationRows(t, env, "linear-comment")
	if len(rows) != 1 {
		t.Fatalf("comment rows = %+v", rows)
	}
	preview := rows[0]["preview"].(string)
	if preview != strings.Repeat("a", 200)+"…" {
		t.Fatalf("preview = %q", preview)
	}

	if body := decodeBody(t, env.do(t, "POST", "/api/kanban/create", `{"teamId":"t","title":"T"}`, nil)); body["ok"] != true {
		t.Fatalf("create = %v", body)
	}
	rows = mutationRows(t, env, "linear-issue-create")
	if len(rows) != 1 {
		t.Fatalf("create rows = %+v", rows)
	}

	if body := decodeBody(t, env.do(t, "POST", "/api/kanban/update", `{"issueId":"i","patch":{"priority":2}}`, nil)); body["ok"] != true {
		t.Fatalf("update = %v", body)
	}
	rows = mutationRows(t, env, "linear-priority")
	if len(rows) != 1 {
		t.Fatalf("update rows = %+v", rows)
	}
}

func TestKanbanMutationFailureMapping(t *testing.T) {
	env, _ := newLinearHTTPEnv(t, func(t *testing.T, call linearHTTPCall) (int, string) {
		if strings.Contains(call.Query, "commentCreate") {
			return 200, `{"data":{"commentCreate":{"success":false}}}`
		}
		return 200, defaultLinearRespond(call.Query)
	})
	enableLinear(t, env)
	body := decodeBody(t, env.do(t, "POST", "/api/kanban/comment", `{"issueId":"i","body":"hi"}`, nil))
	if body["ok"] != false || body["code"] != "mutation-rejected" || body["effect"] != "not-applied" ||
		body["audit"] != "recorded" || body["error"] != "commentCreate did not succeed" {
		t.Fatalf("body = %v", body)
	}
	rows := mutationRows(t, env, "linear-comment")
	if len(rows) != 1 || rows[0]["ok"] != false {
		t.Fatalf("rows = %+v", rows)
	}
}

func TestKanbanMissingAPIKeyIsRejected(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.LinearClient = integrations.NewLinearClient(nil, func() string { return "" })
	})
	enableLinear(t, env)
	body := decodeBody(t, env.do(t, "POST", "/api/kanban/move", `{"issueId":"i","stateId":"s"}`, nil))
	if body["ok"] != false || body["code"] != "mutation-rejected" || body["error"] != "LINEAR_API_KEY not configured" {
		t.Fatalf("body = %v", body)
	}
}
