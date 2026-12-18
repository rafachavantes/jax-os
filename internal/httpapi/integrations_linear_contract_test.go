package httpapi

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
)

func requireLinearHTTP200(t *testing.T, rec *httptest.ResponseRecorder) {
	t.Helper()
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
}

func TestKanbanTeamReads(t *testing.T) {
	team := " " + strings.Repeat("é", 127) + " "
	if len(team) != 256 {
		t.Fatalf("valid team bytes = %d", len(team))
	}
	oversized := team + "x"
	if len(oversized) != 257 {
		t.Fatalf("invalid team bytes = %d", len(oversized))
	}
	routes := []struct {
		name      string
		path      string
		operation string
		wantData  any
	}{
		{"board", "/api/kanban/board", "Board(", map[string]any{"states": []any{}, "issues": []any{}}},
		{"labels", "/api/kanban/labels", "Labels(", []any{}},
		{"members", "/api/kanban/members", "Members(", []any{}},
	}
	const (
		failTeam  = "team-503"
		emptyTeam = "team-empty"
	)
	for _, route := range routes {
		t.Run(route.name, func(t *testing.T) {
			env, calls := newLinearHTTPEnv(t, func(t *testing.T, call linearHTTPCall) (int, string) {
				if !strings.Contains(call.Query, route.operation) {
					t.Errorf("unexpected query: %s", call.Query)
				}
				teamID, _ := call.Variables["teamId"].(string)
				switch teamID {
				case team:
					if route.name == "members" {
						return http.StatusOK, `{"data":{"team":{"members":{"nodes":[]}}}}`
					}
					return http.StatusOK, defaultLinearRespond(call.Query)
				case failTeam:
					return http.StatusServiceUnavailable, `{"errors":[{"message":"down"}]}`
				case emptyTeam:
					return http.StatusOK, `{"data":{"team":{}}}`
				}
				t.Errorf("unexpected teamId %q", teamID)
				return http.StatusInternalServerError, `{"errors":[{"message":"unexpected team"}]}`
			})

			rec := env.do(t, "GET", route.path, "", nil)
			requireLinearHTTP200(t, rec)
			body := decodeBody(t, rec)
			if body["ok"] != false || body["error"] != "disabled" {
				t.Fatalf("disabled %s = %v", route.name, body)
			}
			if got := atomic.LoadInt32(calls); got != 0 {
				t.Fatalf("disabled %s called upstream %d times", route.name, got)
			}

			enableLinear(t, env)

			rec = env.do(t, "GET", route.path, "", nil)
			requireLinearHTTP200(t, rec)
			body = decodeBody(t, rec)
			if body["ok"] != false || body["error"] != "missing team" {
				t.Fatalf("missing team %s = %v", route.name, body)
			}
			if got := atomic.LoadInt32(calls); got != 0 {
				t.Fatalf("missing team %s called upstream %d times", route.name, got)
			}

			rec = env.do(t, "GET", route.path+"?team="+url.QueryEscape(oversized), "", nil)
			requireLinearHTTP200(t, rec)
			body = decodeBody(t, rec)
			if body["ok"] != false || body["error"] != "invalid payload" {
				t.Fatalf("oversized team %s = %v", route.name, body)
			}
			if got := atomic.LoadInt32(calls); got != 0 {
				t.Fatalf("oversized team %s called upstream %d times", route.name, got)
			}

			before := atomic.LoadInt32(calls)
			target := route.path + "?team=" + url.QueryEscape(team) + "&team=" + url.QueryEscape("second-team")
			rec = env.do(t, "GET", target, "", nil)
			requireLinearHTTP200(t, rec)
			body = decodeBody(t, rec)
			if body["ok"] != true || !reflect.DeepEqual(body["data"], route.wantData) {
				t.Fatalf("valid %s = %v", route.name, body)
			}
			if got := atomic.LoadInt32(calls) - before; got != 1 {
				t.Fatalf("valid %s upstream calls = %d", route.name, got)
			}

			before = atomic.LoadInt32(calls)
			rec = env.do(t, "GET", route.path+"?team="+url.QueryEscape(failTeam), "", nil)
			requireLinearHTTP200(t, rec)
			body = decodeBody(t, rec)
			if body["ok"] != false || body["error"] != "linear responded 503" {
				t.Fatalf("upstream failure %s = %v", route.name, body)
			}
			if got := atomic.LoadInt32(calls) - before; got != 1 {
				t.Fatalf("upstream failure %s calls = %d", route.name, got)
			}

			before = atomic.LoadInt32(calls)
			rec = env.do(t, "GET", route.path+"?team="+url.QueryEscape(emptyTeam), "", nil)
			requireLinearHTTP200(t, rec)
			body = decodeBody(t, rec)
			wantErr := "unexpected " + route.name + " response"
			if body["ok"] != false || body["error"] != wantErr {
				t.Fatalf("empty team %s = %v", route.name, body)
			}
			if got := atomic.LoadInt32(calls) - before; got != 1 {
				t.Fatalf("empty team %s calls = %d", route.name, got)
			}
		})
	}
}

func TestKanbanWriteOutcomes(t *testing.T) {
	operations := []struct {
		name string
		kind string
		path string
		body string
	}{
		{"issueUpdate", "linear-priority", "/api/kanban/update", `{"issueId":"i","patch":{"priority":2}}`},
		{"commentCreate", "linear-comment", "/api/kanban/comment", `{"issueId":"i","body":"hi"}`},
	}
	outcomes := []struct {
		name        string
		payload     string
		wantOK      bool
		wantOutcome string
		boardCalls  int32
	}{
		{"success", `{"success":true}`, true, "done", 2},
		{"rejected", `{"success":false}`, false, "failed", 1},
		{"unconfirmed", `{}`, false, "abandoned", 1},
	}
	for _, operation := range operations {
		for _, outcome := range outcomes {
			t.Run(operation.name+"/"+outcome.name, func(t *testing.T) {
				var boardCalls, mutationCalls int32
				env, _ := newLinearHTTPEnv(t, func(t *testing.T, call linearHTTPCall) (int, string) {
					switch {
					case strings.Contains(call.Query, "Board("):
						atomic.AddInt32(&boardCalls, 1)
						return http.StatusOK, defaultLinearRespond(call.Query)
					case strings.Contains(call.Query, operation.name):
						atomic.AddInt32(&mutationCalls, 1)
						return http.StatusOK, fmt.Sprintf(`{"data":{%q:%s}}`, operation.name, outcome.payload)
					}
					t.Errorf("unexpected query: %s", call.Query)
					return http.StatusInternalServerError, `{"errors":[{"message":"unexpected query"}]}`
				})
				enableLinear(t, env)

				for i := 0; i < 2; i++ {
					rec := env.do(t, "GET", "/api/kanban/board?team=t", "", nil)
					requireLinearHTTP200(t, rec)
					if body := decodeBody(t, rec); body["ok"] != true {
						t.Fatalf("warm board %d = %v", i, body)
					}
				}
				if got := atomic.LoadInt32(&boardCalls); got != 1 {
					t.Fatalf("warm board upstream calls = %d", got)
				}

				rec := env.do(t, "POST", operation.path, operation.body, nil)
				requireLinearHTTP200(t, rec)
				body := decodeBody(t, rec)
				if got := atomic.LoadInt32(&mutationCalls); got != 1 {
					t.Fatalf("mutation upstream calls = %d", got)
				}
				var wantError any
				switch outcome.name {
				case "success":
					if want := map[string]any{"ok": true}; !reflect.DeepEqual(body, want) {
						t.Fatalf("success body = %v", body)
					}
				case "rejected":
					wantError = operation.name + " did not succeed"
					want := map[string]any{
						"ok": false, "code": "mutation-rejected", "effect": "not-applied",
						"audit": "recorded", "error": wantError,
					}
					if !reflect.DeepEqual(body, want) {
						t.Fatalf("rejected body = %v", body)
					}
				case "unconfirmed":
					wantError = "action outcome unconfirmed; check current state before retrying"
					want := map[string]any{
						"ok": false, "code": "mutation-unconfirmed", "effect": "unconfirmed",
						"audit": "recorded", "error": wantError,
					}
					if !reflect.DeepEqual(body, want) {
						t.Fatalf("unconfirmed body = %v", body)
					}
				}

				rows := mutationRows(t, env, operation.kind)
				if len(rows) != 1 {
					t.Fatalf("audit rows = %+v", rows)
				}
				row := rows[0]
				if row["issueId"] != "i" || row["ok"] != outcome.wantOK || row["outcome"] != outcome.wantOutcome {
					t.Fatalf("audit row = %v", row)
				}
				if row["error"] != wantError {
					t.Fatalf("audit error = %v, want %v", row["error"], wantError)
				}

				rec = env.do(t, "GET", "/api/kanban/board?team=t", "", nil)
				requireLinearHTTP200(t, rec)
				if body := decodeBody(t, rec); body["ok"] != true {
					t.Fatalf("reread board = %v", body)
				}
				if got := atomic.LoadInt32(&boardCalls); got != outcome.boardCalls {
					t.Fatalf("upstream board calls = %d, want %d", got, outcome.boardCalls)
				}
			})
		}
	}
}
