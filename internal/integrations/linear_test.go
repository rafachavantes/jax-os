package integrations

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

type linearCall struct {
	Query     string         `json:"query"`
	Variables map[string]any `json:"variables"`
}

func linearServer(t *testing.T, respond func(t *testing.T, call linearCall) (int, string)) (*LinearClient, *int32) {
	t.Helper()
	var calls int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&calls, 1)
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read body: %v", err)
			return
		}
		var call linearCall
		if err := json.Unmarshal(raw, &call); err != nil {
			t.Errorf("decode body: %v", err)
			return
		}
		status, body := respond(t, call)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	client := NewLinearClient(srv.Client(), func() string { return "raw-key" })
	client.Endpoint = srv.URL
	return client, &calls
}

func TestLinearRawAuthorizationAndTeams(t *testing.T) {
	var authHeader, contentType string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		authHeader = r.Header.Get("Authorization")
		contentType = r.Header.Get("Content-Type")
		_, _ = w.Write([]byte(`{"data":{"teams":{"nodes":[{"id":"t1","key":"ENG","name":"Engineering"}]}}}`))
	}))
	t.Cleanup(srv.Close)
	client := NewLinearClient(srv.Client(), func() string { return "raw-key" })
	client.Endpoint = srv.URL

	teams, err := client.GetTeams(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if authHeader != "raw-key" {
		t.Fatalf("Authorization = %q", authHeader)
	}
	if !strings.HasPrefix(contentType, "application/json") {
		t.Fatalf("Content-Type = %q", contentType)
	}
	if len(teams) != 1 || teams[0] != (LinearTeam{ID: "t1", Key: "ENG", Name: "Engineering"}) {
		t.Fatalf("teams = %+v", teams)
	}
}

func TestLinearCacheHitAndMutationClear(t *testing.T) {
	client, calls := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		switch {
		case strings.Contains(call.Query, "teams"):
			return 200, `{"data":{"teams":{"nodes":[]}}}`
		case strings.Contains(call.Query, "commentCreate"):
			return 200, `{"data":{"commentCreate":{"success":true}}}`
		}
		return 500, `{"errors":[{"message":"unexpected query"}]}`
	})
	ctx := context.Background()
	if _, err := client.GetTeams(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := client.GetTeams(ctx); err != nil {
		t.Fatal(err)
	}
	if got := atomic.LoadInt32(calls); got != 1 {
		t.Fatalf("teams cache calls = %d", got)
	}
	if err := client.CreateComment(ctx, "i1", "hi"); err != nil {
		t.Fatal(err)
	}
	if _, err := client.GetTeams(ctx); err != nil {
		t.Fatal(err)
	}
	if got := atomic.LoadInt32(calls); got != 3 {
		t.Fatalf("calls after mutation = %d", got)
	}
	if err := client.CreateComment(ctx, "i1", "again"); err != nil {
		t.Fatal(err)
	}
	if got := atomic.LoadInt32(calls); got != 4 {
		t.Fatalf("mutations must never cache: %d", got)
	}
}

func TestLinearBoardFilteringAndRanking(t *testing.T) {
	client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		if !strings.Contains(call.Query, "Board(") {
			return 500, `{"errors":[{"message":"unexpected query"}]}`
		}
		return 200, `{"data":{"team":{
			"states":{"nodes":[
				{"id":"review","name":"In Review","color":"#1","position":1002,"type":"started"},
				{"id":"done","name":"Done","color":"#2","position":3,"type":"completed"},
				{"id":"canceled","name":"Canceled","color":"#3","position":0,"type":"canceled"},
				{"id":"triage","name":"Triage","color":"#4","position":0,"type":"triage"},
				{"id":"dup","name":"Duplicate","color":"#5","position":0,"type":"duplicate"},
				{"id":"backlog","name":"Backlog","color":"#6","position":1,"type":"backlog"},
				{"id":"todo","name":"Todo","color":"#7","position":5,"type":"unstarted"}
			]},
			"issues":{"nodes":[
				{"id":"i1","identifier":"ENG-1","title":"One","priority":2,"url":"u1","createdAt":"c1","updatedAt":"u1",
				 "state":{"id":"review"},"project":{"id":"p1","name":"Proj"},"assignee":{"id":"a1","displayName":"Ada"},
				 "labels":{"nodes":[{"id":"l1","name":"bug","color":"#f00"}]},
				 "children":{"nodes":[{"state":{"type":"completed"}},{"state":{"type":"started"}}]}},
				{"id":"i2","identifier":"ENG-2","title":"Two","priority":null,"url":"u2","createdAt":"c2","updatedAt":"u2",
				 "state":{"id":"todo"},"children":{"nodes":[]}}
			]}
		}}}`
	})
	board, err := client.GetBoard(context.Background(), "team-1")
	if err != nil {
		t.Fatal(err)
	}
	gotStates := make([]string, 0, len(board.States))
	for _, s := range board.States {
		gotStates = append(gotStates, s.ID)
	}
	want := []string{"backlog", "todo", "review", "done"}
	if strings.Join(gotStates, ",") != strings.Join(want, ",") {
		t.Fatalf("states = %v", gotStates)
	}
	if len(board.Issues) != 2 {
		t.Fatalf("issues = %+v", board.Issues)
	}
	first := board.Issues[0]
	if first.Project == nil || *first.Project != "Proj" || first.Assignee == nil || *first.Assignee != "Ada" {
		t.Fatalf("issue mapping = %+v", first)
	}
	if first.SubIssue == nil || *first.SubIssue != (SubIssueCount{Total: 2, Done: 1}) {
		t.Fatalf("subIssue = %+v", first.SubIssue)
	}
	if len(first.Labels) != 1 || first.Labels[0].Name != "bug" {
		t.Fatalf("labels = %+v", first.Labels)
	}
	second := board.Issues[1]
	if second.SubIssue != nil || second.Project != nil || second.Assignee != nil {
		t.Fatalf("childless issue = %+v", second)
	}
	raw, err := json.Marshal(second)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"labels":[]`) {
		t.Fatalf("labels must serialize as []: %s", raw)
	}
}

func childNode(identifier, stateType string) map[string]any {
	return map[string]any{
		"identifier": identifier,
		"title":      identifier,
		"state":      map[string]any{"name": "State", "type": stateType},
	}
}

func issueDetailResponse(children []map[string]any, hasNext bool, cursor string) map[string]any {
	childConn := map[string]any{"nodes": children, "pageInfo": map[string]any{"hasNextPage": hasNext, "endCursor": cursor}}
	return map[string]any{"data": map[string]any{"issue": map[string]any{
		"id": "issue-1", "identifier": "ENG-1", "title": "Issue", "priority": 1, "url": "u",
		"createdAt": "c", "updatedAt": "u", "description": "desc",
		"state":    map[string]any{"id": "s1"},
		"team":     map[string]any{"id": "t1", "states": map[string]any{"nodes": []any{map[string]any{"id": "s1", "name": "Todo", "color": "#1", "position": 1, "type": "unstarted"}}}},
		"labels":   map[string]any{"nodes": []any{}},
		"children": childConn,
		"comments": map[string]any{"nodes": []any{}, "pageInfo": map[string]any{"hasNextPage": false, "endCursor": nil}},
	}}}
}

func marshalJSON(t *testing.T, v any) string {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func TestLinearIssuePaginationAndSort(t *testing.T) {
	client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		if call.Variables["childrenCursor"] != nil {
			return 200, marshalJSON(t, issueDetailResponse([]map[string]any{childNode("ENG-10", "started")}, false, ""))
		}
		return 200, marshalJSON(t, issueDetailResponse([]map[string]any{
			childNode("ENG-9", "completed"),
			childNode("ENG-8", "started"),
		}, true, "c1"))
	})
	detail, err := client.GetIssueDetail(context.Background(), "issue-1")
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]string, 0, len(detail.Children))
	for _, c := range detail.Children {
		ids = append(ids, c.Identifier)
	}
	if strings.Join(ids, ",") != "ENG-8,ENG-9,ENG-10" {
		t.Fatalf("children order = %v", ids)
	}
	if detail.SubIssue != (SubIssueCount{Total: 3, Done: 1}) {
		t.Fatalf("subIssue = %+v", detail.SubIssue)
	}
	if detail.ChildrenTruncated || detail.ChildrenIncomplete || detail.CommentsTruncated || detail.CommentsIncomplete {
		t.Fatalf("unexpected flags: %+v", detail)
	}
}

func TestLinearIssuePaginationIncompleteOnRepeatedCursor(t *testing.T) {
	client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		if call.Variables["childrenCursor"] != nil {
			return 200, marshalJSON(t, issueDetailResponse([]map[string]any{childNode("ENG-2", "started")}, true, "c1"))
		}
		return 200, marshalJSON(t, issueDetailResponse([]map[string]any{childNode("ENG-1", "started")}, true, "c1"))
	})
	detail, err := client.GetIssueDetail(context.Background(), "issue-1")
	if err != nil {
		t.Fatal(err)
	}
	if !detail.ChildrenIncomplete || detail.ChildrenTruncated {
		t.Fatalf("flags = truncated:%v incomplete:%v", detail.ChildrenTruncated, detail.ChildrenIncomplete)
	}
	if len(detail.Children) != 2 {
		t.Fatalf("children = %d", len(detail.Children))
	}
}

func TestLinearIssuePaginationIncompleteOnMissingCursor(t *testing.T) {
	client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		return 200, marshalJSON(t, issueDetailResponse([]map[string]any{childNode("ENG-1", "started")}, true, ""))
	})
	detail, err := client.GetIssueDetail(context.Background(), "issue-1")
	if err != nil {
		t.Fatal(err)
	}
	if !detail.ChildrenIncomplete || detail.ChildrenTruncated {
		t.Fatalf("flags = truncated:%v incomplete:%v", detail.ChildrenTruncated, detail.ChildrenIncomplete)
	}
}

func TestLinearIssuePaginationIncompleteOnMissingPageData(t *testing.T) {
	page2Cases := []struct {
		name string
		body string
	}{
		{name: "null issue", body: `{"data":{"issue":null}}`},
		{name: "missing connection", body: `{"data":{"issue":{}}}`},
		{name: "null data", body: `{"data":null}`},
	}

	for _, tc := range page2Cases {
		t.Run("children/"+tc.name, func(t *testing.T) {
			client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
				if call.Variables["childrenCursor"] != nil {
					return 200, tc.body
				}
				return 200, marshalJSON(t, issueDetailResponse([]map[string]any{childNode("ENG-1", "started")}, true, "c1"))
			})
			detail, err := client.GetIssueDetail(context.Background(), "issue-1")
			if err != nil {
				t.Fatal(err)
			}
			if !detail.ChildrenIncomplete || detail.ChildrenTruncated || detail.CommentsIncomplete {
				t.Fatalf("flags = childrenTrunc:%v childrenInc:%v commentsInc:%v",
					detail.ChildrenTruncated, detail.ChildrenIncomplete, detail.CommentsIncomplete)
			}
			if len(detail.Children) != 1 || detail.Children[0].Identifier != "ENG-1" {
				t.Fatalf("children = %+v", detail.Children)
			}
		})

		t.Run("comments/"+tc.name, func(t *testing.T) {
			client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
				if call.Variables["commentsCursor"] != nil {
					return 200, tc.body
				}
				resp := issueDetailResponse([]map[string]any{}, false, "")
				issue := resp["data"].(map[string]any)["issue"].(map[string]any)
				issue["comments"] = map[string]any{
					"nodes": []map[string]any{
						{"id": "cm-1", "body": "first comment", "createdAt": "2026-12-03T00:00:00Z", "user": map[string]any{"displayName": "Ada"}},
					},
					"pageInfo": map[string]any{"hasNextPage": true, "endCursor": "cm-cursor-1"},
				}
				return 200, marshalJSON(t, resp)
			})
			detail, err := client.GetIssueDetail(context.Background(), "issue-1")
			if err != nil {
				t.Fatal(err)
			}
			if !detail.CommentsIncomplete || detail.CommentsTruncated || detail.ChildrenIncomplete {
				t.Fatalf("flags = commentsTrunc:%v commentsInc:%v childrenInc:%v",
					detail.CommentsTruncated, detail.CommentsIncomplete, detail.ChildrenIncomplete)
			}
			if len(detail.Comments) != 1 || detail.Comments[0].ID != "cm-1" || detail.Comments[0].Body != "first comment" {
				t.Fatalf("comments = %+v", detail.Comments)
			}
		})
	}
}

func TestLinearIssuePaginationCeiling(t *testing.T) {
	first := make([]map[string]any, 0, 999)
	for i := 1; i <= 999; i++ {
		first = append(first, childNode(fmt.Sprintf("ENG-%d", i), "started"))
	}
	rest := make([]map[string]any, 0, 5)
	for i := 1000; i <= 1004; i++ {
		rest = append(rest, childNode(fmt.Sprintf("ENG-%d", i), "started"))
	}
	client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		if call.Variables["childrenCursor"] != nil {
			return 200, marshalJSON(t, issueDetailResponse(rest, false, ""))
		}
		return 200, marshalJSON(t, issueDetailResponse(first, true, "c1"))
	})
	detail, err := client.GetIssueDetail(context.Background(), "issue-1")
	if err != nil {
		t.Fatal(err)
	}
	if !detail.ChildrenTruncated || detail.ChildrenIncomplete {
		t.Fatalf("flags = truncated:%v incomplete:%v", detail.ChildrenTruncated, detail.ChildrenIncomplete)
	}
	if len(detail.Children) != pageCeiling {
		t.Fatalf("children = %d", len(detail.Children))
	}
}

func TestLinearIssueNotFound(t *testing.T) {
	client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		return 200, `{"data":{"issue":null}}`
	})
	if _, err := client.GetIssueDetail(context.Background(), "missing"); !errors.Is(err, ErrIssueNotFound) {
		t.Fatalf("got %v", err)
	}
}

func TestLinearMutationOutcomes(t *testing.T) {
	client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		switch {
		case strings.Contains(call.Query, "commentCreate"):
			return 200, `{"data":{"commentCreate":{"success":false}}}`
		case strings.Contains(call.Query, "issueUpdate"):
			return 200, `{"data":{"issueUpdate":{}}}`
		case strings.Contains(call.Query, "issueCreate"):
			return 200, `{"data":{"issueCreate":{"success":true,"issue":{"id":"new","identifier":"ENG-99"}}}}`
		}
		return 500, `{"errors":[{"message":"unexpected query"}]}`
	})
	ctx := context.Background()
	var rejected *LinearRejectedError
	if err := client.CreateComment(ctx, "i", "body"); !errors.As(err, &rejected) || rejected.Message != "commentCreate did not succeed" {
		t.Fatalf("comment error = %v", err)
	}
	if err := client.UpdateIssue(ctx, "i", map[string]any{"stateId": "s"}); err == nil || err.Error() != "issueUpdate outcome unconfirmed" {
		t.Fatalf("update error = %v", err)
	}
	created, err := client.CreateIssue(ctx, map[string]any{"teamId": "t", "title": "T"})
	if err != nil {
		t.Fatal(err)
	}
	if created != (CreatedIssue{ID: "new", Identifier: "ENG-99"}) {
		t.Fatalf("created = %+v", created)
	}
}

func TestLinearNoKey(t *testing.T) {
	client := NewLinearClient(nil, func() string { return "" })
	if _, err := client.GetTeams(context.Background()); !errors.Is(err, ErrLinearNoKey) {
		t.Fatalf("got %v", err)
	}
	if err := client.UpdateIssue(context.Background(), "i", nil); !errors.Is(err, ErrLinearNoKey) {
		t.Fatalf("got %v", err)
	}
}

func TestLinearGraphQLErrorAndStatus(t *testing.T) {
	client, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		if strings.Contains(call.Query, "teams") {
			return 500, `{"errors":[{"message":"boom"}]}`
		}
		return 401, `{"errors":[{"message":"unauthorized"}]}`
	})
	if _, err := client.GetTeams(context.Background()); err == nil || err.Error() != "linear responded 500" {
		t.Fatalf("status error = %v", err)
	}
	client2, _ := linearServer(t, func(t *testing.T, call linearCall) (int, string) {
		return 200, `{"errors":[{"message":"boom"}]}`
	})
	if _, err := client2.GetTeams(context.Background()); err == nil || err.Error() != "boom" {
		t.Fatalf("graphql error = %v", err)
	}
}
