package integrations

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

var (
	// ErrLinearNoKey signals a missing LINEAR_API_KEY.
	ErrLinearNoKey = errors.New("LINEAR_API_KEY not configured")
	// ErrIssueNotFound distinguishes a valid id Linear has no issue for from a
	// transport/GraphQL failure.
	ErrIssueNotFound = errors.New("issue-not-found")
)

// LinearRejectedError is Linear's explicit success:false refusal.
type LinearRejectedError struct {
	Message string
}

func (e *LinearRejectedError) Error() string { return e.Message }

const linearDefaultEndpoint = "https://api.linear.app/graphql"

// LinearClient owns the Linear GraphQL transport and its dedicated 30s cache.
type LinearClient struct {
	HTTPClient *http.Client
	Endpoint   string
	APIKey     func() string
	cache      *core.SingleFlightCache[string, json.RawMessage]
}

func NewLinearClient(client *http.Client, apiKey func() string) *LinearClient {
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Second}
	}
	if apiKey == nil {
		apiKey = func() string { return "" }
	}
	return &LinearClient{
		HTTPClient: client,
		Endpoint:   linearDefaultEndpoint,
		APIKey:     apiKey,
		cache:      core.NewSingleFlightCache[string, json.RawMessage](30*time.Second, 256),
	}
}

type linearRequest struct {
	Query     string         `json:"query"`
	Variables map[string]any `json:"variables,omitempty"`
}

func (c *LinearClient) query(ctx context.Context, gql string, vars map[string]any, useCache bool) (json.RawMessage, error) {
	key := c.APIKey()
	if key == "" {
		return nil, ErrLinearNoKey
	}
	cacheKey := gql
	if vars != nil {
		encoded, err := json.Marshal(vars)
		if err != nil {
			return nil, err
		}
		cacheKey += string(encoded)
	}
	if useCache {
		return c.cache.GetOrCompute(ctx, cacheKey, func(ctx context.Context) (json.RawMessage, error) {
			return c.doQuery(ctx, gql, vars, key)
		})
	}
	return c.doQuery(ctx, gql, vars, key)
}

func (c *LinearClient) doQuery(ctx context.Context, gql string, vars map[string]any, key string) (json.RawMessage, error) {
	payload, err := json.Marshal(linearRequest{Query: gql, Variables: vars})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.Endpoint, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	// Personal API keys go RAW: Linear rejects "Bearer <key>".
	req.Header.Set("Authorization", key)
	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("linear responded %d", resp.StatusCode)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	var parsed struct {
		Errors []struct {
			Message *string `json:"message"`
		} `json:"errors"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, err
	}
	if len(parsed.Errors) > 0 {
		if parsed.Errors[0].Message != nil {
			return nil, errors.New(*parsed.Errors[0].Message)
		}
		return nil, errors.New("linear graphql error")
	}
	return json.RawMessage(body), nil
}

func (c *LinearClient) GetTeams(ctx context.Context) ([]LinearTeam, error) {
	raw, err := c.query(ctx, teamsQuery, nil, true)
	if err != nil {
		return nil, err
	}
	return mapTeams(raw)
}

func (c *LinearClient) GetBoard(ctx context.Context, teamID string) (BoardData, error) {
	raw, err := c.query(ctx, boardQuery, map[string]any{"teamId": teamID}, true)
	if err != nil {
		return BoardData{}, err
	}
	return mapBoard(raw)
}

func (c *LinearClient) GetProjectCounts(ctx context.Context) (map[string]int, error) {
	raw, err := c.query(ctx, countsQuery, nil, true)
	if err != nil {
		return nil, err
	}
	return mapProjectCounts(raw)
}

func (c *LinearClient) GetLabels(ctx context.Context, teamID string) ([]KanbanLabel, error) {
	raw, err := c.query(ctx, labelsQuery, map[string]any{"teamId": teamID}, true)
	if err != nil {
		return nil, err
	}
	return mapLabels(raw)
}

func (c *LinearClient) GetMembers(ctx context.Context, teamID string) ([]LinearMember, error) {
	raw, err := c.query(ctx, membersQuery, map[string]any{"teamId": teamID}, true)
	if err != nil {
		return nil, err
	}
	return mapMembers(raw)
}

func (c *LinearClient) GetIssueDetail(ctx context.Context, id string) (IssueDetail, error) {
	raw, err := c.query(ctx, issueDetailQuery, map[string]any{
		"id": id, "commentsCursor": nil, "childrenCursor": nil,
	}, true)
	if err != nil {
		return IssueDetail{}, err
	}
	node, err := parseIssueDetailJSON(raw)
	if err != nil {
		return IssueDetail{}, err
	}
	detail, err := mapIssueDetail(node)
	if err != nil {
		return IssueDetail{}, err
	}

	comments, commentsReason := fetchAllPaginated(extractComments(node.Comments), func(cursor string) (gqlConnection[IssueComment], error) {
		page, err := c.query(ctx, issueDetailQuery, map[string]any{
			"id": id, "commentsCursor": cursor, "childrenCursor": nil,
		}, false)
		if err != nil {
			return gqlConnection[IssueComment]{}, err
		}
		return extractIssueCommentsPage(page)
	})
	detail.Comments = comments
	detail.CommentsTruncated = commentsReason == "ceiling"
	detail.CommentsIncomplete = commentsReason == "incomplete"

	children, childrenReason := fetchAllPaginated(extractChildren(node.Children), func(cursor string) (gqlConnection[SubIssue], error) {
		page, err := c.query(ctx, issueDetailQuery, map[string]any{
			"id": id, "commentsCursor": nil, "childrenCursor": cursor,
		}, false)
		if err != nil {
			return gqlConnection[SubIssue]{}, err
		}
		return extractIssueChildrenPage(page)
	})
	detail.Children = sortChildren(children)
	detail.ChildrenTruncated = childrenReason == "ceiling"
	detail.ChildrenIncomplete = childrenReason == "incomplete"
	done := 0
	for _, child := range detail.Children {
		if child.StateType == "completed" {
			done++
		}
	}
	detail.SubIssue = SubIssueCount{Total: len(detail.Children), Done: done}
	return detail, nil
}

func (c *LinearClient) UpdateIssue(ctx context.Context, issueID string, patch map[string]any) error {
	raw, err := c.query(ctx, updateMutation, map[string]any{"id": issueID, "input": patch}, false)
	if err != nil {
		return err
	}
	var resp struct {
		Data *struct {
			IssueUpdate *struct {
				Success *bool `json:"success"`
			} `json:"issueUpdate"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return err
	}
	var success *bool
	if resp.Data != nil && resp.Data.IssueUpdate != nil {
		success = resp.Data.IssueUpdate.Success
	}
	if success != nil && !*success {
		return &LinearRejectedError{Message: "issueUpdate did not succeed"}
	}
	if success == nil || !*success {
		return errors.New("issueUpdate outcome unconfirmed")
	}
	c.cache.Clear()
	return nil
}

func (c *LinearClient) CreateComment(ctx context.Context, issueID, body string) error {
	raw, err := c.query(ctx, commentMutation, map[string]any{"issueId": issueID, "body": body}, false)
	if err != nil {
		return err
	}
	var resp struct {
		Data *struct {
			CommentCreate *struct {
				Success *bool `json:"success"`
			} `json:"commentCreate"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return err
	}
	var success *bool
	if resp.Data != nil && resp.Data.CommentCreate != nil {
		success = resp.Data.CommentCreate.Success
	}
	if success != nil && !*success {
		return &LinearRejectedError{Message: "commentCreate did not succeed"}
	}
	if success == nil || !*success {
		return errors.New("commentCreate outcome unconfirmed")
	}
	c.cache.Clear()
	return nil
}

// CreatedIssue is the issueCreate success payload.
type CreatedIssue struct {
	ID         string `json:"id"`
	Identifier string `json:"identifier"`
}

func (c *LinearClient) CreateIssue(ctx context.Context, input map[string]any) (CreatedIssue, error) {
	raw, err := c.query(ctx, issueCreateMutation, map[string]any{"input": input}, false)
	if err != nil {
		return CreatedIssue{}, err
	}
	type createPayload struct {
		Success *bool `json:"success"`
		Issue   *struct {
			ID         *string `json:"id"`
			Identifier *string `json:"identifier"`
		} `json:"issue"`
	}
	var resp struct {
		Data *struct {
			IssueCreate *createPayload `json:"issueCreate"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return CreatedIssue{}, err
	}
	var payload *createPayload
	if resp.Data != nil {
		payload = resp.Data.IssueCreate
	}
	if payload != nil && payload.Success != nil && !*payload.Success {
		return CreatedIssue{}, &LinearRejectedError{Message: "issueCreate did not succeed"}
	}
	if payload == nil || payload.Success == nil || !*payload.Success ||
		payload.Issue == nil || payload.Issue.ID == nil || payload.Issue.Identifier == nil {
		return CreatedIssue{}, errors.New("issueCreate outcome unconfirmed")
	}
	c.cache.Clear()
	return CreatedIssue{ID: *payload.Issue.ID, Identifier: *payload.Issue.Identifier}, nil
}

const teamsQuery = `{ teams { nodes { id key name } } }`

const boardQuery = `query Board($teamId: String!) {
  team(id: $teamId) {
    states { nodes { id name color position type } }
    issues(
      first: 250
      orderBy: updatedAt
      filter: {
        parent: { null: true }
        state: { type: { nin: ["canceled", "duplicate", "triage"] } }
        or: [{ completedAt: { null: true } }, { completedAt: { gt: "-P1W" } }]
      }
    ) {
      nodes {
        id identifier title priority url
        createdAt updatedAt
        state { id }
        project { id name }
        assignee { id displayName }
        labels { nodes { id name color } }
        children(first: 50) { nodes { state { type } } }
      }
    }
  }
}`

const countsQuery = `{ issues(first: 250, filter: { state: { type: { in: ["backlog", "unstarted", "started"] } } }) { nodes { project { name } } } }`

const updateMutation = `mutation Update($id: String!, $input: IssueUpdateInput!) {
  issueUpdate(id: $id, input: $input) { success }
}`

const commentMutation = `mutation Comment($issueId: String!, $body: String!) {
  commentCreate(input: { issueId: $issueId, body: $body }) { success }
}`

const issueDetailQuery = `query IssueDetail($id: String!, $commentsCursor: String, $childrenCursor: String) {
  issue(id: $id) {
    id identifier title priority url
    createdAt updatedAt
    state { id }
    project { id name }
    assignee { id displayName }
    labels { nodes { id name color } }
    team { id states { nodes { id name color position type } } }
    description
    attachments { nodes { id title url } }
    parent { id identifier title url }
    children(first: 100, after: $childrenCursor) {
      nodes { identifier title state { name type } assignee { displayName } }
      pageInfo { hasNextPage endCursor }
    }
    comments(first: 100, after: $commentsCursor) {
      nodes { id body createdAt user { displayName } botActor { name } }
      pageInfo { hasNextPage endCursor }
    }
  }
}`

const membersQuery = `query Members($teamId: String!) { team(id: $teamId) { members { nodes { id displayName } } } }`

const labelsQuery = `query Labels($teamId: String!) { team(id: $teamId) { labels { nodes { id name color } } } }`

const issueCreateMutation = `mutation Create($input: IssueCreateInput!) {
  issueCreate(input: $input) { success issue { id identifier } }
}`
