package integrations

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"sort"
	"strconv"
	"strings"
)

var excludedStateTypes = map[string]bool{"canceled": true, "duplicate": true, "triage": true}

var stateTypeRank = map[string]int{
	"triage":    0,
	"backlog":   1,
	"unstarted": 2,
	"started":   3,
	"completed": 4,
}

func errUnexpected(msg string) error { return errors.New(msg) }

func sortStates(states []KanbanState) {
	sort.SliceStable(states, func(i, j int) bool {
		ri, ok := stateTypeRank[states[i].Type]
		if !ok {
			ri = 9
		}
		rj, ok := stateTypeRank[states[j].Type]
		if !ok {
			rj = 9
		}
		if ri != rj {
			return ri < rj
		}
		return states[i].Position < states[j].Position
	})
}

func mapStateNodes(nodes []linearStateNode) []KanbanState {
	states := make([]KanbanState, 0, len(nodes))
	for _, s := range nodes {
		states = append(states, KanbanState(s))
	}
	return states
}

func mapIssue(n linearIssueNode) KanbanIssue {
	out := KanbanIssue{Labels: []KanbanLabel{}}
	if n.ID != nil {
		out.ID = *n.ID
	}
	if n.Identifier != nil {
		out.Identifier = *n.Identifier
	}
	if n.Title != nil {
		out.Title = *n.Title
	}
	if n.Priority != nil {
		out.Priority = int(math.Round(*n.Priority))
	}
	if n.URL != nil {
		out.URL = *n.URL
	}
	if n.CreatedAt != nil {
		out.CreatedAt = *n.CreatedAt
	}
	if n.UpdatedAt != nil {
		out.UpdatedAt = *n.UpdatedAt
	}
	if n.State != nil && n.State.ID != nil {
		out.StateID = *n.State.ID
	}
	if n.Project != nil {
		out.Project = n.Project.Name
		out.ProjectID = n.Project.ID
	}
	if n.Assignee != nil {
		out.Assignee = n.Assignee.DisplayName
		out.AssigneeID = n.Assignee.ID
	}
	if n.Labels != nil && n.Labels.Nodes != nil {
		out.Labels = make([]KanbanLabel, 0, len(n.Labels.Nodes))
		for _, l := range n.Labels.Nodes {
			out.Labels = append(out.Labels, KanbanLabel(l))
		}
	}
	if n.Children != nil && len(n.Children.Nodes) > 0 {
		done := 0
		for _, c := range n.Children.Nodes {
			if c.State != nil && c.State.Type != nil && *c.State.Type == "completed" {
				done++
			}
		}
		out.SubIssue = &SubIssueCount{Total: len(n.Children.Nodes), Done: done}
	}
	return out
}

func mapTeams(raw json.RawMessage) ([]LinearTeam, error) {
	var env struct {
		Data *struct {
			Teams *struct{ Nodes []LinearTeam } `json:"teams"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &env); err != nil || env.Data == nil || env.Data.Teams == nil || env.Data.Teams.Nodes == nil {
		return nil, errUnexpected("unexpected teams response")
	}
	return env.Data.Teams.Nodes, nil
}

func mapBoard(raw json.RawMessage) (BoardData, error) {
	var env struct {
		Data *struct {
			Team *struct {
				States *struct{ Nodes []linearStateNode } `json:"states"`
				Issues *struct{ Nodes []linearIssueNode } `json:"issues"`
			} `json:"team"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &env); err != nil || env.Data == nil || env.Data.Team == nil ||
		env.Data.Team.States == nil || env.Data.Team.States.Nodes == nil ||
		env.Data.Team.Issues == nil || env.Data.Team.Issues.Nodes == nil {
		return BoardData{}, errUnexpected("unexpected board response")
	}
	states := make([]KanbanState, 0, len(env.Data.Team.States.Nodes))
	for _, s := range env.Data.Team.States.Nodes {
		if excludedStateTypes[s.Type] {
			continue
		}
		states = append(states, KanbanState(s))
	}
	sortStates(states)
	issues := make([]KanbanIssue, 0, len(env.Data.Team.Issues.Nodes))
	for _, n := range env.Data.Team.Issues.Nodes {
		issues = append(issues, mapIssue(n))
	}
	return BoardData{States: states, Issues: issues}, nil
}

func mapProjectCounts(raw json.RawMessage) (map[string]int, error) {
	var env struct {
		Data *struct {
			Issues *struct {
				Nodes []struct {
					Project *struct{ Name *string } `json:"project"`
				} `json:"nodes"`
			} `json:"issues"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &env); err != nil || env.Data == nil || env.Data.Issues == nil || env.Data.Issues.Nodes == nil {
		return nil, errUnexpected("unexpected issues response")
	}
	counts := make(map[string]int)
	for _, n := range env.Data.Issues.Nodes {
		if n.Project != nil && n.Project.Name != nil && *n.Project.Name != "" {
			counts[*n.Project.Name]++
		}
	}
	return counts, nil
}

func mapMembers(raw json.RawMessage) ([]LinearMember, error) {
	var env struct {
		Data *struct {
			Team *struct {
				Members *struct{ Nodes []LinearMember } `json:"members"`
			} `json:"team"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &env); err != nil || env.Data == nil || env.Data.Team == nil ||
		env.Data.Team.Members == nil || env.Data.Team.Members.Nodes == nil {
		return nil, errUnexpected("unexpected members response")
	}
	return env.Data.Team.Members.Nodes, nil
}

func mapLabels(raw json.RawMessage) ([]KanbanLabel, error) {
	var env struct {
		Data *struct {
			Team *struct {
				Labels *struct{ Nodes []KanbanLabel } `json:"labels"`
			} `json:"team"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &env); err != nil || env.Data == nil || env.Data.Team == nil ||
		env.Data.Team.Labels == nil || env.Data.Team.Labels.Nodes == nil {
		return nil, errUnexpected("unexpected labels response")
	}
	return env.Data.Team.Labels.Nodes, nil
}

func mapSubIssue(n linearChildNode) SubIssue {
	out := SubIssue{Identifier: n.Identifier, Title: n.Title}
	if n.State != nil {
		if n.State.Name != nil {
			out.StateName = *n.State.Name
		}
		if n.State.Type != nil {
			out.StateType = *n.State.Type
		}
	}
	if n.Assignee != nil {
		out.Assignee = n.Assignee.DisplayName
	}
	return out
}

func mapComment(n linearCommentNode) IssueComment {
	out := IssueComment{ID: n.ID, Author: "—"}
	if n.User != nil && n.User.DisplayName != nil {
		out.Author = *n.User.DisplayName
	} else if n.BotActor != nil && n.BotActor.Name != nil {
		out.Author = *n.BotActor.Name
	}
	if n.Body != nil {
		out.Body = *n.Body
	}
	if n.CreatedAt != nil {
		out.CreatedAt = *n.CreatedAt
	}
	return out
}

func issueNumber(identifier string) float64 {
	part := identifier
	if i := strings.LastIndex(identifier, "-"); i >= 0 {
		part = identifier[i+1:]
	}
	n, err := strconv.ParseFloat(part, 64)
	if err != nil || math.IsNaN(n) || math.IsInf(n, 0) {
		return 0
	}
	return n
}

func sortChildren(children []SubIssue) []SubIssue {
	out := append([]SubIssue{}, children...)
	sort.SliceStable(out, func(i, j int) bool {
		return issueNumber(out[i].Identifier) < issueNumber(out[j].Identifier)
	})
	return out
}

func extractChildren(conn *linearChildrenConn) gqlConnection[SubIssue] {
	out := gqlConnection[SubIssue]{Nodes: []SubIssue{}}
	if conn == nil {
		return out
	}
	if conn.Nodes != nil {
		out.Nodes = make([]SubIssue, 0, len(conn.Nodes))
		for _, n := range conn.Nodes {
			out.Nodes = append(out.Nodes, mapSubIssue(n))
		}
	}
	out.HasNextPage = conn.PageInfo.HasNextPage
	out.EndCursor = conn.PageInfo.EndCursor
	return out
}

func extractComments(conn *linearCommentsConn) gqlConnection[IssueComment] {
	out := gqlConnection[IssueComment]{Nodes: []IssueComment{}}
	if conn == nil {
		return out
	}
	if conn.Nodes != nil {
		out.Nodes = make([]IssueComment, 0, len(conn.Nodes))
		for _, n := range conn.Nodes {
			out.Nodes = append(out.Nodes, mapComment(n))
		}
	}
	out.HasNextPage = conn.PageInfo.HasNextPage
	out.EndCursor = conn.PageInfo.EndCursor
	return out
}

func parseIssueDetailJSON(raw json.RawMessage) (*linearIssueNode, error) {
	var env struct {
		Data *struct {
			Issue json.RawMessage `json:"issue"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &env); err != nil || env.Data == nil {
		return nil, errUnexpected("unexpected issue response")
	}
	trimmed := bytes.TrimSpace(env.Data.Issue)
	if len(trimmed) == 0 {
		return nil, errUnexpected("unexpected issue response")
	}
	if string(trimmed) == "null" {
		return nil, ErrIssueNotFound
	}
	var node linearIssueNode
	if err := json.Unmarshal(trimmed, &node); err != nil {
		return nil, errUnexpected("unexpected issue response")
	}
	return &node, nil
}

func mapIssueDetail(node *linearIssueNode) (IssueDetail, error) {
	if node.Team == nil || node.Team.ID == nil || *node.Team.ID == "" ||
		node.ID == nil || *node.ID == "" ||
		node.Identifier == nil || *node.Identifier == "" ||
		node.Title == nil || *node.Title == "" ||
		node.State == nil || node.State.ID == nil || *node.State.ID == "" ||
		node.Team.States == nil || node.Team.States.Nodes == nil {
		return IssueDetail{}, errUnexpected("unexpected issue response")
	}
	children := sortChildren(extractChildren(node.Children).Nodes)
	comments := extractComments(node.Comments).Nodes
	attachments := make([]IssueAttachment, 0)
	if node.Attachments != nil && node.Attachments.Nodes != nil {
		for _, a := range node.Attachments.Nodes {
			attachments = append(attachments, IssueAttachment(a))
		}
	}
	var parent *IssueParentLink
	if node.Parent != nil {
		parent = &IssueParentLink{
			ID: node.Parent.ID, Identifier: node.Parent.Identifier,
			Title: node.Parent.Title, URL: node.Parent.URL,
		}
	}
	states := mapStateNodes(node.Team.States.Nodes)
	sortStates(states)
	description := ""
	if node.Description != nil {
		description = *node.Description
	}
	done := 0
	for _, c := range children {
		if c.StateType == "completed" {
			done++
		}
	}
	return IssueDetail{
		Description: description,
		SubIssue:    SubIssueCount{Total: len(children), Done: done},
		Children:    children,
		Comments:    comments,
		Attachments: attachments,
		Parent:      parent,
		Issue:       mapIssue(*node),
		TeamID:      *node.Team.ID,
		States:      states,
	}, nil
}
