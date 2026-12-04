package integrations

import (
	"encoding/json"
	"errors"
)

const pageCeiling = 1000

type LinearTeam struct {
	ID   string `json:"id"`
	Key  string `json:"key"`
	Name string `json:"name"`
}

type KanbanState struct {
	ID       string  `json:"id"`
	Name     string  `json:"name"`
	Color    string  `json:"color"`
	Position float64 `json:"position"`
	Type     string  `json:"type"`
}

type KanbanLabel struct {
	ID    string `json:"id"`
	Name  string `json:"name"`
	Color string `json:"color"`
}

type LinearMember struct {
	ID          string `json:"id"`
	DisplayName string `json:"displayName"`
}

type SubIssueCount struct {
	Total int `json:"total"`
	Done  int `json:"done"`
}

type KanbanIssue struct {
	ID         string         `json:"id"`
	Identifier string         `json:"identifier"`
	Title      string         `json:"title"`
	Priority   int            `json:"priority"`
	URL        string         `json:"url"`
	StateID    string         `json:"stateId"`
	CreatedAt  string         `json:"createdAt"`
	UpdatedAt  string         `json:"updatedAt"`
	Project    *string        `json:"project,omitempty"`
	ProjectID  *string        `json:"projectId,omitempty"`
	Assignee   *string        `json:"assignee,omitempty"`
	AssigneeID *string        `json:"assigneeId,omitempty"`
	Labels     []KanbanLabel  `json:"labels"`
	SubIssue   *SubIssueCount `json:"subIssue,omitempty"`
}

type BoardData struct {
	States []KanbanState `json:"states"`
	Issues []KanbanIssue `json:"issues"`
}

type SubIssue struct {
	Identifier string  `json:"identifier"`
	Title      string  `json:"title"`
	StateName  string  `json:"stateName"`
	StateType  string  `json:"stateType"`
	Assignee   *string `json:"assignee,omitempty"`
}

type IssueComment struct {
	ID        string `json:"id"`
	Author    string `json:"author"`
	Body      string `json:"body"`
	CreatedAt string `json:"createdAt"`
}

type IssueAttachment struct {
	ID    string `json:"id"`
	Title string `json:"title"`
	URL   string `json:"url"`
}

type IssueParentLink struct {
	ID         string `json:"id"`
	Identifier string `json:"identifier"`
	Title      string `json:"title"`
	URL        string `json:"url"`
}

type IssueDetail struct {
	Description        string            `json:"description"`
	SubIssue           SubIssueCount     `json:"subIssue"`
	Children           []SubIssue        `json:"children"`
	Comments           []IssueComment    `json:"comments"`
	Attachments        []IssueAttachment `json:"attachments"`
	Parent             *IssueParentLink  `json:"parent,omitempty"`
	CommentsTruncated  bool              `json:"commentsTruncated"`
	ChildrenTruncated  bool              `json:"childrenTruncated"`
	CommentsIncomplete bool              `json:"commentsIncomplete"`
	ChildrenIncomplete bool              `json:"childrenIncomplete"`
	Issue              KanbanIssue       `json:"issue"`
	TeamID             string            `json:"teamId"`
	States             []KanbanState     `json:"states"`
}

type linearUserNode struct {
	ID          *string `json:"id"`
	DisplayName *string `json:"displayName"`
	Name        *string `json:"name"`
}

type linearProjectNode struct {
	ID   *string `json:"id"`
	Name *string `json:"name"`
}

type linearStateNode struct {
	ID       string  `json:"id"`
	Name     string  `json:"name"`
	Color    string  `json:"color"`
	Position float64 `json:"position"`
	Type     string  `json:"type"`
}

type linearLabelNode struct {
	ID    string `json:"id"`
	Name  string `json:"name"`
	Color string `json:"color"`
}

type linearChildNode struct {
	Identifier string `json:"identifier"`
	Title      string `json:"title"`
	State      *struct {
		Name *string `json:"name"`
		Type *string `json:"type"`
	} `json:"state"`
	Assignee *linearUserNode `json:"assignee"`
}

type linearPageInfo struct {
	HasNextPage bool    `json:"hasNextPage"`
	EndCursor   *string `json:"endCursor"`
}

type linearChildrenConn struct {
	Nodes    []linearChildNode `json:"nodes"`
	PageInfo linearPageInfo    `json:"pageInfo"`
}

type linearCommentNode struct {
	ID        string          `json:"id"`
	Body      *string         `json:"body"`
	CreatedAt *string         `json:"createdAt"`
	User      *linearUserNode `json:"user"`
	BotActor  *struct {
		Name *string `json:"name"`
	} `json:"botActor"`
}

type linearCommentsConn struct {
	Nodes    []linearCommentNode `json:"nodes"`
	PageInfo linearPageInfo      `json:"pageInfo"`
}

type linearAttachmentNode struct {
	ID    string `json:"id"`
	Title string `json:"title"`
	URL   string `json:"url"`
}

type linearParentNode struct {
	ID         string `json:"id"`
	Identifier string `json:"identifier"`
	Title      string `json:"title"`
	URL        string `json:"url"`
}

type linearIssueNode struct {
	ID         *string  `json:"id"`
	Identifier *string  `json:"identifier"`
	Title      *string  `json:"title"`
	Priority   *float64 `json:"priority"`
	URL        *string  `json:"url"`
	CreatedAt  *string  `json:"createdAt"`
	UpdatedAt  *string  `json:"updatedAt"`
	State      *struct {
		ID *string `json:"id"`
	} `json:"state"`
	Project     *linearProjectNode                      `json:"project"`
	Assignee    *linearUserNode                         `json:"assignee"`
	Labels      *struct{ Nodes []linearLabelNode }      `json:"labels"`
	Children    *linearChildrenConn                     `json:"children"`
	Description *string                                 `json:"description"`
	Attachments *struct{ Nodes []linearAttachmentNode } `json:"attachments"`
	Parent      *linearParentNode                       `json:"parent"`
	Comments    *linearCommentsConn                     `json:"comments"`
	Team        *struct {
		ID     *string                            `json:"id"`
		States *struct{ Nodes []linearStateNode } `json:"states"`
	} `json:"team"`
}

// gqlConnection is the internal Relay-style page shape.
type gqlConnection[T any] struct {
	Nodes       []T
	HasNextPage bool
	EndCursor   *string
}

func extractIssueChildrenPage(raw json.RawMessage) (gqlConnection[SubIssue], error) {
	var env struct {
		Data *struct {
			Issue *struct {
				Children *linearChildrenConn `json:"children"`
			} `json:"issue"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		return gqlConnection[SubIssue]{}, err
	}
	if env.Data == nil || env.Data.Issue == nil || env.Data.Issue.Children == nil {
		return gqlConnection[SubIssue]{}, errors.New("missing children pagination data")
	}
	return extractChildren(env.Data.Issue.Children), nil
}

func extractIssueCommentsPage(raw json.RawMessage) (gqlConnection[IssueComment], error) {
	var env struct {
		Data *struct {
			Issue *struct {
				Comments *linearCommentsConn `json:"comments"`
			} `json:"issue"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		return gqlConnection[IssueComment]{}, err
	}
	if env.Data == nil || env.Data.Issue == nil || env.Data.Issue.Comments == nil {
		return gqlConnection[IssueComment]{}, errors.New("missing comments pagination data")
	}
	return extractComments(env.Data.Issue.Comments), nil
}

func clipNodes[T any](nodes []T) []T {
	if len(nodes) > pageCeiling {
		return nodes[:pageCeiling]
	}
	return nodes
}

// fetchAllPaginated mirrors the TS cursor loop: abort incomplete on a missing
// or repeated cursor, a failed page, or an empty page that still claims more.
func fetchAllPaginated[T any](
	first gqlConnection[T],
	fetchPage func(cursor string) (gqlConnection[T], error),
) ([]T, string) {
	nodes := append([]T{}, first.Nodes...)
	pageInfo := first
	seen := make(map[string]bool)
	for pageInfo.HasNextPage && len(nodes) < pageCeiling {
		cursor := pageInfo.EndCursor
		if cursor == nil || *cursor == "" || seen[*cursor] {
			return clipNodes(nodes), "incomplete"
		}
		seen[*cursor] = true
		next, err := fetchPage(*cursor)
		if err != nil {
			return clipNodes(nodes), "incomplete"
		}
		if len(next.Nodes) == 0 && next.HasNextPage {
			return clipNodes(nodes), "incomplete"
		}
		nodes = append(nodes, next.Nodes...)
		pageInfo = next
	}
	if pageInfo.HasNextPage || len(nodes) > pageCeiling {
		return clipNodes(nodes), "ceiling"
	}
	return clipNodes(nodes), ""
}
