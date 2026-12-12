package core

import "time"

// AgyStatusPath is the loopback endpoint the agy status-line wrapper posts to.
const AgyStatusPath = "/api/workflow/agy-status"

// AgyStatusObservation is one native agy subagent-count sample.
type AgyStatusObservation struct {
	Project         string    `json:"project"`
	Pane            string    `json:"pane"`
	TmuxIncarnation string    `json:"tmux_incarnation"`
	PID             int       `json:"pid"`
	StartTime       int64     `json:"start_time"`
	ConversationID  string    `json:"conversation_id"`
	RunningCount    int       `json:"running_count"`
	ObservedAt      time.Time `json:"observed_at"`
}
