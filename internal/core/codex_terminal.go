package core

// CodexTerminal is a proven existing physical tmux pane for one native Codex
// thread. It is a view of an observed pane, never a fabricated seat.
type CodexTerminal struct {
	Pane            string `json:"pane"`
	TmuxIncarnation string `json:"tmuxIncarnation"`
	Session         string `json:"session"`
}

// CodexTerminalObservation is one raw pane observation fed to the binding rule.
type CodexTerminalObservation struct {
	Pane            string
	TmuxIncarnation string
	Session         string
	Command         string
	Title           string
	Dead            bool
	Eligible        bool
}

// CodexTerminalBinding is the unique project a native thread resolves to.
type CodexTerminalBinding struct {
	Project  string
	Terminal CodexTerminal
}
