package host

import (
	"context"
	"errors"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	tmuxSessionFormat = "#{session_name}\x1f#{session_created}\x1f#{session_attached}\x1f#{session_windows}\x1f#{session_path}"
	livePanesFormat   = "#{pane_id}\t#{pid}\t#{start_time}\t#{pane_pid}\t#{pane_dead}\t#{pane_current_command}\t#{session_name}\t#{pane_title}"
)

var (
	paneIDRe    = regexp.MustCompile(`^%[0-9]{1,10}$`)
	panePIDRe   = regexp.MustCompile(`^[0-9]{1,10}$`)
	startTimeRe = regexp.MustCompile(`^[0-9]{1,20}$`)
	noServerRe  = regexp.MustCompile(`(?i)no server running|error connecting`)
)

// TmuxSession is one parsed `tmux ls` row.
type TmuxSession struct {
	Name         string
	CreatedEpoch int64
	Attached     bool
	Windows      int
	Path         string
}

// Agent is a tmux session joined to its matching project card.
type Agent struct {
	Session      string `json:"session"`
	CreatedEpoch int64  `json:"createdEpoch"`
	Attached     bool   `json:"attached"`
	Windows      int    `json:"windows"`
	Path         string `json:"path"`
	Project      string `json:"project,omitempty"`
	Builder      string `json:"builder,omitempty"`
}

// ParseTmuxSessions splits on the unit separator so paths containing "|"
// never mis-parse.
func ParseTmuxSessions(raw string) []TmuxSession {
	out := make([]TmuxSession, 0)
	for _, line := range splitAdjustedLines(raw) {
		if line == "" {
			continue
		}
		fields := strings.SplitN(line, "\x1f", 5)
		if len(fields) != 5 {
			continue
		}
		created, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil {
			continue
		}
		windows, err := strconv.Atoi(fields[3])
		if err != nil {
			continue
		}
		out = append(out, TmuxSession{
			Name:         fields[0],
			CreatedEpoch: created,
			Attached:     fields[2] != "0",
			Windows:      windows,
			Path:         fields[4],
		})
	}
	return out
}

func isNoServerError(stderr string) bool { return noServerRe.MatchString(stderr) }

// GetAgents lists tmux sessions, treating a missing server as a quiet empty
// result and joining each session to the first project that names it.
func GetAgents(ctx context.Context, runner CmdRunner, projects []Project) ([]Agent, error) {
	result, err := runner.Run(ctx, Command{
		Name: "tmux", Args: []string{"ls", "-F", tmuxSessionFormat}, Timeout: 5 * time.Second, MaxBytes: 1 << 20,
	})
	if err != nil {
		if isNoServerError(result.Stderr) {
			return []Agent{}, nil
		}
		return nil, err
	}
	sessions := ParseTmuxSessions(result.Stdout)
	agents := make([]Agent, 0, len(sessions))
	for _, session := range sessions {
		agent := Agent{
			Session:      session.Name,
			CreatedEpoch: session.CreatedEpoch,
			Attached:     session.Attached,
			Windows:      session.Windows,
			Path:         session.Path,
		}
		for _, project := range projects {
			if project.Tmux == session.Name {
				agent.Project = project.Name
				agent.Builder = project.Builder
				break
			}
		}
		agents = append(agents, agent)
	}
	return agents, nil
}

// LivePane is one parsed `tmux list-panes -a` row.
type LivePane struct {
	Pane            string
	ServerPID       int64
	ServerStartTime string
	Incarnation     string
	PanePID         int64
	PaneDead        bool
	CurrentCommand  string
	SessionName     string
	PaneTitle       string
}

// ParseLivePanes parses the tab-delimited snapshot; any malformed non-empty
// row makes the whole snapshot unreadable.
func ParseLivePanes(raw string) ([]LivePane, error) {
	out := make([]LivePane, 0)
	invalid := 0
	for _, rawLine := range strings.Split(raw, "\n") {
		line := strings.TrimSuffix(rawLine, "\r")
		if strings.TrimSpace(line) == "" {
			continue
		}
		fields := strings.Split(line, "\t")
		if len(fields) != 8 || !paneIDRe.MatchString(fields[0]) || !panePIDRe.MatchString(fields[1]) ||
			!startTimeRe.MatchString(fields[2]) || !panePIDRe.MatchString(fields[3]) ||
			(fields[4] != "0" && fields[4] != "1") {
			invalid++
			continue
		}
		serverPID, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil {
			invalid++
			continue
		}
		panePID, err := strconv.ParseInt(fields[3], 10, 64)
		if err != nil {
			invalid++
			continue
		}
		out = append(out, LivePane{
			Pane:            fields[0],
			ServerPID:       serverPID,
			ServerStartTime: fields[2],
			Incarnation:     fields[1] + ":" + fields[2],
			PanePID:         panePID,
			PaneDead:        fields[4] == "1",
			CurrentCommand:  fields[5],
			SessionName:     fields[6],
			PaneTitle:       fields[7],
		})
	}
	if invalid > 0 {
		return nil, errors.New("tmux snapshot unreadable")
	}
	return out, nil
}

// ListLivePanes runs the fixed snapshot command; a missing server is quiet.
func ListLivePanes(ctx context.Context, runner CmdRunner) ([]LivePane, error) {
	result, err := runner.Run(ctx, Command{
		Name: "tmux", Args: []string{"list-panes", "-a", "-F", livePanesFormat}, Timeout: 5 * time.Second, MaxBytes: 1 << 20,
	})
	if err != nil {
		if isNoServerError(result.Stderr) {
			return []LivePane{}, nil
		}
		return nil, err
	}
	return ParseLivePanes(result.Stdout)
}

// TruncateUTF16 keeps at most max UTF-16 code units, never splitting a
// surrogate pair.
func TruncateUTF16(s string, max int) string {
	units := 0
	for i, r := range s {
		width := 1
		if r > 0xFFFF {
			width = 2
		}
		if units+width > max {
			return s[:i]
		}
		units += width
	}
	return s
}

// NormalizePaneLines strips a single trailing newline, right-trims every line
// with the ECMAScript whitespace set, then truncates to 200 UTF-16 units.
func NormalizePaneLines(raw string) []string {
	raw = strings.TrimSuffix(raw, "\n")
	lines := strings.Split(raw, "\n")
	for i, line := range lines {
		lines[i] = TruncateUTF16(strings.TrimRightFunc(line, core.IsJSWhitespace), 200)
	}
	return lines
}

// PaneTail is one /api/tmux/panes-tail entry; Lines is nil on failure.
type PaneTail struct {
	Pane  string   `json:"pane"`
	Lines []string `json:"lines"`
}

const (
	panesTailMax      = 40
	panesTailLines    = 8
	panesTailDeadline = 2500 * time.Millisecond
	panesTailPerPane  = 1000 * time.Millisecond
)

// CapturePanesTail captures the last lines of the first 40 live panes
// concurrently under one shared batch deadline; a failed pane yields null.
func CapturePanesTail(ctx context.Context, runner CmdRunner) ([]PaneTail, error) {
	panes, err := ListLivePanes(ctx, runner)
	if err != nil {
		return nil, err
	}
	if len(panes) > panesTailMax {
		panes = panes[:panesTailMax]
	}
	out := make([]PaneTail, len(panes))
	deadline := time.Now().Add(panesTailDeadline)
	var wg sync.WaitGroup
	for i, pane := range panes {
		wg.Add(1)
		go func(i int, paneID string) {
			defer wg.Done()
			remaining := time.Until(deadline)
			if remaining <= 0 {
				out[i] = PaneTail{Pane: paneID}
				return
			}
			perPane := panesTailPerPane
			if remaining < perPane {
				perPane = remaining
			}
			cctx, cancel := context.WithTimeout(ctx, perPane)
			defer cancel()
			result, err := runner.Run(cctx, Command{
				Name: "tmux", Args: []string{"capture-pane", "-p", "-t", paneID, "-S", "-7"},
				Timeout: perPane, MaxBytes: 1 << 20,
			})
			if err != nil {
				out[i] = PaneTail{Pane: paneID}
				return
			}
			out[i] = PaneTail{Pane: paneID, Lines: NormalizePaneLines(result.Stdout)}
		}(i, pane.Pane)
	}
	wg.Wait()
	return out, nil
}
