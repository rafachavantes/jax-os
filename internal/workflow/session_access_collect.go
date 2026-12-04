package workflow

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

// SessionAccessRow is one parsed pane row from the native snapshot.
type SessionAccessRow struct {
	Pane         string
	SessionID    string
	WindowID     string
	ServerPID    string
	ServerStart  string
	Dead         bool
	WindowActive bool
	PaneActive   bool
	SessionName  string
	Command      string
	Title        *string
	Target       string
	Incarnation  string
	Eligible     bool
}

type SessionAccessSnapshot struct {
	Rows              []SessionAccessRow
	ServerIncarnation *string
}

func unreadableSessionSnapshot() error { return errors.New("session snapshot unreadable") }

func ParseSessionAccessSnapshot(stdout string) (SessionAccessSnapshot, error) {
	if len(stdout) > 128*1024 {
		return SessionAccessSnapshot{}, unreadableSessionSnapshot()
	}
	lines := make([]string, 0)
	for _, raw := range strings.Split(stdout, "\n") {
		line := strings.TrimSuffix(raw, "\r")
		if line != "" {
			lines = append(lines, line)
		}
	}
	if len(lines) > 256 {
		return SessionAccessSnapshot{}, unreadableSessionSnapshot()
	}
	type parsedRow struct {
		row            SessionAccessRow
		validIncarn    bool
		validIDs       bool
		validName      bool
		validTitle     bool
		sessionIDValid bool
		windowIDValid  bool
	}
	parsed := make([]parsedRow, 0, len(lines))
	for _, line := range lines {
		fields := strings.Split(line, "\t")
		if len(fields) != 11 {
			return SessionAccessSnapshot{}, unreadableSessionSnapshot()
		}
		dead, windowActive, paneActive := fields[5], fields[6], fields[7]
		if (dead != "0" && dead != "1") || (windowActive != "0" && windowActive != "1") || (paneActive != "0" && paneActive != "1") {
			return SessionAccessSnapshot{}, unreadableSessionSnapshot()
		}
		validIncarn := sessionPIDRe.MatchString(fields[3]) && sessionTimeRe.MatchString(fields[4])
		validIDs := core.PaneRe.MatchString(fields[0]) && sessionIDRe.MatchString(fields[1]) && windowIDRe.MatchString(fields[2])
		validName := fields[8] != "" && len(fields[8]) <= SessionNameCap && !hasControlByteRange(fields[8], 0x1f)
		title := fields[10]
		validTitle := len(title) <= 1024 && !hasControlByteRange(title, 0x7f)
		row := SessionAccessRow{
			Pane: fields[0], SessionID: fields[1], WindowID: fields[2],
			ServerPID: fields[3], ServerStart: fields[4],
			Dead: dead == "1", WindowActive: windowActive == "1", PaneActive: paneActive == "1",
			SessionName: fields[8], Command: fields[9],
		}
		if validTitle {
			v := title
			row.Title = &v
		}
		parsed = append(parsed, parsedRow{
			row: row, validIncarn: validIncarn, validIDs: validIDs, validName: validName, validTitle: validTitle,
			sessionIDValid: sessionIDRe.MatchString(fields[1]), windowIDValid: windowIDRe.MatchString(fields[2]),
		})
	}
	incarnations := make(map[string]struct{})
	for _, p := range parsed {
		if p.validIncarn {
			incarnations[p.row.ServerPID+":"+p.row.ServerStart] = struct{}{}
		}
	}
	if len(incarnations) > 1 {
		return SessionAccessSnapshot{}, unreadableSessionSnapshot()
	}
	var serverIncarnation *string
	for value := range incarnations {
		if !core.IncarnationRe.MatchString(value) {
			return SessionAccessSnapshot{}, unreadableSessionSnapshot()
		}
		v := value
		serverIncarnation = &v
	}
	paneCounts := make(map[string]int)
	for _, p := range parsed {
		paneCounts[p.row.Pane]++
	}
	rows := make([]SessionAccessRow, 0, len(parsed))
	for _, p := range parsed {
		row := p.row
		validIDs := p.validIDs
		if validIDs {
			row.Target = row.SessionID + ":" + row.WindowID + "." + row.Pane
		}
		if p.validIncarn {
			row.Incarnation = row.ServerPID + ":" + row.ServerStart
		}
		row.Eligible = validIDs && p.validIncarn && p.validName &&
			paneCounts[row.Pane] == 1 && TargetRe.MatchString(row.Target)
		rows = append(rows, row)
	}
	return SessionAccessSnapshot{Rows: rows, ServerIncarnation: serverIncarnation}, nil
}

func isQuietNoServerAccess(result host.CommandResult, err error) bool {
	if err == nil || result.ExitCode != 1 {
		return false
	}
	stderr := strings.TrimSpace(result.Stderr)
	for _, shape := range sessionNoSrv {
		if shape.MatchString(stderr) {
			return true
		}
	}
	return false
}

// CollectSessionAccessSnapshot runs the one fixed native snapshot.
func CollectSessionAccessSnapshot(ctx context.Context, runner host.CmdRunner) (SessionAccessSnapshot, error) {
	result, err := runner.Run(ctx, host.Command{
		Name: "tmux", Args: []string{"list-panes", "-a", "-F", SessionAccessFormat},
		Timeout: 2500 * time.Millisecond, MaxBytes: 128 * 1024,
	})
	if err != nil {
		if isQuietNoServerAccess(result, err) {
			return SessionAccessSnapshot{Rows: []SessionAccessRow{}}, nil
		}
		return SessionAccessSnapshot{}, errors.New("session snapshot unavailable")
	}
	return ParseSessionAccessSnapshot(result.Stdout)
}

// AccessPane is the DB-backed pane fact the resolver may trust.
