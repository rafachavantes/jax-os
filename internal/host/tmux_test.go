package host

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestParseTmuxSessionsPipePath(t *testing.T) {
	raw := "work\x1f1700000000\x1f1\x1f2\x1f/home/rafa/repos/a|b\nother\x1f1700000001\x1f0\x1f1\x1f/tmp\n"
	sessions := ParseTmuxSessions(raw)
	if len(sessions) != 2 {
		t.Fatalf("sessions = %+v", sessions)
	}
	if sessions[0].Name != "work" || sessions[0].CreatedEpoch != 1700000000 || !sessions[0].Attached ||
		sessions[0].Windows != 2 || sessions[0].Path != "/home/rafa/repos/a|b" {
		t.Fatalf("first = %+v", sessions[0])
	}
	if sessions[1].Attached {
		t.Fatalf("second = %+v", sessions[1])
	}
}

func TestGetAgentsNoServerAndJoin(t *testing.T) {
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		return CommandResult{Stderr: "no server running on /tmp/tmux"}, errors.New("exit 1")
	}}
	agents, err := GetAgents(context.Background(), runner, nil)
	if err != nil || len(agents) != 0 {
		t.Fatalf("no-server = %+v, %v", agents, err)
	}
	if agents == nil {
		t.Fatal("agents must be non-nil")
	}

	runner.respond = func(cmd Command) (CommandResult, error) {
		return CommandResult{Stdout: "build\x1f1700000000\x1f1\x1f2\x1f/repos/demo\n"}, nil
	}
	projects := []Project{{Name: "Demo", Builder: "claude", Tmux: "other"}, {Name: "Demo 2", Builder: "codex", Tmux: "build"}}
	agents, err = GetAgents(context.Background(), runner, projects)
	if err != nil {
		t.Fatal(err)
	}
	if len(agents) != 1 || agents[0].Project != "Demo 2" || agents[0].Builder != "codex" {
		t.Fatalf("agents = %+v", agents)
	}
}

func TestParseLivePanesMalformed(t *testing.T) {
	if _, err := ParseLivePanes("%1\t1\t2\t3\t9\tbash\tsess\ttitle\n"); err == nil {
		t.Fatal("bad pane_dead must fail")
	}
	if panes, err := ParseLivePanes(""); err != nil || len(panes) != 0 {
		t.Fatalf("empty = %+v, %v", panes, err)
	}
}

func TestNormalizePaneLinesUTF16(t *testing.T) {
	line := strings.Repeat("😀", 101) + "\ufeff"
	lines := NormalizePaneLines(line + "\n")
	if len(lines) != 1 || lines[0] != strings.Repeat("😀", 100) {
		t.Fatalf("lines = %q", lines[0])
	}
	if got := NormalizePaneLines("a  \t\u00a0\n"); got[0] != "a" {
		t.Fatalf("right trim = %q", got[0])
	}
}

func TestCapturePanesTailCapAndPerPaneFailure(t *testing.T) {
	var lines []string
	for i := 1; i <= 45; i++ {
		lines = append(lines, fmt.Sprintf("%%%d\t1\t2\t3\t0\tbash\tsess\ttitle", i))
	}
	var mu sync.Mutex
	var captures int32
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		if len(cmd.Args) > 0 && cmd.Args[0] == "list-panes" {
			return CommandResult{Stdout: strings.Join(lines, "\n")}, nil
		}
		atomic.AddInt32(&captures, 1)
		mu.Lock()
		defer mu.Unlock()
		if cmd.Args[3] == "%2" {
			return CommandResult{}, errors.New("capture failed")
		}
		return CommandResult{Stdout: "hello\n"}, nil
	}}
	tails, err := CapturePanesTail(context.Background(), runner)
	if err != nil {
		t.Fatal(err)
	}
	if len(tails) != 40 {
		t.Fatalf("tails = %d", len(tails))
	}
	if tails[1].Pane != "%2" || tails[1].Lines != nil {
		t.Fatalf("failed pane = %+v", tails[1])
	}
	if len(tails[0].Lines) != 1 || tails[0].Lines[0] != "hello" {
		t.Fatalf("ok pane = %+v", tails[0])
	}
}

func TestParseGitLog(t *testing.T) {
	commits := ParseGitLog("demo", "abc\x1fAna\x1fmsg|pipe\x1f1700000000\nbad\n")
	if len(commits) != 1 || commits[0].Hash != "abc" || commits[0].Message != "msg|pipe" || commits[0].Epoch != 1700000000 {
		t.Fatalf("commits = %+v", commits)
	}
}

func TestGetActivityConcurrencyTimeoutAndSort(t *testing.T) {
	projects := make([]Project, 0)
	for i := 0; i < 12; i++ {
		projects = append(projects, Project{Dir: fmt.Sprintf("p%02d", i)})
	}
	var active int32
	var maxActive int32
	runner := &fakeRunner{respond: func(cmd Command) (CommandResult, error) {
		current := atomic.AddInt32(&active, 1)
		for {
			previous := atomic.LoadInt32(&maxActive)
			if current <= previous || atomic.CompareAndSwapInt32(&maxActive, previous, current) {
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
		atomic.AddInt32(&active, -1)
		dir := cmd.Args[1]
		epoch := 1700000000 + len(dir)
		return CommandResult{Stdout: fmt.Sprintf("h\x1fa\x1fm\x1f%d\n", epoch)}, nil
	}}
	commits, err := GetActivity(context.Background(), runner, "/repos", projects)
	if err != nil {
		t.Fatal(err)
	}
	if len(commits) != 10 {
		t.Fatalf("commits = %d", len(commits))
	}
	for i := 1; i < len(commits); i++ {
		if commits[i-1].Epoch < commits[i].Epoch {
			t.Fatalf("not descending: %+v", commits)
		}
	}
	if maxActive > 8 || maxActive < 2 {
		t.Fatalf("max concurrency = %d", maxActive)
	}

	runner.respond = func(cmd Command) (CommandResult, error) {
		if strings.HasSuffix(cmd.Args[1], "p00") {
			return CommandResult{}, ErrTimeout
		}
		return CommandResult{}, errors.New("not a git repository")
	}
	if _, err := GetActivity(context.Background(), runner, "/repos", projects); !errors.Is(err, ErrTimeout) {
		t.Fatalf("timeout err = %v", err)
	}

	runner.respond = func(cmd Command) (CommandResult, error) {
		return CommandResult{}, errors.New("not a git repository")
	}
	commits, err = GetActivity(context.Background(), runner, "/repos", projects)
	if err != nil || len(commits) != 0 || commits == nil {
		t.Fatalf("non-git = %+v, %v", commits, err)
	}
}
