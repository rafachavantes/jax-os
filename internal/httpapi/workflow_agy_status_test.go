package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

const agyTestConversation = "11111111-2222-3333-4444-555555555555"

type agyFixture struct {
	env     *testEnv
	panes   []host.LivePane
	tmuxErr error
	proc    host.ProcStat
	procErr error
}

func newAgyFixture(t *testing.T) *agyFixture {
	t.Helper()
	f := &agyFixture{
		panes: []host.LivePane{{Pane: "%3", Incarnation: "10:20", CurrentCommand: "agy"}},
		proc:  host.ProcStat{PID: 100, Comm: "agy", State: "S", StartTime: 200},
	}
	f.env = newTestEnv(t, func(opts *Options) {
		opts.WorkflowCodexEnabled = func() bool { return false }
		opts.WorkflowTmuxPanes = func(context.Context) ([]host.LivePane, error) {
			if f.tmuxErr != nil {
				return nil, f.tmuxErr
			}
			return f.panes, nil
		}
		opts.WorkflowReadProcStat = func(int) (*host.ProcStat, error) {
			if f.procErr != nil {
				return nil, f.procErr
			}
			stat := f.proc
			return &stat, nil
		}
	})
	ensureReposRoot(t, f.env)
	return f
}

func (f *agyFixture) seedPane(t *testing.T, project string) {
	t.Helper()
	_, err := db.InsertWorkflowEvent(context.Background(), f.env.handle.Writer(), core.IngressEvent{
		Project: project, Role: "adhoc", Type: "turn-started", Source: "deterministic",
		Emitter: "agy-userprompt", Pane: strPtr("%3"), TmuxIncarnation: strPtr("10:20"),
		HarnessSession: strPtr(agyTestConversation), Payload: map[string]any{},
	}, false, false, f.env.now)
	if err != nil {
		t.Fatal(err)
	}
}

func (f *agyFixture) seedFallback(t *testing.T, project, agentID string) {
	t.Helper()
	_, err := db.InsertWorkflowEvent(context.Background(), f.env.handle.Writer(), core.IngressEvent{
		Project: project, Role: "adhoc", Type: "subagent-started", Source: "deterministic",
		Emitter: "claude-subagentstart", Pane: strPtr("%3"), TmuxIncarnation: strPtr("10:20"),
		HarnessSession: strPtr(agyTestConversation), Payload: map[string]any{"agent_id": agentID},
	}, false, false, f.env.now)
	if err != nil {
		t.Fatal(err)
	}
}

func (f *agyFixture) observation(project, conversation string, count int, at time.Time) core.AgyStatusObservation {
	return core.AgyStatusObservation{
		Project: project, Pane: "%3", TmuxIncarnation: "10:20",
		PID: 100, StartTime: 200, ConversationID: conversation, RunningCount: count, ObservedAt: at,
	}
}

func (f *agyFixture) post(t *testing.T, observation any) map[string]any {
	t.Helper()
	body, err := json.Marshal(observation)
	if err != nil {
		t.Fatal(err)
	}
	return decodeBody(t, f.env.do(t, "POST", core.AgyStatusPath, string(body), nil))
}

func (f *agyFixture) hubCount(t *testing.T, project string) int {
	t.Helper()
	f.env.srv.hubLiveCache.Invalidate("hub")
	f.env.srv.hubDataCache.Invalidate("hub")
	data := dataOf(t, f.env.do(t, "GET", "/api/mission/hub", "", nil))
	byProject, _ := data["byProject"].(map[string]any)
	entry, _ := byProject[project].(map[string]any)
	panes, _ := entry["panes"].([]any)
	if len(panes) == 0 {
		return 0
	}
	count, _ := panes[0].(map[string]any)["subagentCount"].(float64)
	return int(count)
}

func TestWorkflowAgyStatusHubProjection(t *testing.T) {
	t.Run("positive count replaces fallback through a quiet wait", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		f.seedFallback(t, "app", "claude-1")
		if got := f.hubCount(t, "app"); got != 1 {
			t.Fatalf("fallback = %d", got)
		}
		if answer := f.post(t, f.observation("app", agyTestConversation, 2, f.env.now)); answer["ok"] != true {
			t.Fatalf("post = %v", answer)
		}
		if got := f.hubCount(t, "app"); got != 2 {
			t.Fatalf("native count = %d", got)
		}
		f.seedFallback(t, "app", "claude-2")
		if got := f.hubCount(t, "app"); got != 2 {
			t.Fatalf("lifecycle event overrode native count: %d", got)
		}
		f.env.now = f.env.now.Add(45 * time.Second)
		if got := f.hubCount(t, "app"); got != 2 {
			t.Fatalf("quiet wait count = %d", got)
		}
	})

	t.Run("late positive cannot replace a newer zero", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		if answer := f.post(t, f.observation("app", agyTestConversation, 0, f.env.now)); answer["ok"] != true {
			t.Fatalf("post = %v", answer)
		}
		if answer := f.post(t, f.observation("app", agyTestConversation, 2, f.env.now.Add(-10*time.Second))); answer["ok"] != true {
			t.Fatalf("post = %v", answer)
		}
		if got := f.hubCount(t, "app"); got != 0 {
			t.Fatalf("count = %d", got)
		}
	})

	t.Run("new native conversation replaces the old count", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		f.post(t, f.observation("app", agyTestConversation, 2, f.env.now))
		f.env.now = f.env.now.Add(time.Second)
		f.post(t, f.observation("app", "bbbbbbbb-2222-3333-4444-555555555555", 1, f.env.now))
		if got := f.hubCount(t, "app"); got != 1 {
			t.Fatalf("count = %d", got)
		}
	})

	t.Run("startup clear beats fallback and older positive", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		f.seedFallback(t, "app", "claude-1")
		f.post(t, f.observation("", "", 0, f.env.now))
		f.post(t, f.observation("app", agyTestConversation, 2, f.env.now.Add(-10*time.Second)))
		if got := f.hubCount(t, "app"); got != 0 {
			t.Fatalf("count = %d", got)
		}
	})

	t.Run("removed producer drops the count", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		f.post(t, f.observation("app", agyTestConversation, 2, f.env.now))
		if got := f.hubCount(t, "app"); got != 2 {
			t.Fatalf("count = %d", got)
		}
		f.procErr = fs.ErrNotExist
		if got := f.hubCount(t, "app"); got != 0 {
			t.Fatalf("removed producer count = %d", got)
		}
	})

	t.Run("reused pid with different ticks drops the count", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		f.post(t, f.observation("app", agyTestConversation, 2, f.env.now))
		if got := f.hubCount(t, "app"); got != 2 {
			t.Fatalf("count = %d", got)
		}
		f.proc.StartTime = 300
		if got := f.hubCount(t, "app"); got != 0 {
			t.Fatalf("relaunched producer count = %d", got)
		}
	})

	t.Run("inspection failures suppress and revalidate", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		f.post(t, f.observation("app", agyTestConversation, 2, f.env.now))
		f.procErr = errors.New("inspection failed")
		if got := f.hubCount(t, "app"); got != 0 {
			t.Fatalf("proc down count = %d", got)
		}
		f.procErr = nil
		if got := f.hubCount(t, "app"); got != 2 {
			t.Fatalf("proc recovery count = %d", got)
		}
		f.tmuxErr = errors.New("inspection failed")
		if got := f.hubCount(t, "app"); got != 0 {
			t.Fatalf("tmux down count = %d", got)
		}
		f.tmuxErr = nil
		if got := f.hubCount(t, "app"); got != 2 {
			t.Fatalf("tmux recovery count = %d", got)
		}
	})

	t.Run("dead pane and non agy command suppress", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		f.post(t, f.observation("app", agyTestConversation, 2, f.env.now))
		f.panes[0].PaneDead = true
		if got := f.hubCount(t, "app"); got != 0 {
			t.Fatalf("dead pane count = %d", got)
		}
		f.panes[0].PaneDead = false
		f.panes[0].CurrentCommand = "bash"
		f.post(t, f.observation("app", agyTestConversation, 2, f.env.now))
		if got := f.hubCount(t, "app"); got != 0 {
			t.Fatalf("bash pane count = %d", got)
		}
		f.panes[0].CurrentCommand = "agy"
		if got := f.hubCount(t, "app"); got != 2 {
			t.Fatalf("agy pane recovery count = %d", got)
		}
	})

	t.Run("different project and incarnation suppress", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		f.seedFallback(t, "app", "claude-1")
		f.post(t, f.observation("other", agyTestConversation, 2, f.env.now))
		if got := f.hubCount(t, "app"); got != 1 {
			t.Fatalf("foreign project count = %d", got)
		}
		observation := f.observation("app", agyTestConversation, 2, f.env.now)
		observation.TmuxIncarnation = "11:21"
		f.post(t, observation)
		if got := f.hubCount(t, "app"); got != 1 {
			t.Fatalf("foreign incarnation count = %d", got)
		}
	})

	t.Run("unrelated lifecycle data keeps the derived count", func(t *testing.T) {
		f := newAgyFixture(t)
		f.seedPane(t, "app")
		f.seedFallback(t, "app", "claude-1")
		f.seedFallback(t, "app", "claude-2")
		if got := f.hubCount(t, "app"); got != 2 {
			t.Fatalf("derived count = %d", got)
		}
	})
}

func TestWorkflowAgyStatusAdmission(t *testing.T) {
	reject := func(t *testing.T, f *agyFixture, body string, headers map[string]string) {
		t.Helper()
		answer := decodeBody(t, f.env.do(t, "POST", core.AgyStatusPath, body, headers))
		if answer["ok"] != false {
			t.Fatalf("accepted %s: %v", body, answer)
		}
	}

	t.Run("cross origin", func(t *testing.T) {
		f := newAgyFixture(t)
		body, _ := json.Marshal(f.observation("app", agyTestConversation, 2, f.env.now))
		answer := decodeBody(t, f.env.do(t, "POST", core.AgyStatusPath, string(body), map[string]string{"Sec-Fetch-Site": "cross-site"}))
		if answer["ok"] != false || answer["error"] != "cross-site request blocked" {
			t.Fatalf("cross origin = %v", answer)
		}
	})

	t.Run("oversize", func(t *testing.T) {
		f := newAgyFixture(t)
		answer := decodeBody(t, f.env.do(t, "POST", core.AgyStatusPath, strings.Repeat(" ", 5000), nil))
		if answer["ok"] != false || answer["error"] != "request too large" {
			t.Fatalf("oversize = %v", answer)
		}
	})

	t.Run("invalid bodies", func(t *testing.T) {
		f := newAgyFixture(t)
		reject(t, f, "{", nil)
		valid, _ := json.Marshal(f.observation("app", agyTestConversation, 2, f.env.now))
		reject(t, f, strings.Replace(string(valid), `{`, `{"extra":1,`, 1), nil)
		reject(t, f, strings.Replace(string(valid), `"running_count":2,`, ``, 1), nil)
		reject(t, f, strings.Replace(string(valid), `"running_count":2,`, `"running_count":null,`, 1), nil)
	})

	invalid := map[string]func(*core.AgyStatusObservation){
		"bad pane":            func(o *core.AgyStatusObservation) { o.Pane = "%x" },
		"bad incarnation":     func(o *core.AgyStatusObservation) { o.TmuxIncarnation = "10" },
		"empty project":       func(o *core.AgyStatusObservation) { o.Project = "" },
		"empty conversation":  func(o *core.AgyStatusObservation) { o.ConversationID = "" },
		"bad conversation":    func(o *core.AgyStatusObservation) { o.ConversationID = "nope" },
		"control in project":  func(o *core.AgyStatusObservation) { o.Project = "a\nb" },
		"negative count":      func(o *core.AgyStatusObservation) { o.RunningCount = -1 },
		"excessive count":     func(o *core.AgyStatusObservation) { o.RunningCount = 1025 },
		"zero pid":            func(o *core.AgyStatusObservation) { o.PID = 0 },
		"zero start time":     func(o *core.AgyStatusObservation) { o.StartTime = 0 },
		"stale timestamp":     func(o *core.AgyStatusObservation) { o.ObservedAt = o.ObservedAt.Add(-31 * time.Second) },
		"future timestamp":    func(o *core.AgyStatusObservation) { o.ObservedAt = o.ObservedAt.Add(time.Second) },
		"mismatched start":    func(o *core.AgyStatusObservation) { o.StartTime = 999 },
		"mismatched pid":      func(o *core.AgyStatusObservation) { o.PID = 101 },
		"startup clear count": func(o *core.AgyStatusObservation) { o.Project, o.ConversationID, o.RunningCount = "", "", 2 },
	}
	for name, mutate := range invalid {
		t.Run(name, func(t *testing.T) {
			f := newAgyFixture(t)
			observation := f.observation("app", agyTestConversation, 2, f.env.now)
			mutate(&observation)
			body, _ := json.Marshal(observation)
			reject(t, f, string(body), nil)
		})
	}

	t.Run("wrong parent command", func(t *testing.T) {
		f := newAgyFixture(t)
		f.proc.Comm = "bash"
		body, _ := json.Marshal(f.observation("app", agyTestConversation, 2, f.env.now))
		reject(t, f, string(body), nil)
	})

	t.Run("unreadable producer", func(t *testing.T) {
		f := newAgyFixture(t)
		f.procErr = errors.New("inspection failed")
		body, _ := json.Marshal(f.observation("app", agyTestConversation, 2, f.env.now))
		reject(t, f, string(body), nil)
	})

	t.Run("valid regular and startup clear observations", func(t *testing.T) {
		f := newAgyFixture(t)
		for _, observation := range []core.AgyStatusObservation{
			f.observation("app", agyTestConversation, 0, f.env.now.Add(-30*time.Second)),
			f.observation("", "", 0, f.env.now),
		} {
			body, _ := json.Marshal(observation)
			answer := decodeBody(t, f.env.do(t, "POST", core.AgyStatusPath, string(body), map[string]string{"Content-Type": "application/json"}))
			if answer["ok"] != true {
				t.Fatalf("rejected valid observation %+v: %v", observation, answer)
			}
		}
	})
}
