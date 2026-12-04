package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

type workflowHostRunner struct {
	command    string
	sendKeys   [][]string
	codex      [][]string
	failKeys   bool
	onSendKeys func(context.Context) error
	onCodex    func(context.Context) error
}

func (r *workflowHostRunner) Run(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
	if cmd.Name == "tmux" && len(cmd.Args) > 0 && cmd.Args[0] == "list-panes" {
		return host.CommandResult{Stdout: fmt.Sprintf("%%1\t100\t200\t789\t0\t%s\tsess\ttitle\n", r.command)}, nil
	}
	if cmd.Name == "tmux" && len(cmd.Args) > 0 && cmd.Args[0] == "send-keys" {
		r.sendKeys = append(r.sendKeys, cmd.Args)
		if r.onSendKeys != nil {
			if err := r.onSendKeys(ctx); err != nil {
				return host.CommandResult{}, err
			}
		}
		if r.failKeys {
			return host.CommandResult{Stderr: "boom"}, errors.New("send failed")
		}
		return host.CommandResult{}, nil
	}
	if cmd.Name == "codex" {
		r.codex = append(r.codex, cmd.Args)
		if r.onCodex != nil {
			if err := r.onCodex(ctx); err != nil {
				return host.CommandResult{}, err
			}
		}
		return host.CommandResult{}, nil
	}
	return host.CommandResult{}, nil
}

func childRunner(result workflow.ChildResult) workflow.ChildRunner {
	return func(context.Context, string, []string, workflow.SpawnOptions) workflow.ChildResult {
		return result
	}
}

func insertHTTPQuestion(t *testing.T, env *testEnv, tool string) core.WorkflowEventRow {
	t.Helper()
	row, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
		Project: "proj", Role: "lead", Type: "question", Source: "deterministic", Emitter: "claude-pretool",
		Pane: strPtr("%1"), TmuxIncarnation: strPtr("100:200"),
		Payload: map[string]any{
			"tool_use_id": tool,
			"questions":   []any{map[string]any{"question": "q?", "options": []any{map[string]any{"label": "a"}, map[string]any{"label": "b"}}}},
		},
	}, true, true, env.now)
	if err != nil {
		t.Fatal(err)
	}
	return row
}

func strPtr(value string) *string { return &value }

func TestWorkflowAnswerStructured(t *testing.T) {
	runner := &workflowHostRunner{command: "claude"}
	env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
	q := insertHTTPQuestion(t, env, "tu-1")
	data := dataOf(t, env.do(t, "POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"1: 2"}`, q.ID), nil))
	if data["kind"] != "structured" || data["tool_use_id"] != "tu-1" {
		t.Fatalf("data = %v", data)
	}
	if len(runner.sendKeys) != 2 || runner.sendKeys[0][3] != "Down" || runner.sendKeys[1][3] != "Enter" {
		t.Fatalf("send keys = %v", runner.sendKeys)
	}
	if got := scanHTTP(t, env, "SELECT status FROM workflow_answer_claims WHERE source_event_id = ?", q.ID); got != "done" {
		t.Fatalf("claim status = %v", got)
	}
	if got := scanHTTP(t, env, "SELECT COUNT(*) FROM workflow_events WHERE type = 'question-answered'"); got != int64(1) {
		t.Fatalf("question-answered = %v", got)
	}
	resp := decodeBody(t, env.do(t, "POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"1: 1"}`, q.ID), nil))
	if resp["error"] != "not-pending" {
		t.Fatalf("second = %v", resp)
	}
}

func TestWorkflowAnswerFreeformTransports(t *testing.T) {
	t.Run("codex queue", func(t *testing.T) {
		runner := &workflowHostRunner{}
		env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
		writeSettingsFile(t, env.jaxosHome, `{"ownerName":"Rafa"}`)
		row, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
			Project: "proj", Role: "lead", Type: "turn-stopped", Source: "deterministic", Emitter: "codex-stop",
			HarnessSession: strPtr("0191f0aa-dddd-7000-8000-00000000000a"), Payload: map[string]any{"capsule_status": "done"},
		}, true, true, env.now)
		if err != nil {
			t.Fatal(err)
		}
		data := dataOf(t, env.do(t, "POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"ship it"}`, row.ID), nil))
		if data["kind"] != "freeform" {
			t.Fatalf("data = %v", data)
		}
		if len(runner.codex) != 1 {
			t.Fatalf("codex calls = %v", runner.codex)
		}
		joined := strings.Join(runner.codex[0], " ")
		if !strings.Contains(joined, "[Jax OS · Rafa] ship it") {
			t.Fatalf("codex args = %s", joined)
		}
	})

	t.Run("claude mailbox", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeSettingsFile(t, env.jaxosHome, `{"ownerName":"Rafa"}`)
		sessionID := "0191f0aa-dddd-7000-8000-00000000000b"
		row, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
			Project: "proj", Role: "lead", Type: "turn-stopped", Source: "deterministic", Emitter: "claude-stop",
			Pane: strPtr("%1"), TmuxIncarnation: strPtr("100:200"), HarnessSession: strPtr(sessionID),
			Payload: map[string]any{"capsule_status": "done"},
		}, true, true, env.now)
		if err != nil {
			t.Fatal(err)
		}
		dir := filepath.Join(env.jaxosHome, "callbacks", sessionID)
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		armed := filepath.Join(dir, fmt.Sprintf("answer-%d.armed", row.ID))
		if err := os.WriteFile(armed, nil, 0o600); err != nil {
			t.Fatal(err)
		}
		dataOf(t, env.do(t, "POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"ship it"}`, row.ID), nil))
		raw, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("answer-%d.answer", row.ID)))
		if err != nil || string(raw) != "[Jax OS · Rafa] ship it" {
			t.Fatalf("answer = %q err=%v", raw, err)
		}
	})

	t.Run("agy pane", func(t *testing.T) {
		runner := &workflowHostRunner{command: "agy"}
		env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
		row, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
			Project: "proj", Role: "lead", Type: "turn-stopped", Source: "deterministic", Emitter: "agy-stop",
			Pane: strPtr("%1"), TmuxIncarnation: strPtr("100:200"),
			HarnessSession: strPtr("0191f0aa-dddd-7000-8000-00000000000c"), Payload: map[string]any{"capsule_status": "done"},
		}, true, true, env.now)
		if err != nil {
			t.Fatal(err)
		}
		dataOf(t, env.do(t, "POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"ship it"}`, row.ID), nil))
		if len(runner.sendKeys) != 2 || runner.sendKeys[0][5] != "[Jax OS] ship it" {
			t.Fatalf("send keys = %v", runner.sendKeys)
		}
	})
}

func TestWorkflowAnswerInjectionFailure(t *testing.T) {
	runner := &workflowHostRunner{command: "claude", failKeys: true}
	env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
	q := insertHTTPQuestion(t, env, "tu-fail")
	resp := decodeBody(t, env.do(t, "POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"1: 1"}`, q.ID), nil))
	if resp["ok"] != false || resp["error"] != "tmux answer injection failed" {
		t.Fatalf("resp = %v", resp)
	}
	if got := scanHTTP(t, env, "SELECT status FROM workflow_answer_claims WHERE source_event_id = ?", q.ID); got != "failed" {
		t.Fatalf("claim status = %v", got)
	}
}

func TestWorkflowAnswerCanceledContextFinalizesClaim(t *testing.T) {
	t.Run("structured pane lock released on disconnect", func(t *testing.T) {
		reqCtx, cancel := context.WithCancel(context.Background())
		defer cancel()
		runner := &workflowHostRunner{command: "claude"}
		runner.onSendKeys = func(ctx context.Context) error {
			cancel()
			return ctx.Err()
		}
		env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
		q1 := insertHTTPQuestion(t, env, "tu-cancel-1")
		req := request("POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"1: 1"}`, q1.ID)).WithContext(reqCtx)
		rec := httptest.NewRecorder()
		env.srv.Handler().ServeHTTP(rec, req)

		if got := scanHTTP(t, env, "SELECT status FROM workflow_answer_claims WHERE source_event_id = ?", q1.ID); got != "failed" {
			t.Fatalf("claim status = %v, want failed", got)
		}
		if got := scanHTTP(t, env,
			"SELECT json_extract(m.payload, '$.outcome') FROM mutations m JOIN workflow_answer_claims c ON c.mutation_id = m.id WHERE c.source_event_id = ?",
			q1.ID); got != "failed" {
			t.Fatalf("mutation outcome = %v, want failed", got)
		}

		// Subsequent answer on the same pane must not be blocked by an injecting lock.
		runner.onSendKeys = nil
		q2 := insertHTTPQuestion(t, env, "tu-cancel-2")
		data := dataOf(t, env.do(t, "POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"1: 2"}`, q2.ID), nil))
		if data["kind"] != "structured" || data["tool_use_id"] != "tu-cancel-2" {
			t.Fatalf("second answer data = %v", data)
		}
	})

	t.Run("freeform session lock released on disconnect", func(t *testing.T) {
		reqCtx, cancel := context.WithCancel(context.Background())
		defer cancel()
		runner := &workflowHostRunner{}
		runner.onCodex = func(context.Context) error {
			cancel()
			return nil
		}
		env := newTestEnv(t, func(opts *Options) { opts.Runner = runner })
		sessionID := "0191f0aa-dddd-7000-8000-0000000000aa"
		row1, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
			Project: "proj", Role: "lead", Type: "turn-stopped", Source: "deterministic", Emitter: "codex-stop",
			HarnessSession: strPtr(sessionID), Payload: map[string]any{"capsule_status": "done"},
		}, true, true, env.now)
		if err != nil {
			t.Fatal(err)
		}
		req := request("POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"first"}`, row1.ID)).WithContext(reqCtx)
		rec := httptest.NewRecorder()
		env.srv.Handler().ServeHTTP(rec, req)

		if got := scanHTTP(t, env, "SELECT status FROM workflow_answer_claims WHERE source_event_id = ?", row1.ID); got != "done" {
			t.Fatalf("claim status = %v, want done", got)
		}
		if got := scanHTTP(t, env,
			"SELECT json_extract(m.payload, '$.outcome') FROM mutations m JOIN workflow_answer_claims c ON c.mutation_id = m.id WHERE c.source_event_id = ?",
			row1.ID); got != "done" {
			t.Fatalf("mutation outcome = %v, want done", got)
		}

		runner.onCodex = nil
		row2, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
			Project: "proj", Role: "lead", Type: "turn-stopped", Source: "deterministic", Emitter: "codex-stop",
			HarnessSession: strPtr(sessionID), Payload: map[string]any{"capsule_status": "done"},
		}, true, true, env.now)
		if err != nil {
			t.Fatal(err)
		}
		data := dataOf(t, env.do(t, "POST", "/api/workflow/answer", fmt.Sprintf(`{"event_id":%d,"reply":"second"}`, row2.ID), nil))
		if data["kind"] != "freeform" {
			t.Fatalf("second answer data = %v", data)
		}
	})
}

func TestWorkflowCancel(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.WorkflowRunner = childRunner(workflow.ChildResult{OK: true, StdoutTail: "cancelled fine\n"})
	})
	data := dataOf(t, env.do(t, "POST", "/api/workflow/cancel", `{"run_id":"aaaaaaaaaaaa"}`, nil))
	if data["run_id"] != "aaaaaaaaaaaa" || data["outcome"] != "cancelled fine" {
		t.Fatalf("data = %v", data)
	}
	if got := mutationCount(t, env, "workflow-cancel"); got != 1 {
		t.Fatalf("mutations = %d", got)
	}
	rejected := newTestEnv(t, func(opts *Options) {
		code := 2
		opts.WorkflowRunner = childRunner(workflow.ChildResult{ExitCode: &code, Code: "cancel-refused"})
	})
	resp := decodeBody(t, rejected.do(t, "POST", "/api/workflow/cancel", `{"run_id":"aaaaaaaaaaaa"}`, nil))
	if resp["code"] != "mutation-rejected" || resp["error"] != "cancel-refused" {
		t.Fatalf("resp = %v", resp)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/cancel", `{"run_id":"bad"}`, nil))
	if resp["error"] != "invalid payload" {
		t.Fatalf("bad run id = %v", resp)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/cancel", `{"run_id":"aaaaaaaaaaaa"}`, map[string]string{"Sec-Fetch-Site": "cross-site"}))
	if resp["error"] != "cross-site request blocked" {
		t.Fatalf("csrf = %v", resp)
	}
}

func setupDispatchProject(t *testing.T, env *testEnv) string {
	t.Helper()
	root := filepath.Join(env.userHome, "repos")
	project := filepath.Join(root, "proj")
	if err := os.MkdirAll(filepath.Join(project, ".jax-os"), 0o755); err != nil {
		t.Fatal(err)
	}
	status := "---\nproject: proj\nstage: build\n---\n\n## Now\nwork\n"
	if err := os.WriteFile(filepath.Join(project, ".jax-os", "status.md"), []byte(status), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(project, "plan.md"), []byte("# plan"), 0o644); err != nil {
		t.Fatal(err)
	}
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(`{"reposRoot":%q,"integrations":{"webhook":true}}`, root))
	return project
}

func TestWorkflowDispatch(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.WorkflowRunner = childRunner(workflow.ChildResult{OK: true, StdoutTail: "aaaaaaaaaaaa\n"})
	})
	setupDispatchProject(t, env)
	body := `{"project":"proj","command":"build","plan":"plan.md","phase":"wave2c","branch":"feat/x","whitelist":"internal/","verify":"go test ./..."}`
	data := dataOf(t, env.do(t, "POST", "/api/workflow/dispatch", body, nil))
	if data["run_id"] != "aaaaaaaaaaaa" {
		t.Fatalf("data = %v", data)
	}
	if got := mutationCount(t, env, "workflow-dispatch"); got != 1 {
		t.Fatalf("mutations = %d", got)
	}
	resp := decodeBody(t, env.do(t, "POST", "/api/workflow/dispatch", strings.Replace(body, `"plan.md"`, `"../escape.md"`, 1), nil))
	if resp["error"] != "outside allowlist" {
		t.Fatalf("escape = %v", resp)
	}
	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/dispatch", strings.Replace(body, `"proj"`, `"missing"`, 1), nil))
	if resp["error"] != "unknown-project" {
		t.Fatalf("unknown = %v", resp)
	}
	rejected := newTestEnv(t, func(opts *Options) {
		code := 2
		opts.WorkflowRunner = childRunner(workflow.ChildResult{ExitCode: &code, Code: "plan-invalid"})
	})
	setupDispatchProject(t, rejected)
	resp = decodeBody(t, rejected.do(t, "POST", "/api/workflow/dispatch", body, nil))
	if resp["code"] != "mutation-rejected" || resp["error"] != "plan-invalid" {
		t.Fatalf("rejected = %v", resp)
	}
	unconfirmed := newTestEnv(t, func(opts *Options) {
		code := 1
		opts.WorkflowRunner = childRunner(workflow.ChildResult{ExitCode: &code})
	})
	setupDispatchProject(t, unconfirmed)
	resp = decodeBody(t, unconfirmed.do(t, "POST", "/api/workflow/dispatch", body, nil))
	if resp["code"] != "mutation-unconfirmed" {
		t.Fatalf("unconfirmed = %v", resp)
	}
}

func TestWorkflowStalenessCheck(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.WorkflowTmuxPanes = func(context.Context) ([]host.LivePane, error) {
			return []host.LivePane{{Pane: "%1", Incarnation: "100:200", CurrentCommand: "claude"}}, nil
		}
		opts.WorkflowCodexSnapshot = func(context.Context) (*core.CodexSnapshot, error) {
			return &core.CodexSnapshot{Ok: true}, nil
		}
	})
	enableWorkflowSettings(t, env)
	old := core.FormatTS(env.now.Add(-3 * 60 * 60 * 1e9))
	env.write(t, func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(),
			`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery, pane, tmux_incarnation)
			 VALUES (?, 'proj', 'lead', 'turn-stopped', 'deterministic', 'claude-stop', '{"capsule_status":"unknown","capsule_rule":"abandoned"}', 'local', '%1', '100:200')`, old)
		return err
	})
	data := dataOf(t, env.do(t, "POST", "/api/workflow/staleness-check", "", nil))
	if data["checked"] != float64(1) || data["alerted"] != float64(1) || data["tmuxSourceOk"] != true {
		t.Fatalf("data = %v", data)
	}
	data = dataOf(t, env.do(t, "POST", "/api/workflow/staleness-check", "", nil))
	if data["alerted"] != float64(0) {
		t.Fatalf("dedup data = %v", data)
	}
	env.write(t, func(tx *db.Tx) error {
		_, err := tx.ExecContext(context.Background(), "DELETE FROM workflow_events WHERE emitter = 'jaxos'")
		return err
	})
	if err := db.SetAfk(context.Background(), env.handle.Writer(), false, env.now); err != nil {
		t.Fatal(err)
	}
	data = dataOf(t, env.do(t, "POST", "/api/workflow/staleness-check", "", nil))
	if data["alerted"] != float64(0) {
		t.Fatalf("afk off data = %v", data)
	}
	resp := decodeBody(t, env.do(t, "POST", "/api/workflow/staleness-check", "", map[string]string{"Sec-Fetch-Site": "cross-site"}))
	if resp["error"] != "cross-site request blocked" {
		t.Fatalf("csrf = %v", resp)
	}
}
