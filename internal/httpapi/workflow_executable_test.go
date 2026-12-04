package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

func writeTestExecutable(t *testing.T, path string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

type inspectionProcFake struct {
	stats    map[int]string
	children map[int][]int
	cmdline  map[int][]string
	cwd      map[int]string
	exe      map[int]string
}

func newInspectionProcFake() *inspectionProcFake {
	return &inspectionProcFake{
		stats:    map[int]string{},
		children: map[int][]int{},
		cmdline:  map[int][]string{},
		cwd:      map[int]string{},
		exe:      map[int]string{},
	}
}

func (f *inspectionProcFake) add(pid int, argv []string, exe, cwd string) {
	f.stats[pid] = fmt.Sprintf("%d (jaxos) S %s 777", pid, strings.Repeat("0 ", 18))
	f.cmdline[pid] = argv
	f.exe[pid] = exe
	f.cwd[pid] = cwd
}

func (f *inspectionProcFake) Stat(pid int) (string, bool) {
	value, ok := f.stats[pid]
	return value, ok
}
func (f *inspectionProcFake) Children(pid int) ([]int, bool) {
	value, ok := f.children[pid]
	return value, ok
}
func (f *inspectionProcFake) Cmdline(pid int) ([]string, bool) {
	value, ok := f.cmdline[pid]
	return value, ok
}
func (f *inspectionProcFake) Cwd(pid int) (string, bool) { value, ok := f.cwd[pid]; return value, ok }
func (f *inspectionProcFake) Exe(pid int) (string, bool) { value, ok := f.exe[pid]; return value, ok }

func seedInspectionRun(t *testing.T, project, runID string) {
	t.Helper()
	writeHTTPFile(t, filepath.Join(project, ".jax-os", "status.md"), "---\nproject: proj\nstage: build\n---\n")
	writeHTTPFile(t, filepath.Join(project, ".local", "runs", runID, "manifest.json"),
		`{"run_id":"`+runID+`","project":"proj","repo":"`+project+`","kind":"build","role":"builder","branch":"feat/x"}`)
	writeHTTPFile(t, filepath.Join(project, ".local", "reports", runID+".md"), "report")
}

func insertHTTPRunWithSession(t *testing.T, env *testEnv, runID, session string) int64 {
	t.Helper()
	row, err := db.InsertWorkflowEvent(context.Background(), env.handle.Writer(), core.IngressEvent{
		RunID: &runID, Project: "proj", Role: "builder", Type: "run-started",
		Source: "deterministic", Emitter: "wrapper",
		Payload: map[string]any{"phase": "wave2c", "target": "feat/x", "kind": "build", "session": session},
	}, true, true, env.now)
	if err != nil {
		t.Fatal(err)
	}
	return row.ID
}

func inspectionRowsOf(t *testing.T, env *testEnv, selectors ...string) []map[string]any {
	t.Helper()
	query := ""
	for _, selector := range selectors {
		query += "r=" + url.QueryEscape(selector) + "&"
	}
	body := decodeBody(t, env.do(t, "GET", "/api/executions/inspection?"+query, "", nil))
	if body["ok"] != true {
		t.Fatalf("inspection body = %v", body)
	}
	raw, ok := body["data"].([]any)
	if !ok {
		t.Fatalf("inspection data = %v", body)
	}
	rows := make([]map[string]any, 0, len(raw))
	for _, item := range raw {
		rows = append(rows, item.(map[string]any))
	}
	return rows
}

func workerOf(t *testing.T, row map[string]any) map[string]any {
	t.Helper()
	worker, ok := row["observation"].(map[string]any)
	if !ok {
		t.Fatalf("row observation = %v", row)
	}
	return worker
}

func TestWorkflowFallbackExecutableSharedByActionsAndInspection(t *testing.T) {
	fallback := writeTestExecutable(t, filepath.Join(t.TempDir(), "bin", "jaxos"))
	var files []string
	env := newTestEnv(t, func(opts *Options) {
		opts.WorkflowExecutableFn = func() (string, error) { return "", errors.New("executable unavailable") }
		opts.WorkflowLookPath = func(name string) (string, error) {
			if name != "jaxos" {
				t.Fatalf("lookPath name = %q", name)
			}
			return fallback, nil
		}
		opts.WorkflowRunner = func(_ context.Context, file string, _ []string, _ workflow.SpawnOptions) workflow.ChildResult {
			files = append(files, file)
			code := 0
			return workflow.ChildResult{OK: true, ExitCode: &code, StdoutTail: "aaaaaaaaaaaa\n"}
		}
	})
	dataOf(t, env.do(t, "POST", "/api/workflow/cancel", `{"run_id":"aaaaaaaaaaaa"}`, nil))
	project := setupDispatchProject(t, env)
	body := `{"project":"proj","command":"build","plan":"plan.md","phase":"wave2c","branch":"feat/x","whitelist":"internal/","verify":"go test ./..."}`
	dataOf(t, env.do(t, "POST", "/api/workflow/dispatch", body, nil))
	if len(files) != 2 || files[0] != fallback || files[1] != fallback {
		t.Fatalf("action executables = %v, want %q", files, fallback)
	}

	runID := "111111111111"
	seedInspectionRun(t, project, runID)
	startID := insertHTTPRunWithSession(t, env, runID, "agent")
	manifest := filepath.Join(project, ".local", "runs", runID, "manifest.json")
	proc := newInspectionProcFake()
	proc.add(100, []string{fallback, "flow", "--run-worker", manifest}, fallback, project)
	env.srv.inspectionTmux = func(context.Context) (string, error) { return "%1 100 agent\n", nil }
	env.srv.inspectionProc = proc
	rows := inspectionRowsOf(t, env, fmt.Sprintf("proj|%s|%d", runID, startID))
	if got := workerOf(t, rows[0])["status"]; got != "observed" {
		t.Fatalf("worker status = %v, want observed", got)
	}
}

func TestWorkflowExecutableUnavailableIsHermetic(t *testing.T) {
	fail := errors.New("executable unavailable")
	env := newTestEnv(t, func(opts *Options) {
		opts.WorkflowExecutableFn = func() (string, error) { return "", fail }
		opts.WorkflowLookPath = func(string) (string, error) { return "", fail }
	})
	project := setupDispatchProject(t, env)
	resp := decodeBody(t, env.do(t, "POST", "/api/workflow/cancel", `{"run_id":"aaaaaaaaaaaa"}`, nil))
	if resp["ok"] != false || resp["error"] != "jaxflow executable unavailable" {
		t.Fatalf("cancel = %v", resp)
	}
	body := `{"project":"proj","command":"build","plan":"plan.md","phase":"wave2c","branch":"feat/x","whitelist":"internal/","verify":"go test ./..."}`
	resp = decodeBody(t, env.do(t, "POST", "/api/workflow/dispatch", body, nil))
	if resp["ok"] != false || resp["error"] != "jaxflow executable unavailable" {
		t.Fatalf("dispatch = %v", resp)
	}
	if got := mutationCount(t, env, "workflow-cancel") + mutationCount(t, env, "workflow-dispatch"); got != 0 {
		t.Fatalf("unexpected mutation rows = %d", got)
	}

	runID := "111111111111"
	seedInspectionRun(t, project, runID)
	startID := insertHTTPRunWithSession(t, env, runID, "agent")
	env.srv.inspectionTmux = func(context.Context) (string, error) { return "%1 100 agent\n", nil }
	env.srv.inspectionProc = newInspectionProcFake()
	rows := inspectionRowsOf(t, env, fmt.Sprintf("proj|%s|%d", runID, startID))
	if got := workerOf(t, rows[0])["warning"]; got != "launcher-unverified" {
		t.Fatalf("worker warning = %v, want launcher-unverified", got)
	}
}

func TestWorkflowRelativeExecutableResolvesAgainstServerCWD(t *testing.T) {
	serverDir := t.TempDir()
	t.Chdir(serverDir)
	binDir := filepath.Join(serverDir, "bin")
	jaxosExe := writeTestExecutable(t, filepath.Join(binDir, "jaxos"))
	aliasExe := filepath.Join(binDir, "jaxflow")
	if err := os.Symlink(jaxosExe, aliasExe); err != nil {
		t.Fatal(err)
	}

	var dispatchedFile string
	var dispatchedArgs []string
	jaxosEnv := newTestEnv(t, func(opts *Options) {
		opts.WorkflowExecutable = "./bin/jaxos"
		opts.WorkflowRunner = func(_ context.Context, file string, args []string, _ workflow.SpawnOptions) workflow.ChildResult {
			dispatchedFile = file
			dispatchedArgs = args
			return workflow.ChildResult{OK: true, StdoutTail: "aaaaaaaaaaaa\n"}
		}
	})
	project := setupDispatchProject(t, jaxosEnv)
	body := `{"project":"proj","command":"build","plan":"plan.md","phase":"wave2c","branch":"feat/x","whitelist":"internal/","verify":"go test ./..."}`
	dataOf(t, jaxosEnv.do(t, "POST", "/api/workflow/dispatch", body, nil))
	if dispatchedFile != jaxosExe || len(dispatchedArgs) == 0 || dispatchedArgs[0] != "flow" {
		t.Fatalf("dispatch file = %q args = %v", dispatchedFile, dispatchedArgs)
	}
	runID := "111111111111"
	seedInspectionRun(t, project, runID)
	startID := insertHTTPRunWithSession(t, jaxosEnv, runID, "agent")
	manifest := filepath.Join(project, ".local", "runs", runID, "manifest.json")
	proc := newInspectionProcFake()
	proc.add(100, []string{jaxosExe, "flow", "--run-worker", manifest}, jaxosExe, project)
	jaxosEnv.srv.inspectionTmux = func(context.Context) (string, error) { return "%1 100 agent\n", nil }
	jaxosEnv.srv.inspectionProc = proc
	rows := inspectionRowsOf(t, jaxosEnv, fmt.Sprintf("proj|%s|%d", runID, startID))
	if got := workerOf(t, rows[0])["status"]; got != "observed" {
		t.Fatalf("jaxos worker status = %v, want observed", got)
	}

	var cancelFile string
	var cancelArgs []string
	aliasEnv := newTestEnv(t, func(opts *Options) {
		opts.WorkflowExecutable = "./bin/jaxflow"
		opts.WorkflowRunner = func(_ context.Context, file string, args []string, _ workflow.SpawnOptions) workflow.ChildResult {
			cancelFile = file
			cancelArgs = args
			return workflow.ChildResult{OK: true}
		}
	})
	dataOf(t, aliasEnv.do(t, "POST", "/api/workflow/cancel", `{"run_id":"aaaaaaaaaaaa"}`, nil))
	if cancelFile != aliasExe || len(cancelArgs) != 2 || cancelArgs[0] != "cancel" {
		t.Fatalf("cancel file = %q args = %v", cancelFile, cancelArgs)
	}

	project2 := setupDispatchProject(t, aliasEnv)
	firstID := "111111111111"
	secondID := "222222222222"
	seedInspectionRun(t, project2, firstID)
	seedInspectionRun(t, project2, secondID)
	firstStart := insertHTTPRunWithSession(t, aliasEnv, firstID, "agent-a")
	secondStart := insertHTTPRunWithSession(t, aliasEnv, secondID, "agent-b")
	firstManifest := filepath.Join(project2, ".local", "runs", firstID, "manifest.json")
	secondManifest := filepath.Join(project2, ".local", "runs", secondID, "manifest.json")
	proc2 := newInspectionProcFake()
	proc2.add(100, []string{jaxosExe, "flow", "--run-worker", firstManifest}, jaxosExe, project2)
	proc2.add(200, []string{aliasExe, "--run-worker", secondManifest}, aliasExe, project2)
	aliasEnv.srv.inspectionTmux = func(context.Context) (string, error) {
		return "%1 100 agent-a\n%2 200 agent-b\n", nil
	}
	aliasEnv.srv.inspectionProc = proc2
	rows = inspectionRowsOf(t, aliasEnv,
		fmt.Sprintf("proj|%s|%d", firstID, firstStart),
		fmt.Sprintf("proj|%s|%d", secondID, secondStart))
	if len(rows) != 2 {
		t.Fatalf("rows = %v", rows)
	}
	for _, row := range rows {
		if got := workerOf(t, row)["status"]; got != "observed" {
			t.Fatalf("alias worker status = %v, want observed", got)
		}
	}
}
