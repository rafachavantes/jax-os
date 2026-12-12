package httpapi

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/flow"
)

func ragBaseSettings(t *testing.T, jaxosHome, reposRoot string) {
	t.Helper()
	writeSettingsFile(t, jaxosHome, fmt.Sprintf(`{"reposRoot":%q}`, reposRoot))
}

func TestWorkflowCheckpointRestoreInjectedOutcomes(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		validID := strings.Repeat("a", 40)
		var gotRunID, gotRef string
		env := newTestEnv(t, func(opts *Options) {
			opts.CheckpointRestore = func(runID, ref string) (flow.CheckpointRestoreResult, error) {
				gotRunID, gotRef = runID, ref
				return flow.CheckpointRestoreResult{
					RootRunID: runID, Ref: "refs/jaxos/checkpoints/" + runID + "/1",
					CommitSHA: validID, Worktree: "/repos/control-feat-x", Branch: "feat/x",
				}, nil
			}
		})
		data := dataOf(t, env.do(t, "POST", "/api/workflow/checkpoints/restore",
			`{"run_id":"aaaaaaaaaaaa","ref":"`+validID+`"}`, nil))
		if gotRunID != "aaaaaaaaaaaa" || gotRef != validID {
			t.Fatalf("effect args = %q %q", gotRunID, gotRef)
		}
		if data["root_run_id"] != "aaaaaaaaaaaa" || data["worktree"] != "/repos/control-feat-x" ||
			data["commit_sha"] != validID || data["branch"] != "feat/x" {
			t.Fatalf("data = %v", data)
		}
		rows := mutationRows(t, env, "checkpoint-restore")
		if len(rows) != 1 || rows[0]["outcome"] != "done" || rows[0]["ok"] != true ||
			rows[0]["root_run_id"] != "aaaaaaaaaaaa" || rows[0]["ref"] != "refs/jaxos/checkpoints/aaaaaaaaaaaa/1" {
			t.Fatalf("audit rows = %v", rows)
		}
	})

	t.Run("refusal carries hint", func(t *testing.T) {
		env := newTestEnv(t, func(opts *Options) {
			opts.CheckpointRestore = func(runID, ref string) (flow.CheckpointRestoreResult, error) {
				return flow.CheckpointRestoreResult{}, flow.Refuse("checkpoint-run-active", "hint: wait for the run")
			}
		})
		body := decodeBody(t, env.do(t, "POST", "/api/workflow/checkpoints/restore",
			`{"run_id":"aaaaaaaaaaaa","ref":"`+strings.Repeat("a", 40)+`"}`, nil))
		if body["ok"] != false || body["effect"] != "not-applied" || body["error"] != "checkpoint-run-active" ||
			body["hint"] != "hint: wait for the run" {
			t.Fatalf("body = %v", body)
		}
		rows := mutationRows(t, env, "checkpoint-restore")
		if len(rows) != 1 || rows[0]["outcome"] != "failed" || rows[0]["ok"] != false ||
			rows[0]["error"] != "checkpoint-run-active" {
			t.Fatalf("audit rows = %v", rows)
		}
	})

	t.Run("post-write error is unconfirmed", func(t *testing.T) {
		env := newTestEnv(t, func(opts *Options) {
			opts.CheckpointRestore = func(runID, ref string) (flow.CheckpointRestoreResult, error) {
				return flow.CheckpointRestoreResult{}, errors.New("partial restore")
			}
		})
		body := decodeBody(t, env.do(t, "POST", "/api/workflow/checkpoints/restore",
			`{"run_id":"aaaaaaaaaaaa","ref":"`+strings.Repeat("a", 40)+`"}`, nil))
		if body["ok"] != false || body["effect"] != "unconfirmed" {
			t.Fatalf("body = %v", body)
		}
		rows := mutationRows(t, env, "checkpoint-restore")
		if len(rows) != 1 || rows[0]["outcome"] != "abandoned" {
			t.Fatalf("audit rows = %v", rows)
		}
	})

	t.Run("invalid payloads never invoke the effect", func(t *testing.T) {
		calls := 0
		env := newTestEnv(t, func(opts *Options) {
			opts.CheckpointRestore = func(runID, ref string) (flow.CheckpointRestoreResult, error) {
				calls++
				return flow.CheckpointRestoreResult{}, nil
			}
		})
		cases := []struct {
			name    string
			body    string
			headers map[string]string
		}{
			{"non object", `[]`, nil},
			{"bad run id", `{"run_id":"nope","ref":"` + strings.Repeat("a", 40) + `"}`, nil},
			{"malformed ref range", `{"run_id":"aaaaaaaaaaaa","ref":"1..2"}`, nil},
			{"malformed ref number", `{"run_id":"aaaaaaaaaaaa","ref":"1"}`, nil},
			{"malformed ref short hex", `{"run_id":"aaaaaaaaaaaa","ref":"` + strings.Repeat("a", 12) + `"}`, nil},
			{"cross site", `{"run_id":"aaaaaaaaaaaa","ref":"` + strings.Repeat("a", 40) + `"}`, map[string]string{"Sec-Fetch-Site": "cross-site"}},
		}
		for _, tc := range cases {
			rec := env.do(t, "POST", "/api/workflow/checkpoints/restore", tc.body, tc.headers)
			body := decodeBody(t, rec)
			if body["ok"] != false {
				t.Fatalf("%s accepted: %v", tc.name, body)
			}
		}
		if calls != 0 {
			t.Fatalf("effect invoked %d times", calls)
		}
		if rows := mutationRows(t, env, "checkpoint-restore"); len(rows) != 0 {
			t.Fatalf("mutation rows recorded: %v", rows)
		}
	})
}

func gitCheckpointTest(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(),
		"GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null",
		"GIT_AUTHOR_NAME=test", "GIT_AUTHOR_EMAIL=test@example.invalid",
		"GIT_COMMITTER_NAME=test", "GIT_COMMITTER_EMAIL=test@example.invalid")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

type checkpointHTTPFixture struct {
	env      *testEnv
	repo     string
	worktree string
	runID    string
	commit   string
}

func newCheckpointHTTPFixture(t *testing.T) *checkpointHTTPFixture {
	t.Helper()
	root := t.TempDir()
	reposRoot := filepath.Join(root, "repos")
	repo := filepath.Join(reposRoot, "control")
	if err := os.MkdirAll(repo, 0o700); err != nil {
		t.Fatal(err)
	}
	gitCheckpointTest(t, repo, "init", "-q", "-b", "main")
	if err := os.WriteFile(filepath.Join(repo, ".gitignore"), []byte(".local/\n.jax-os/\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "tracked.txt"), []byte("base\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gitCheckpointTest(t, repo, "add", ".")
	gitCheckpointTest(t, repo, "commit", "-qm", "base")
	worktree := filepath.Join(reposRoot, "proj-feat-x")
	gitCheckpointTest(t, repo, "worktree", "add", "-q", "-b", "feat/x", worktree, "main")

	handle, err := db.OpenFile(context.Background(), filepath.Join(root, "jaxos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = handle.Close() })
	env := &testEnv{
		handle:    handle,
		jaxosHome: filepath.Join(root, "jaxos"),
		userHome:  filepath.Join(root, "home"),
		now:       time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC),
	}
	ragBaseSettings(t, env.jaxosHome, reposRoot)
	env.srv = New(Options{
		DB: handle, JaxosHome: env.jaxosHome, UserHome: env.userHome,
		LookupEnv: func(string) (string, bool) { return "", false },
		Now:       func() time.Time { return env.now },
		Cores:     func() int { return 2 },
		Hostname:  func() (string, error) { return "testhost", nil },
	})

	runID := "aaaaaaaaaaaa"
	insert := func(role, kind string, at time.Time, payload map[string]any) {
		t.Helper()
		if _, err := db.InsertWorkflowEvent(context.Background(), handle.Writer(), core.IngressEvent{
			RunID: &runID, Project: "proj", Role: role, Type: kind,
			Source: "deterministic", Emitter: "wrapper", Payload: payload,
		}, false, false, at); err != nil {
			t.Fatal(err)
		}
	}
	insert("builder", "run-started", env.now, map[string]any{
		"kind": "build", "runtime": "opencode-builder", "requested_profile": "default",
		"repo": repo, "target": "feat/x", "root_build_run_id": runID, "session": "",
	})
	insert("builder", "run-finished", env.now, map[string]any{"result": "failure", "contract_status": "ok"})

	// One checkpoint commit containing only foo.txt.
	head := gitCheckpointTest(t, repo, "rev-parse", "HEAD")
	if err := os.WriteFile(filepath.Join(worktree, "foo.txt"), []byte("alpha\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gitCheckpointTest(t, worktree, "add", "foo.txt")
	tree := gitCheckpointTest(t, worktree, "write-tree")
	message := "jaxos checkpoint 1 (pre)\n\nJaxos-Checkpoint-Version: 1\n" +
		"Jaxos-Root-Run-Id: " + runID + "\nJaxos-Run-Id: " + runID + "\n" +
		"Jaxos-Stage: pre\nJaxos-Branch: feat/x\nJaxos-Base-Sha: " + head + "\nJaxos-Head-Sha: " + head + "\n"
	commit := gitCheckpointTest(t, repo, "-c", "commit.gpgsign=false", "commit-tree", tree, "-p", head, "-m", message)
	gitCheckpointTest(t, repo, "update-ref", "refs/jaxos/checkpoints/"+runID+"/1", commit)

	// Diverge the worktree after the checkpoint.
	if err := os.WriteFile(filepath.Join(worktree, "tracked.txt"), []byte("later\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(worktree, "later-only.txt"), []byte("later\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return &checkpointHTTPFixture{env: env, repo: repo, worktree: worktree, runID: runID, commit: commit}
}

func TestWorkflowCheckpointRestoreEndToEnd(t *testing.T) {
	fixture := newCheckpointHTTPFixture(t)
	data := dataOf(t, fixture.env.do(t, "POST", "/api/workflow/checkpoints/restore",
		`{"run_id":"`+fixture.runID+`","ref":"`+fixture.commit+`"}`, nil))
	if data["root_run_id"] != fixture.runID || data["branch"] != "feat/x" ||
		data["worktree"] != fixture.worktree {
		t.Fatalf("data = %v", data)
	}
	if content, err := os.ReadFile(filepath.Join(fixture.worktree, "tracked.txt")); err != nil || string(content) != "base\n" {
		t.Fatalf("tracked.txt = %q err=%v", content, err)
	}
	if content, err := os.ReadFile(filepath.Join(fixture.worktree, "foo.txt")); err != nil || string(content) != "alpha\n" {
		t.Fatalf("foo.txt = %q err=%v", content, err)
	}
	if _, err := os.Lstat(filepath.Join(fixture.worktree, "later-only.txt")); !os.IsNotExist(err) {
		t.Fatal("later-only.txt survived the restore")
	}
	rows := mutationRows(t, fixture.env, "checkpoint-restore")
	if len(rows) != 1 || rows[0]["outcome"] != "done" || rows[0]["root_run_id"] != fixture.runID ||
		strOf(rows[0]["commit_sha"]) == "" || strOf(rows[0]["worktree"]) != fixture.worktree {
		t.Fatalf("audit rows = %v", rows)
	}
	if head := gitCheckpointTest(t, fixture.worktree, "rev-parse", "HEAD"); head == "" {
		t.Fatal("HEAD unreadable after restore")
	}
	if out := gitCheckpointTest(t, fixture.worktree, "diff", "--cached", "--name-only"); out != "" {
		t.Fatalf("real index not aligned with HEAD: %q", out)
	}
}

func strOf(value any) string {
	text, _ := value.(string)
	return text
}
