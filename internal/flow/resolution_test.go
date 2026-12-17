package flow

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var (
	originHeadArgv    = []string{"git", "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"}
	showRefMainArgv   = []string{"git", "show-ref", "--verify", "--quiet", "refs/heads/main"}
	showRefMasterArgv = []string{"git", "show-ref", "--verify", "--quiet", "refs/heads/master"}

	testBaseSHA = strings.Repeat("a1", 20)
	testBlobSHA = strings.Repeat("b2", 20)
)

type scriptedCall struct {
	argv  []string
	res   RunResult
	check func()
}

type recordedCall struct {
	argv []string
	cwd  string
}

func installScriptedRun(t *testing.T, e *Env, wantCwd string, script []scriptedCall) func() []recordedCall {
	t.Helper()
	original := e.Run
	var calls []recordedCall
	e.Run = func(argv []string, cwd string) RunResult {
		calls = append(calls, recordedCall{argv: append([]string(nil), argv...), cwd: cwd})
		index := len(calls) - 1
		if index >= len(script) {
			t.Fatalf("unexpected command %d: %v in %q", index, argv, cwd)
			return RunResult{Code: -1}
		}
		step := script[index]
		if cwd != wantCwd {
			t.Fatalf("command %d cwd = %q, want %q", index, cwd, wantCwd)
		}
		if !slices.Equal(argv, step.argv) {
			t.Fatalf("command %d = %v, want %v", index, argv, step.argv)
		}
		if step.check != nil {
			step.check()
		}
		return step.res
	}
	return func() []recordedCall {
		e.Run = original
		if len(calls) != len(script) {
			t.Fatalf("ran %d commands, want %d: %v", len(calls), len(script), calls)
		}
		return calls
	}
}

func TestBranchResolution(t *testing.T) {
	cases := []struct {
		name       string
		origin     RunResult
		mainCode   int
		masterCode int
		want       string
		wantArgs   [][]string
	}{
		{
			name:     "padded origin ref",
			origin:   RunResult{Code: 0, Stdout: "  refs/remotes/origin/develop  \n"},
			want:     "develop",
			wantArgs: [][]string{originHeadArgv},
		},
		{
			name:     "nested origin known truncation defect",
			origin:   RunResult{Code: 0, Stdout: "refs/remotes/origin/release/v1\n"},
			want:     "v1",
			wantArgs: [][]string{originHeadArgv},
		},
		{
			name:       "blank origin success falls back to local main",
			origin:     RunResult{Code: 0, Stdout: " \n"},
			mainCode:   0,
			masterCode: 1,
			want:       "main",
			wantArgs:   [][]string{originHeadArgv, showRefMainArgv},
		},
		{
			name:       "failed origin with misleading stdout uses master",
			origin:     RunResult{Code: 1, Stdout: "refs/remotes/origin/bogus\n"},
			mainCode:   1,
			masterCode: 0,
			want:       "master",
			wantArgs:   [][]string{originHeadArgv, showRefMainArgv, showRefMasterArgv},
		},
		{
			name:       "failed origin and no local branches returns main",
			origin:     RunResult{Code: 1},
			mainCode:   1,
			masterCode: 1,
			want:       "main",
			wantArgs:   [][]string{originHeadArgv, showRefMainArgv, showRefMasterArgv},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			script := make([]scriptedCall, 0, len(tc.wantArgs))
			for _, argv := range tc.wantArgs {
				call := scriptedCall{argv: argv}
				switch {
				case slices.Equal(argv, originHeadArgv):
					call.res = tc.origin
				case slices.Equal(argv, showRefMainArgv):
					call.res = RunResult{Code: tc.mainCode}
				case slices.Equal(argv, showRefMasterArgv):
					call.res = RunResult{Code: tc.masterCode}
				}
				script = append(script, call)
			}

			t.Run("DefaultBranch", func(t *testing.T) {
				e, _, _ := testEnv(t)
				repo := filepath.Join(e.AllowlistRoot, "branch-repo")
				if err := os.MkdirAll(repo, 0o755); err != nil {
					t.Fatal(err)
				}
				finish := installScriptedRun(t, e, repo, script)
				got := DefaultBranch(e, repo)
				finish()
				if got != tc.want {
					t.Fatalf("DefaultBranch = %q, want %q", got, tc.want)
				}
			})

			t.Run("resolveDeliveryTarget", func(t *testing.T) {
				e, _, _ := testEnv(t)
				repo := filepath.Join(e.AllowlistRoot, "branch-repo")
				if err := os.MkdirAll(repo, 0o755); err != nil {
					t.Fatal(err)
				}
				finish := installScriptedRun(t, e, repo, script)
				target, noPreset, preset, err := resolveDeliveryTarget(e, repo)
				finish()
				if err != nil || target != tc.want || !noPreset || preset != "" {
					t.Fatalf("got (%q, %v, %q, %v), want (%q, true, \"\", nil)", target, noPreset, preset, err, tc.want)
				}
			})
		})
	}

	t.Run("explicit delivery target skips git probes", func(t *testing.T) {
		e, _, _ := testEnv(t)
		repo := filepath.Join(e.AllowlistRoot, "explicit-repo")
		policy := "## Deploy policy\n\n**Preset: `single-branch`**\n- Delivery target: `main`\n\n" +
			"```markdown\n**Preset: `direct`**\n```\n\n## Threat model\n"
		writeFlowAgents(t, repo, policy)
		finish := installScriptedRun(t, e, repo, nil)
		target, noPreset, preset, err := resolveDeliveryTarget(e, repo)
		finish()
		if err != nil || target != "main" || noPreset || preset != "single-branch" {
			t.Fatalf("got (%q, %v, %q, %v), want (\"main\", false, \"single-branch\", nil)", target, noPreset, preset, err)
		}
	})
}

func TestBuildBaseResolution(t *testing.T) {
	policy := "## Deploy policy\n**Preset: `single-branch`**\n"
	branch := "feat/base"
	agentsTrackedArgv := []string{"git", "ls-files", "--error-unmatch", "--", "AGENTS.md"}
	agentsStatusArgv := []string{"git", "status", "--porcelain", "--untracked-files=no", "--", "AGENTS.md"}
	agentsBlobArgv := []string{"git", "hash-object", "--", "AGENTS.md"}
	originDevelop := RunResult{Code: 0, Stdout: "refs/remotes/origin/develop\n"}
	revParse := func(spec string) []string { return []string{"git", "rev-parse", "--verify", spec} }
	worktreeAdd := func(worktree, base string) []string {
		return []string{"git", "worktree", "add", "-b", branch, worktree, base}
	}

	t.Run("policy supplied base skips default lookup", func(t *testing.T) {
		e, _, _ := testEnv(t)
		repo := filepath.Join(e.AllowlistRoot, "policy-supplied")
		writeFlowAgents(t, repo, policy)
		finish := installScriptedRun(t, e, repo, []scriptedCall{
			{argv: agentsTrackedArgv, res: RunResult{Code: 0}},
			{argv: agentsStatusArgv, res: RunResult{Code: 0}},
			{argv: agentsBlobArgv, res: RunResult{Code: 0, Stdout: testBlobSHA + "\n"}},
			{argv: revParse(testBaseSHA + ":AGENTS.md"), res: RunResult{Code: 0, Stdout: testBlobSHA + "\n"}},
		})
		mode, base, err := agentsPolicyPreflight(e, repo, testBaseSHA)
		finish()
		if err != nil || mode != "tracked" || base != testBaseSHA {
			t.Fatalf("got (%q, %q, %v), want (\"tracked\", %q, nil)", mode, base, err, testBaseSHA)
		}
	})

	t.Run("policy empty base resolves default once", func(t *testing.T) {
		e, _, _ := testEnv(t)
		repo := filepath.Join(e.AllowlistRoot, "policy-default")
		writeFlowAgents(t, repo, policy)
		finish := installScriptedRun(t, e, repo, []scriptedCall{
			{argv: agentsTrackedArgv, res: RunResult{Code: 0}},
			{argv: originHeadArgv, res: originDevelop},
			{argv: revParse("develop^{commit}"), res: RunResult{Code: 0, Stdout: testBaseSHA + "\n"}},
			{argv: agentsStatusArgv, res: RunResult{Code: 0}},
			{argv: agentsBlobArgv, res: RunResult{Code: 0, Stdout: testBlobSHA + "\n"}},
			{argv: revParse(testBaseSHA + ":AGENTS.md"), res: RunResult{Code: 0, Stdout: testBlobSHA + "\n"}},
		})
		mode, base, err := agentsPolicyPreflight(e, repo, "")
		finish()
		if err != nil || mode != "tracked" || base != testBaseSHA {
			t.Fatalf("got (%q, %q, %v), want (\"tracked\", %q, nil)", mode, base, err, testBaseSHA)
		}
	})

	for _, fail := range []struct {
		name   string
		lookup RunResult
	}{
		{"policy malformed success", RunResult{Code: 0, Stdout: "not-a-sha\n"}},
		{"policy failed lookup with valid stdout", RunResult{Code: 1, Stdout: testBaseSHA + "\n"}},
	} {
		t.Run(fail.name, func(t *testing.T) {
			e, _, _ := testEnv(t)
			repo := filepath.Join(e.AllowlistRoot, "policy-invalid")
			writeFlowAgents(t, repo, policy)
			finish := installScriptedRun(t, e, repo, []scriptedCall{
				{argv: agentsTrackedArgv, res: RunResult{Code: 0}},
				{argv: originHeadArgv, res: originDevelop},
				{argv: revParse("develop^{commit}"), res: fail.lookup},
			})
			_, _, err := agentsPolicyPreflight(e, repo, "")
			finish()
			requireRefusal(t, err, "base-invalid")
		})
	}

	t.Run("reservation supplied base skips default lookup", func(t *testing.T) {
		e, _, _ := testEnv(t)
		repo := filepath.Join(e.AllowlistRoot, "reserve-supplied")
		if err := os.MkdirAll(repo, 0o755); err != nil {
			t.Fatal(err)
		}
		worktree := filepath.Join(e.AllowlistRoot, "wt-supplied")
		finish := installScriptedRun(t, e, repo, []scriptedCall{
			{argv: worktreeAdd(worktree, testBaseSHA), res: RunResult{Code: 0}},
		})
		base, err := reserveBuildWorktree(e, repo, worktree, branch, testBaseSHA)
		finish()
		if err != nil || base != testBaseSHA {
			t.Fatalf("got (%q, %v), want (%q, nil)", base, err, testBaseSHA)
		}
		if info, statErr := os.Stat(worktree); statErr != nil || !info.IsDir() {
			t.Fatalf("reserved worktree directory missing: %v", statErr)
		}
	})

	t.Run("reservation empty base resolves default once", func(t *testing.T) {
		e, _, _ := testEnv(t)
		repo := filepath.Join(e.AllowlistRoot, "reserve-default")
		if err := os.MkdirAll(repo, 0o755); err != nil {
			t.Fatal(err)
		}
		worktree := filepath.Join(e.AllowlistRoot, "wt-default")
		finish := installScriptedRun(t, e, repo, []scriptedCall{
			{argv: originHeadArgv, res: originDevelop},
			{argv: revParse("develop^{commit}"), res: RunResult{Code: 0, Stdout: testBaseSHA + "\n"}},
			{argv: worktreeAdd(worktree, testBaseSHA), res: RunResult{Code: 0}},
		})
		base, err := reserveBuildWorktree(e, repo, worktree, branch, "")
		finish()
		if err != nil || base != testBaseSHA {
			t.Fatalf("got (%q, %v), want (%q, nil)", base, err, testBaseSHA)
		}
	})

	for _, fail := range []struct {
		name   string
		lookup RunResult
	}{
		{"reservation malformed success", RunResult{Code: 0, Stdout: "not-a-sha\n"}},
		{"reservation failed lookup with valid stdout", RunResult{Code: 1, Stdout: testBaseSHA + "\n"}},
	} {
		t.Run(fail.name, func(t *testing.T) {
			e, _, _ := testEnv(t)
			repo := filepath.Join(e.AllowlistRoot, "reserve-invalid")
			if err := os.MkdirAll(repo, 0o755); err != nil {
				t.Fatal(err)
			}
			worktree := filepath.Join(e.AllowlistRoot, "wt-invalid")
			finish := installScriptedRun(t, e, repo, []scriptedCall{
				{argv: originHeadArgv, res: originDevelop},
				{
					argv: revParse("develop^{commit}"),
					res:  fail.lookup,
					check: func() {
						if info, statErr := os.Stat(worktree); statErr != nil || !info.IsDir() {
							t.Fatalf("worktree directory missing during lookup: %v", statErr)
						}
					},
				},
			})
			base, err := reserveBuildWorktree(e, repo, worktree, branch, "")
			finish()
			if base != "" {
				t.Fatalf("base = %q on refusal", base)
			}
			requireRefusal(t, err, "build failed: base-invalid")
			if _, statErr := os.Lstat(worktree); !os.IsNotExist(statErr) {
				t.Fatalf("worktree directory remains after failed lookup: %v", statErr)
			}
		})
	}

	t.Run("occupied path keeps sentinel without probes", func(t *testing.T) {
		e, _, _ := testEnv(t)
		repo := filepath.Join(e.AllowlistRoot, "reserve-occupied")
		if err := os.MkdirAll(repo, 0o755); err != nil {
			t.Fatal(err)
		}
		worktree := filepath.Join(e.AllowlistRoot, "wt-occupied")
		if err := os.MkdirAll(worktree, 0o755); err != nil {
			t.Fatal(err)
		}
		sentinel := filepath.Join(worktree, "sentinel.txt")
		if err := os.WriteFile(sentinel, []byte("keep\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		finish := installScriptedRun(t, e, repo, nil)
		base, err := reserveBuildWorktree(e, repo, worktree, branch, "")
		finish()
		if base != "" {
			t.Fatalf("base = %q on occupied path", base)
		}
		requireRefusal(t, err, "branch-exists")
		if data, readErr := os.ReadFile(sentinel); readErr != nil || string(data) != "keep\n" {
			t.Fatalf("sentinel = (%q, %v), want preserved", data, readErr)
		}
	})
}
