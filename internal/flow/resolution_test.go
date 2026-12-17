package flow

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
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

func TestLoosePathResolution(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(root, "target")
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("target", filepath.Join(root, "rel-link")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, filepath.Join(root, "abs-link")); err != nil {
		t.Fatal(err)
	}
	missingTarget := filepath.Join(root, "missing-target")
	if err := os.Symlink(missingTarget, filepath.Join(root, "dangling")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("b", filepath.Join(root, "a")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("a", filepath.Join(root, "b")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "file.txt"), []byte("data\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "relative link with missing suffix",
			in:   filepath.Join(root, "rel-link", "missing", "suffix"),
			want: filepath.Join(target, "missing", "suffix"),
		},
		{
			name: "absolute link with missing suffix",
			in:   filepath.Join(root, "abs-link", "missing"),
			want: filepath.Join(target, "missing"),
		},
		{
			name: "dangling link resolves to missing target",
			in:   filepath.Join(root, "dangling"),
			want: missingTarget,
		},
		{
			name: "missing path below regular file stays appended",
			in:   filepath.Join(root, "file.txt", "below"),
			want: filepath.Join(root, "file.txt", "below"),
		},
		{
			name: "two-link cycle stops after 41 expansions",
			in:   filepath.Join(root, "a"),
			want: filepath.Join(root, "b"),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ResolveLoose(tc.in); got != tc.want {
				t.Fatalf("ResolveLoose(%q) = %q, want %q", tc.in, got, tc.want)
			}
			if got := core.ResolveLoosePath(tc.in); got != tc.want {
				t.Fatalf("core.ResolveLoosePath(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}

	t.Run("link to outside directory fails containment", func(t *testing.T) {
		outside, err := filepath.EvalSymlinks(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		link := filepath.Join(root, "escape")
		if err := os.Symlink(outside, link); err != nil {
			t.Fatal(err)
		}
		if Contained(link, root) {
			t.Fatalf("Contained(%q, %q) = true, want false", link, root)
		}
		if Contained(filepath.Join(link, "child"), root) {
			t.Fatalf("Contained(%q, %q) = true, want false", filepath.Join(link, "child"), root)
		}
	})
}

func TestGitPathResolution(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	realDir := filepath.Join(root, "real", "gitdir")
	if err := os.MkdirAll(realDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("real", filepath.Join(root, "alias")); err != nil {
		t.Fatal(err)
	}

	indexArgv := []string{"git", "rev-parse", "--git-path", "index"}
	probes := []struct {
		name string
		argv []string
		call func(e *Env, dir string) (string, bool)
	}{
		{
			name: "gitCommonDir",
			argv: []string{"git", "rev-parse", "--git-common-dir"},
			call: gitCommonDir,
		},
		{
			name: "gitDirResolved",
			argv: []string{"git", "rev-parse", "--git-dir"},
			call: gitDirResolved,
		},
		{
			name: "gitPathResolved",
			argv: indexArgv,
			call: func(e *Env, dir string) (string, bool) {
				return gitPathResolved(e, dir, "index")
			},
		},
	}
	cases := []struct {
		name string
		res  RunResult
		want string
		ok   bool
	}{
		{
			name: "padded relative path through symlink",
			res:  RunResult{Code: 0, Stdout: "  alias/gitdir  \n"},
			want: realDir,
			ok:   true,
		},
		{
			name: "padded absolute path through symlink",
			res:  RunResult{Code: 0, Stdout: "  " + filepath.Join(root, "alias", "gitdir") + "  \n"},
			want: realDir,
			ok:   true,
		},
		{
			name: "blank success",
			res:  RunResult{Code: 0, Stdout: "   \n"},
		},
		{
			name: "failure with nonblank stdout",
			res:  RunResult{Code: 1, Stdout: "alias/gitdir\n"},
		},
	}
	for _, probe := range probes {
		for _, tc := range cases {
			t.Run(probe.name+"/"+tc.name, func(t *testing.T) {
				e, _, _ := testEnv(t)
				finish := installScriptedRun(t, e, root, []scriptedCall{{argv: probe.argv, res: tc.res}})
				got, ok := probe.call(e, root)
				finish()
				if got != tc.want || ok != tc.ok {
					t.Fatalf("got (%q, %v), want (%q, %v)", got, ok, tc.want, tc.ok)
				}
			})
		}
	}

	t.Run("linked worktree validation", func(t *testing.T) {
		h := newCheckpointHarness(t)
		repoGit, repoOK := gitDirResolved(h.e, h.repo)
		wtGit, wtOK := gitDirResolved(h.e, h.worktree)
		if !repoOK || !wtOK || repoGit == wtGit {
			t.Fatalf("local git dirs: repo=(%q, %v) worktree=(%q, %v), want distinct", repoGit, repoOK, wtGit, wtOK)
		}
		repoCommon, repoCommonOK := gitCommonDir(h.e, h.repo)
		wtCommon, wtCommonOK := gitCommonDir(h.e, h.worktree)
		if !repoCommonOK || !wtCommonOK || repoCommon != wtCommon {
			t.Fatalf("common git dirs: repo=(%q, %v) worktree=(%q, %v), want equal", repoCommon, repoCommonOK, wtCommon, wtCommonOK)
		}
		const failCode = "checkpoint-capture-failed"
		if err := validateGitDirsContained(h.e, h.root, h.repo, h.worktree, false, failCode); err != nil {
			t.Fatalf("valid linked worktree refused: %v", err)
		}

		original := h.e.Run
		other := filepath.Join(h.root, "other-common")
		if err := os.MkdirAll(other, 0o755); err != nil {
			t.Fatal(err)
		}
		h.e.Run = func(argv []string, cwd string) RunResult {
			if cwd == h.worktree && slices.Equal(argv, []string{"git", "rev-parse", "--git-common-dir"}) {
				return RunResult{Code: 0, Stdout: other + "\n"}
			}
			return original(argv, cwd)
		}
		err := validateGitDirsContained(h.e, h.root, h.repo, h.worktree, false, failCode)
		requireRefusal(t, err, failCode)
		h.e.Run = original
	})

	t.Run("worktree-index-symlink-escape", func(t *testing.T) {
		h := newCheckpointHarness(t)
		outside, err := filepath.EvalSymlinks(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		target := filepath.Join(outside, "index")
		if err := os.WriteFile(target, []byte("index\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		link := filepath.Join(h.root, "index-link")
		if err := os.Symlink(target, link); err != nil {
			t.Fatal(err)
		}
		original := h.e.Run
		h.e.Run = func(argv []string, cwd string) RunResult {
			if cwd == h.worktree && slices.Equal(argv, indexArgv) {
				return RunResult{Code: 0, Stdout: link + "\n"}
			}
			return original(argv, cwd)
		}
		const failCode = "checkpoint-index-probe-failed"
		err = validateGitDirsContained(h.e, h.root, h.repo, h.worktree, false, failCode)
		requireRefusal(t, err, "path-outside-allowlist")
	})
}
