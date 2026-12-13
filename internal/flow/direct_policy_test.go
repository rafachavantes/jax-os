package flow

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/unix"
)

const flowDirectPolicy = "## Deploy policy\n\n**Preset: `direct`**\n"

func writeFlowAgents(t *testing.T, dir, content string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "AGENTS.md"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func newFlowGitRepo(t *testing.T, dir string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	gitTest(t, dir, "init", "-q", "-b", "main")
}

func requireRefusal(t *testing.T, err error, code string) {
	t.Helper()
	refusal, ok := asRefusal(err)
	if !ok || refusal.Code != code {
		t.Fatalf("err = %v, want refusal %q", err, code)
	}
}

func TestFlowReadSafeAgentsPolicy(t *testing.T) {
	e, _, _ := testEnv(t)
	allow := e.AllowlistRoot
	t.Run("outside allowlist", func(t *testing.T) {
		outside := t.TempDir()
		writeFlowAgents(t, outside, flowDirectPolicy)
		_, _, err := readSafeAgentsPolicy(e, outside)
		requireRefusal(t, err, "path-outside-allowlist")
	})
	t.Run("missing", func(t *testing.T) {
		root := filepath.Join(allow, "missing")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		text, found, err := readSafeAgentsPolicy(e, root)
		if err != nil || found || text != "" {
			t.Fatalf("got (%q, %v, %v)", text, found, err)
		}
	})
	t.Run("regular", func(t *testing.T) {
		root := filepath.Join(allow, "regular")
		writeFlowAgents(t, root, flowDirectPolicy)
		text, found, err := readSafeAgentsPolicy(e, root)
		if err != nil || !found || text != flowDirectPolicy {
			t.Fatalf("got (%q, %v, %v)", text, found, err)
		}
	})
	t.Run("in-root symlink", func(t *testing.T) {
		root := filepath.Join(allow, "symlinked")
		writeFlowAgents(t, root, "")
		if err := os.WriteFile(filepath.Join(root, "policy.md"), []byte(flowDirectPolicy), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(filepath.Join(root, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(root, "policy.md"), filepath.Join(root, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		text, found, err := readSafeAgentsPolicy(e, root)
		if err != nil || !found || text != flowDirectPolicy {
			t.Fatalf("got (%q, %v, %v)", text, found, err)
		}
	})
	t.Run("escaping symlink", func(t *testing.T) {
		root := filepath.Join(allow, "escape")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		outside := filepath.Join(allow, "outside-target.md")
		if err := os.WriteFile(outside, []byte(flowDirectPolicy), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(outside, filepath.Join(root, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		_, _, err := readSafeAgentsPolicy(e, root)
		requireRefusal(t, err, "path-outside-allowlist")
	})
	t.Run("dangling outside", func(t *testing.T) {
		root := filepath.Join(allow, "dangling-out")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink("/nonexistent/AGENTS.md", filepath.Join(root, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		_, _, err := readSafeAgentsPolicy(e, root)
		requireRefusal(t, err, "path-outside-allowlist")
	})
	t.Run("dangling inside", func(t *testing.T) {
		root := filepath.Join(allow, "dangling-in")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(root, "gone.md"), filepath.Join(root, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		_, _, err := readSafeAgentsPolicy(e, root)
		requireRefusal(t, err, "preset-unknown")
	})
	t.Run("directory", func(t *testing.T) {
		root := filepath.Join(allow, "dir")
		if err := os.MkdirAll(filepath.Join(root, "AGENTS.md"), 0o755); err != nil {
			t.Fatal(err)
		}
		_, _, err := readSafeAgentsPolicy(e, root)
		requireRefusal(t, err, "preset-unknown")
	})
	t.Run("fifo", func(t *testing.T) {
		root := filepath.Join(allow, "fifo")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := unix.Mkfifo(filepath.Join(root, "AGENTS.md"), 0o600); err != nil {
			t.Fatal(err)
		}
		_, _, err := readSafeAgentsPolicy(e, root)
		requireRefusal(t, err, "preset-unknown")
	})
	t.Run("oversized", func(t *testing.T) {
		root := filepath.Join(allow, "big")
		writeFlowAgents(t, root, flowDirectPolicy+strings.Repeat("x", (1<<20)+1))
		_, _, err := readSafeAgentsPolicy(e, root)
		requireRefusal(t, err, "preset-unknown")
	})
}

func TestRequireGitRepoAndPreset(t *testing.T) {
	e, _, _ := testEnv(t)
	allow := e.AllowlistRoot
	t.Run("direct git main checkout", func(t *testing.T) {
		repo := filepath.Join(allow, "direct-git")
		newFlowGitRepo(t, repo)
		writeFlowAgents(t, repo, flowDirectPolicy)
		_, err := requireGitRepoAndPreset(e, repo, false)
		requireRefusal(t, err, "preset-not-git")
	})
	t.Run("direct without git", func(t *testing.T) {
		repo := filepath.Join(allow, "direct-nogit")
		writeFlowAgents(t, repo, flowDirectPolicy)
		_, err := requireGitRepoAndPreset(e, repo, false)
		requireRefusal(t, err, "preset-not-git")
	})
	t.Run("direct via linked worktree control policy", func(t *testing.T) {
		control := filepath.Join(allow, "control")
		newFlowGitRepo(t, control)
		writeFlowAgents(t, control, flowDirectPolicy)
		if err := os.WriteFile(filepath.Join(control, ".gitignore"), []byte("AGENTS.md\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		gitTest(t, control, "add", ".gitignore")
		gitTest(t, control, "commit", "-q", "-m", "base")
		worktree := filepath.Join(allow, "control-feat")
		gitTest(t, control, "worktree", "add", "-q", "-b", "feat/x", worktree, "main")
		_, err := requireGitRepoAndPreset(e, worktree, false)
		requireRefusal(t, err, "preset-not-git")
	})
	t.Run("non-git outside allowlist", func(t *testing.T) {
		outside := t.TempDir()
		writeFlowAgents(t, outside, flowDirectPolicy)
		_, err := requireGitRepoAndPreset(e, outside, false)
		requireRefusal(t, err, "not-a-git-toplevel")
	})
	t.Run("git outside allowlist", func(t *testing.T) {
		outside := t.TempDir()
		newFlowGitRepo(t, outside)
		_, err := requireGitRepoAndPreset(e, outside, false)
		requireRefusal(t, err, "path-outside-allowlist")
	})
	t.Run("duplicate presets", func(t *testing.T) {
		repo := filepath.Join(allow, "dupes")
		newFlowGitRepo(t, repo)
		writeFlowAgents(t, repo, "## Deploy policy\n**Preset: `single-branch`**\n**Preset: `direct`**\n")
		_, err := requireGitRepoAndPreset(e, repo, false)
		requireRefusal(t, err, "preset-unknown")
	})
	nonDirectExamples := map[string]string{
		"fenced":        "## Deploy policy\n```\n**Preset: `direct`**\n```\n",
		"four backtick": "## Deploy policy\n````markdown\n```\n**Preset: `direct`**\n```\n````\n",
		"html comment":  "## Deploy policy\n<!--\n**Preset: `direct`**\n-->\n",
		"closing prose": "## Deploy policy\n<!--\n**Preset: `direct`** --> trailing prose\n",
		"blockquote":    "## Deploy policy\n> **Preset: `direct`**\n",
		"outside block": "## Deploy policy examples\n**Preset: `direct`**\n",
	}
	for name, policy := range nonDirectExamples {
		t.Run("not direct "+name, func(t *testing.T) {
			repo := filepath.Join(allow, "example-"+strings.ReplaceAll(name, " ", "-"))
			newFlowGitRepo(t, repo)
			writeFlowAgents(t, repo, policy)
			got, err := requireGitRepoAndPreset(e, repo, false)
			if err != nil || got != ResolveLoose(repo) {
				t.Fatalf("got (%q, %v), want repo and nil", got, err)
			}
		})
	}
}

func TestPresetBlockDetailsEscapingSymlink(t *testing.T) {
	e, _, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "escape")
	newFlowGitRepo(t, repo)
	outside := filepath.Join(e.AllowlistRoot, "outside.md")
	if err := os.WriteFile(outside, []byte(flowDirectPolicy), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(repo, "AGENTS.md")); err != nil {
		t.Fatal(err)
	}
	_, err := presetBlockDetails(e, repo)
	requireRefusal(t, err, "path-outside-allowlist")
}

func TestDirectPresetFencedExampleStillResolvesGitDelivery(t *testing.T) {
	e, _, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "git-preset")
	newFlowGitRepo(t, repo)
	policy := "## Deploy policy\n\n**Preset: `single-branch`**\n- Delivery target: `main`\n\n" +
		"```markdown\n**Preset: `direct`**\n```\n\n## Threat model\n"
	writeFlowAgents(t, repo, policy)
	e.Cwd = func() (string, error) { return repo, nil }
	target, noPreset, preset, err := resolveDeliveryTarget(e, repo)
	if err != nil || target != "main" || noPreset || preset != "single-branch" {
		t.Fatalf("got (%q, %v, %q, %v)", target, noPreset, preset, err)
	}
	_, err = RunPROpen(e, PROpenArgs{})
	if refusal, ok := asRefusal(err); !ok || refusal.Code == "preset-unknown" {
		t.Fatalf("err = %v, want a downstream refusal, not preset-unknown", err)
	}
}

func TestLegacyGitPresetInFencedOrCommentedBlockStillMatches(t *testing.T) {
	cases := []struct {
		name   string
		policy string
		want   string
		target string
	}{
		{
			name:   "fenced legacy git preset",
			policy: "## Deploy policy\n\n```markdown\n**Preset: `single-branch`**\n- Delivery target: `main`\n```\n",
			want:   "single-branch",
			target: "main",
		},
		{
			name:   "commented legacy git preset",
			policy: "## Deploy policy\n\n<!--\n**Preset: `dual-branch-pr`**\n- Delivery target: `develop`\n-->\n",
			want:   "dual-branch-pr",
			target: "develop",
		},
		{
			name: "fenced direct example alongside valid git preset",
			policy: "## Deploy policy\n\n**Preset: `single-branch-pr`**\n- Delivery target: `main`\n\n" +
				"```markdown\n**Preset: `direct`**\n```\n",
			want:   "single-branch-pr",
			target: "main",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, _, _ := testEnv(t)
			repo := filepath.Join(e.AllowlistRoot, strings.ReplaceAll(tc.name, " ", "-"))
			newFlowGitRepo(t, repo)
			writeFlowAgents(t, repo, tc.policy)
			target, noPreset, preset, err := resolveDeliveryTarget(e, repo)
			if err != nil || noPreset || preset != tc.want || target != tc.target {
				t.Fatalf("got (%q, %v, %q, %v), want (%q, false, %q, nil)", target, noPreset, preset, err, tc.target, tc.want)
			}
		})
	}
}

func TestDirectPresetEntrypointRefusals(t *testing.T) {
	type entrypoint struct {
		name string
		run  func(e *Env) error
	}
	entrypoints := []entrypoint{
		{"build", func(e *Env) error { _, err := DispatchBuild(e, BuildArgs{}); return err }},
		{"review-diff", func(e *Env) error { _, err := DispatchDiffReview(e, ReviewArgs{Diff: "aaaaaaaaaaaa"}); return err }},
		{"pr-open", func(e *Env) error { _, err := RunPROpen(e, PROpenArgs{}); return err }},
		{"release", func(e *Env) error { _, err := RunRelease(e, ReleaseArgs{}); return err }},
		{"merge", func(e *Env) error { _, err := RunMerge(e, MergeArgs{}); return err }},
	}
	fixtures := []struct {
		name  string
		want  string
		setup func(t *testing.T, allow string) string
	}{
		{
			name: "direct with git",
			want: "preset-not-git",
			setup: func(t *testing.T, allow string) string {
				repo := filepath.Join(allow, "direct-git")
				newFlowGitRepo(t, repo)
				writeFlowAgents(t, repo, flowDirectPolicy)
				return repo
			},
		},
		{
			name: "direct without git",
			want: "preset-not-git",
			setup: func(t *testing.T, allow string) string {
				repo := filepath.Join(allow, "direct-nogit")
				writeFlowAgents(t, repo, flowDirectPolicy)
				return repo
			},
		},
		{
			name: "direct linked worktree",
			want: "preset-not-git",
			setup: func(t *testing.T, allow string) string {
				control := filepath.Join(allow, "wt-control")
				newFlowGitRepo(t, control)
				writeFlowAgents(t, control, flowDirectPolicy)
				if err := os.WriteFile(filepath.Join(control, ".gitignore"), []byte("AGENTS.md\n"), 0o644); err != nil {
					t.Fatal(err)
				}
				gitTest(t, control, "add", ".gitignore")
				gitTest(t, control, "commit", "-q", "-m", "base")
				worktree := filepath.Join(allow, "wt-control-feat")
				gitTest(t, control, "worktree", "add", "-q", "-b", "feat/y", worktree, "main")
				return worktree
			},
		},
		{
			name: "non-git outside allowlist",
			want: "not-a-git-toplevel",
			setup: func(t *testing.T, allow string) string {
				outside := t.TempDir()
				writeFlowAgents(t, outside, flowDirectPolicy)
				return outside
			},
		},
		{
			name: "git outside allowlist",
			want: "path-outside-allowlist",
			setup: func(t *testing.T, allow string) string {
				outside := t.TempDir()
				newFlowGitRepo(t, outside)
				return outside
			},
		},
		{
			name: "duplicate presets",
			want: "preset-unknown",
			setup: func(t *testing.T, allow string) string {
				repo := filepath.Join(allow, "dupes-entry")
				newFlowGitRepo(t, repo)
				writeFlowAgents(t, repo, "## Deploy policy\n**Preset: `single-branch`**\n**Preset: `direct`**\n")
				return repo
			},
		},
	}
	for _, fixture := range fixtures {
		for _, entry := range entrypoints {
			t.Run(fixture.name+"/"+entry.name, func(t *testing.T) {
				e, _, _ := testEnv(t)
				cwd := fixture.setup(t, e.AllowlistRoot)
				e.Cwd = func() (string, error) { return cwd, nil }
				err := entry.run(e)
				requireRefusal(t, err, fixture.want)
				if _, statErr := os.Stat(filepath.Join(cwd, ".local")); !errors.Is(statErr, os.ErrNotExist) {
					t.Fatal("refusal must not create .local state")
				}
			})
		}
	}
}

func TestDispatchBuildRefusesEscapingWorktreeAgentsSymlink(t *testing.T) {
	h := newDispatchHarness(t)
	writeFlowAgents(t, h.repo, "## Deploy policy\n**Preset: `single-branch`**\n- Delivery target: `main`\n## Threat model\n\nmode: internal-single-user\n")
	worktree := filepath.Join(h.root, "control-feat-sym")
	gitTest(t, h.repo, "worktree", "add", "-q", "-b", "feat/sym", worktree, "main")
	outside := filepath.Join(h.root, "outside-policy.md")
	if err := os.WriteFile(outside, []byte("x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(worktree, "AGENTS.md")); err != nil {
		t.Fatal(err)
	}
	planPath := filepath.Join(h.root, "plan.md")
	if err := os.WriteFile(planPath, []byte("# Plan\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	h.e.Cwd = func() (string, error) { return worktree, nil }
	reserved := false
	original := h.e.Run
	h.e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) > 2 && argv[0] == "git" && argv[1] == "worktree" && argv[2] == "add" {
			reserved = true
		}
		return original(argv, cwd)
	}
	_, err := DispatchBuild(h.e, BuildArgs{
		Plan: planPath, Phase: "p1", Branch: "feat/p1", Whitelist: "internal/", Verify: "true",
	})
	requireRefusal(t, err, "path-outside-allowlist")
	if reserved {
		t.Fatal("build worktree must not be reserved")
	}
	dest := filepath.Join(h.root, "copy-dest")
	if err := os.MkdirAll(dest, 0o700); err != nil {
		t.Fatal(err)
	}
	requireRefusal(t, copyAgentsMD(h.e, worktree, dest), "path-outside-allowlist")
}

func TestResolveDocReviewRoot(t *testing.T) {
	e, _, _ := testEnv(t)
	allow := e.AllowlistRoot
	t.Run("non-git direct project", func(t *testing.T) {
		project := filepath.Join(allow, "docs")
		writeFlowAgents(t, project, "## Deploy policy\n**Preset: `direct`**\n## Threat model\n\nmode: public-app\n")
		repo, isGit, policy, found, err := resolveDocReviewRoot(e, project)
		if err != nil || repo != ResolveLoose(project) || isGit || !found || !strings.Contains(policy, "direct") {
			t.Fatalf("got (%q, %v, %q, %v, %v)", repo, isGit, policy, found, err)
		}
		if err := Preflight(e, PreflightArgs{Role: "reviewer", Project: "docs", Phase: "p", Repo: repo, Runtime: "codex"},
			PreflightOptions{AllowUntracked: true, SkipHandoff: true, SkipGit: true}); err != nil {
			t.Fatalf("SkipGit preflight: %v", err)
		}
	})
	t.Run("non-git non-direct", func(t *testing.T) {
		project := filepath.Join(allow, "plain")
		if err := os.MkdirAll(project, 0o755); err != nil {
			t.Fatal(err)
		}
		writeFlowAgents(t, project, "## Deploy policy\n**Preset: `single-branch`**\n")
		_, _, _, _, err := resolveDocReviewRoot(e, project)
		requireRefusal(t, err, "not-a-git-toplevel")
	})
	t.Run("non-git direct outside allowlist", func(t *testing.T) {
		outside := t.TempDir()
		writeFlowAgents(t, outside, flowDirectPolicy)
		_, _, _, _, err := resolveDocReviewRoot(e, outside)
		requireRefusal(t, err, "not-a-git-toplevel")
	})
	t.Run("corrupt git marker", func(t *testing.T) {
		project := filepath.Join(allow, "corrupt")
		writeFlowAgents(t, project, flowDirectPolicy)
		if err := os.WriteFile(filepath.Join(project, ".git"), []byte("not a gitdir\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		_, _, _, _, err := resolveDocReviewRoot(e, project)
		requireRefusal(t, err, "not-a-git-toplevel")
	})
	t.Run("corrupt ancestor marker", func(t *testing.T) {
		ancestor := filepath.Join(allow, "corrupt-ancestor")
		if err := os.MkdirAll(ancestor, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(ancestor, ".git"), []byte("not a gitdir\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		project := filepath.Join(ancestor, "nested")
		writeFlowAgents(t, project, flowDirectPolicy)
		_, _, _, _, err := resolveDocReviewRoot(e, project)
		requireRefusal(t, err, "not-a-git-toplevel")
	})
	t.Run("escaping policy symlink", func(t *testing.T) {
		project := filepath.Join(allow, "escape-policy")
		if err := os.MkdirAll(project, 0o755); err != nil {
			t.Fatal(err)
		}
		outside := filepath.Join(allow, "policy-target.md")
		if err := os.WriteFile(outside, []byte(flowDirectPolicy), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(outside, filepath.Join(project, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		_, _, _, _, err := resolveDocReviewRoot(e, project)
		requireRefusal(t, err, "path-outside-allowlist")
	})
}

func TestDispatchReviewNonGitDirect(t *testing.T) {
	h := newDispatchHarness(t)
	project := filepath.Join(h.root, "project")
	writeFlowAgents(t, project, "## Deploy policy\n**Preset: `direct`**\n## Threat model\n\nmode: public-app\n")
	specPath := filepath.Join(project, "spec.md")
	if err := os.WriteFile(specPath, []byte("## Goal\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	h.e.Cwd = func() (string, error) { return project, nil }
	h.runIDs = []string{"cccccccccccc"}
	runID, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
	if err != nil {
		t.Fatalf("dispatch: %v", err)
	}
	manifest, err := readManifestNoFollow(filepath.Join(project, ".local", "runs", runID, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	if strValue(manifest, "threat_model") != "public-app" {
		t.Fatalf("threat_model = %q, want public-app", strValue(manifest, "threat_model"))
	}
	if len(h.tmuxCalls) == 0 {
		t.Fatal("reviewer was not dispatched")
	}
}

func TestDispatchReviewRefusesEscapingPolicyBeforeAlloc(t *testing.T) {
	h := newDispatchHarness(t)
	outside := filepath.Join(h.root, "outside-policy.md")
	if err := os.WriteFile(outside, []byte(flowDirectPolicy), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(h.repo, "AGENTS.md")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(h.repo, "AGENTS.md")); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(h.repo, "spec.md")
	if err := os.WriteFile(specPath, []byte("## Goal\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	_, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
	requireRefusal(t, err, "path-outside-allowlist")
	if _, statErr := os.Stat(filepath.Join(h.repo, ".local", "runs")); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatal("refusal must not allocate a run")
	}
}

func TestResolveDocReviewRootInheritsControlPolicy(t *testing.T) {
	h := newDispatchHarness(t)
	writeFlowAgents(t, h.repo, "## Threat model\n\nmode: public-app\n")
	worktree := filepath.Join(h.root, "control-feat-doc")
	gitTest(t, h.repo, "worktree", "add", "-q", "-b", "feat/doc", worktree, "main")
	repo, isGit, policy, found, err := resolveDocReviewRoot(h.e, worktree)
	if err != nil || repo != ResolveLoose(worktree) || !isGit || !found || !strings.Contains(policy, "public-app") {
		t.Fatalf("got (%q, %v, %q, %v, %v)", repo, isGit, policy, found, err)
	}
	if mode := threatModelFromPolicy(h.e, policy, found); mode != "public-app" {
		t.Fatalf("threat model = %q", mode)
	}
	if err := os.Remove(filepath.Join(worktree, "AGENTS.md")); err != nil && !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	outside := filepath.Join(h.root, "outside.md")
	if err := os.WriteFile(outside, []byte("## Threat model\n\nmode: public-app\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(worktree, "AGENTS.md")); err != nil {
		t.Fatal(err)
	}
	_, _, _, _, err = resolveDocReviewRoot(h.e, worktree)
	requireRefusal(t, err, "path-outside-allowlist")
	if mode := threatModelFor(h.e, worktree); mode != "" {
		t.Fatalf("threatModelFor = %q, want empty on escaping symlink", mode)
	}
}

func TestUpdateStatusMDDirectBranchPreservation(t *testing.T) {
	e, _, _ := testEnv(t)
	project := filepath.Join(e.AllowlistRoot, "status-direct")
	writeFlowAgents(t, project, flowDirectPolicy)
	statusDir := filepath.Join(project, ".jax-os")
	if err := os.MkdirAll(statusDir, 0o755); err != nil {
		t.Fatal(err)
	}
	statusPath := filepath.Join(statusDir, "status.md")
	seed := "---\nproject: status-direct\nstage: spec\nbuilder: tech-lead\nbranch: dev-env\nupdated: 2026-12-01T10:00:00-03:00\n---\n\n## Now\nOld.\n"
	if err := os.WriteFile(statusPath, []byte(seed), 0o644); err != nil {
		t.Fatal(err)
	}
	UpdateStatusMD(e, StatusManifest{Repo: project, Kind: "spec", WorkerSummary: "New summary."})
	text := string(mustReadFlow(t, statusPath))
	if !strings.Contains(text, "branch: dev-env\n") {
		t.Fatalf("status.md = %q, want branch preserved", text)
	}
	if !strings.Contains(text, "## Now\nNew summary.\n") {
		t.Fatalf("status.md = %q, want new Now", text)
	}
	noBranch := "---\nproject: status-direct\nstage: spec\nbuilder: tech-lead\nupdated: 2026-12-01T10:00:00-03:00\n---\n\n## Now\nOld.\n"
	if err := os.WriteFile(statusPath, []byte(noBranch), 0o644); err != nil {
		t.Fatal(err)
	}
	UpdateStatusMD(e, StatusManifest{Repo: project, Kind: "spec", WorkerSummary: "Again."})
	text = string(mustReadFlow(t, statusPath))
	if strings.Contains(text, "branch:") {
		t.Fatalf("status.md = %q, want branch omitted", text)
	}
}

func TestUpdateStatusMDGitProjectKeepsBranch(t *testing.T) {
	e, _, _ := testEnv(t)
	project := filepath.Join(e.AllowlistRoot, "status-git")
	newFlowGitRepo(t, project)
	writeFlowAgents(t, project, "## Deploy policy\n**Preset: `single-branch`**\n- Delivery target: `main`\n")
	statusDir := filepath.Join(project, ".jax-os")
	if err := os.MkdirAll(statusDir, 0o755); err != nil {
		t.Fatal(err)
	}
	statusPath := filepath.Join(statusDir, "status.md")
	seed := "---\nproject: status-git\nstage: spec\nbuilder: tech-lead\nupdated: 2026-12-01T10:00:00-03:00\n---\n\n## Now\nOld.\n"
	if err := os.WriteFile(statusPath, []byte(seed), 0o644); err != nil {
		t.Fatal(err)
	}
	UpdateStatusMD(e, StatusManifest{Repo: project, Kind: "spec", WorkerSummary: "New."})
	text := string(mustReadFlow(t, statusPath))
	if !strings.Contains(text, "branch: main\n") {
		t.Fatalf("status.md = %q, want branch: main", text)
	}
}

func mustReadFlow(t *testing.T, path string) []byte {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestReplaceNowSectionAdjacentHeading(t *testing.T) {
	cases := []struct {
		name string
		body string
		eol  string
		want string
	}{
		{"lf", "## Now\n## Residuals\n- item\n", "\n", "## Now\nP\n\n## Residuals\n- item\n"},
		{"crlf", "## Now\r\n## Residuals\r\n- item\r\n", "\r\n", "## Now\r\nP\r\n\r\n## Residuals\r\n- item\r\n"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := replaceNowSection(tc.body, "P", tc.eol)
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}
