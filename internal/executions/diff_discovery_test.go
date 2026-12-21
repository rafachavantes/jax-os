package executions

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/host"
)

func TestDiffDiscoveryAndPureGoContainment(t *testing.T) {
	// 1. Incomplete discovery (expired budget) -> project-discovery-incomplete.
	t.Run("incomplete-discovery", func(t *testing.T) {
		reposRoot := t.TempDir()
		_, _ = initTestRepo(t, reposRoot, "proj")
		expired := NewInspectionBudget(1, -time.Second, time.Now)
		ir := &interceptRunner{base: host.ExecRunner{}}
		_, err := NewDiffService(ir).GetSummary(context.Background(), DiffQuery{Project: "proj"}, DiffDeps{ReposRoot: reposRoot, Budget: expired})
		if err == nil || err.Error() != "project-discovery-incomplete" {
			t.Fatalf("err = %v, want project-discovery-incomplete", err)
		}
		if ir.calls.Load() != 0 {
			t.Fatalf("expected 0 git calls, got %d", ir.calls.Load())
		}
	})

	// 2. Uncertain project status.md -> project-discovery-incomplete.
	t.Run("uncertain-project", func(t *testing.T) {
		reposRoot := t.TempDir()
		outside := t.TempDir()
		writeFile(t, filepath.Join(outside, "status.md"), "---\nproject: uproj\nstage: build\n---\n")
		if err := os.MkdirAll(filepath.Join(reposRoot, "uproj", ".jax-os"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(outside, "status.md"), filepath.Join(reposRoot, "uproj", ".jax-os", "status.md")); err != nil {
			t.Fatal(err)
		}
		ir := &interceptRunner{base: host.ExecRunner{}}
		_, err := NewDiffService(ir).GetSummary(context.Background(), DiffQuery{Project: "uproj"}, DiffDeps{ReposRoot: reposRoot})
		if err == nil || err.Error() != "project-discovery-incomplete" {
			t.Fatalf("err = %v, want project-discovery-incomplete", err)
		}
		if ir.calls.Load() != 0 {
			t.Fatalf("expected 0 git calls, got %d", ir.calls.Load())
		}
	})

	// 3. Status-only nested project directory -> not-a-git-repo with 0 git calls.
	t.Run("status-only-nested", func(t *testing.T) {
		reposRoot := t.TempDir()
		parent, _ := initTestRepo(t, reposRoot, "parent")
		nested := filepath.Join(parent, "child")
		writeFile(t, filepath.Join(nested, ".jax-os", "status.md"), "---\nproject: child\nstage: build\n---\n")
		ir := &interceptRunner{base: host.ExecRunner{}}
		_, err := NewDiffService(ir).GetSummary(context.Background(), DiffQuery{Project: "child"}, DiffDeps{ReposRoot: reposRoot})
		if err == nil || err.Error() != "not-a-git-repo" {
			t.Fatalf("err = %v, want not-a-git-repo", err)
		}
		if ir.calls.Load() != 0 {
			t.Fatalf("expected 0 git calls, got %d", ir.calls.Load())
		}
	})

	// 4. Escaping .git/HEAD symlink, escaping .git/commondir, and config [include]/[includeIf] -> git-storage-outside-allowlist with 0 git calls.
	for _, tc := range []struct {
		name  string
		setup func(t *testing.T, repo, outside string)
	}{
		{
			name: "escaping-HEAD-symlink",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "HEAD"), "ref: refs/heads/main\n")
				_ = os.Remove(filepath.Join(repo, ".git", "HEAD"))
				if err := os.Symlink(filepath.Join(outside, "HEAD"), filepath.Join(repo, ".git", "HEAD")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "escaping-commondir",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(repo, ".git", "commondir"), outside+"\n")
			},
		},
		{
			name: "symlinked-commondir",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "commondir"), ".\n")
				if err := os.Symlink(filepath.Join(outside, "commondir"), filepath.Join(repo, ".git", "commondir")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "symlinked-objects-dir",
			setup: func(t *testing.T, repo, outside string) {
				extObj := filepath.Join(outside, "objects")
				if err := os.Rename(filepath.Join(repo, ".git", "objects"), extObj); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(extObj, filepath.Join(repo, ".git", "objects")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "chained-alternates-too-deep",
			setup: func(t *testing.T, repo, _ string) {
				prev := filepath.Join(repo, ".git", "objects")
				for i := 1; i <= 6; i++ {
					next := filepath.Join(repo, ".git", "alt-"+string(rune('0'+i)))
					if err := os.MkdirAll(filepath.Join(next, "info"), 0o755); err != nil {
						t.Fatal(err)
					}
					writeFile(t, filepath.Join(prev, "info", "alternates"), next+"\n")
					prev = next
				}
			},
		},
		{
			name: "config-include",
			setup: func(t *testing.T, repo, _ string) {
				f, err := os.OpenFile(filepath.Join(repo, ".git", "config"), os.O_APPEND|os.O_WRONLY, 0o600)
				if err != nil {
					t.Fatal(err)
				}
				_, _ = f.WriteString("\n[INCLUDE]\n\tpath = ./extra\n")
				_ = f.Close()
			},
		},
		{
			name: "config-worktree-includeIf",
			setup: func(t *testing.T, repo, _ string) {
				writeFile(t, filepath.Join(repo, ".git", "config.worktree"), "[includeIf \"gitdir:/tmp/\"]\n\tpath = ./extra\n")
			},
		},
		{
			name: "config-utf8-bom-include",
			setup: func(t *testing.T, repo, _ string) {
				writeFile(t, filepath.Join(repo, ".git", "config"), "\xef\xbb\xbf[include]\n\tpath = ./extra\n")
			},
		},
		{
			name: "config-backslash-continued-include",
			setup: func(t *testing.T, repo, _ string) {
				f, err := os.OpenFile(filepath.Join(repo, ".git", "config"), os.O_APPEND|os.O_WRONLY, 0o600)
				if err != nil {
					t.Fatal(err)
				}
				_, _ = f.WriteString("\n[inc\\\nlude]\n\tpath = ./extra\n")
				_ = f.Close()
			},
		},
		{
			name: "config-unclosed-header",
			setup: func(t *testing.T, repo, _ string) {
				f, err := os.OpenFile(filepath.Join(repo, ".git", "config"), os.O_APPEND|os.O_WRONLY, 0o600)
				if err != nil {
					t.Fatal(err)
				}
				_, _ = f.WriteString("\n[broken\n\tfoo = bar\n")
				_ = f.Close()
			},
		},
		{
			name: "config-invalid-value-escape",
			setup: func(t *testing.T, repo, _ string) {
				f, err := os.OpenFile(filepath.Join(repo, ".git", "config"), os.O_APPEND|os.O_WRONLY, 0o600)
				if err != nil {
					t.Fatal(err)
				}
				_, _ = f.WriteString("\n[test]\n\tfoo = \\z\n")
				_ = f.Close()
			},
		},
		{
			name: "config-core-worktree",
			setup: func(t *testing.T, repo, outside string) {
				outsideWT := filepath.Join(outside, "wt")
				if err := os.MkdirAll(outsideWT, 0o755); err != nil {
					t.Fatal(err)
				}
				runGitSetup(t, repo, "config", "core.worktree", outsideWT)
			},
		},
		{
			name: "commondir-symlink-then-dotdot",
			setup: func(t *testing.T, repo, outside string) {
				outsideSub := filepath.Join(outside, "sub")
				if err := os.MkdirAll(outsideSub, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(outsideSub, filepath.Join(repo, ".git", "escape")); err != nil {
					t.Fatal(err)
				}
				// Lexical filepath.Join(gitDir, "escape/..") stays in-bounds, while OS resolution escapes to outside.
				writeFile(t, filepath.Join(repo, ".git", "commondir"), "escape/..\n")
			},
		},
		{
			name: "alternates-dag-exceeds-depth-on-longer-route",
			setup: func(t *testing.T, repo, _ string) {
				shared := filepath.Join(repo, ".git", "alt-shared")
				leaf1 := filepath.Join(repo, ".git", "alt-leaf1")
				leaf2 := filepath.Join(repo, ".git", "alt-leaf2")
				c1 := filepath.Join(repo, ".git", "alt-c1")
				c2 := filepath.Join(repo, ".git", "alt-c2")
				c3 := filepath.Join(repo, ".git", "alt-c3")
				for _, d := range []string{shared, leaf1, leaf2, c1, c2, c3} {
					if err := os.MkdirAll(filepath.Join(d, "info"), 0o755); err != nil {
						t.Fatal(err)
					}
				}
				// First route reaches shared at depth 1 (1 + 2 = 3 <= 5); second route reaches shared at depth 4 (4 + 2 = 6 > 5).
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), shared+"\n"+c1+"\n")
				writeFile(t, filepath.Join(shared, "info", "alternates"), leaf1+"\n")
				writeFile(t, filepath.Join(leaf1, "info", "alternates"), leaf2+"\n")
				writeFile(t, filepath.Join(c1, "info", "alternates"), c2+"\n")
				writeFile(t, filepath.Join(c2, "info", "alternates"), c3+"\n")
				writeFile(t, filepath.Join(c3, "info", "alternates"), shared+"\n")
			},
		},
		{
			name: "external-gitdir-file",
			setup: func(t *testing.T, repo, outside string) {
				extGit := filepath.Join(outside, "ext.git")
				if err := os.Rename(filepath.Join(repo, ".git"), extGit); err != nil {
					t.Fatal(err)
				}
				writeFile(t, filepath.Join(repo, ".git"), "gitdir: "+extGit+"\n")
			},
		},
		{
			name: "escaping-loose-object-shard",
			setup: func(t *testing.T, repo, outside string) {
				extShard := filepath.Join(outside, "ab")
				if err := os.MkdirAll(extShard, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(extShard, filepath.Join(repo, ".git", "objects", "ab")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "escaping-loose-object-file",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "obj"), "x")
				shard := filepath.Join(repo, ".git", "objects", "cd")
				if err := os.MkdirAll(shard, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(filepath.Join(outside, "obj"), filepath.Join(shard, strings.Repeat("1", 38))); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "escaping-pack-file",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "x.pack"), "x")
				packDir := filepath.Join(repo, ".git", "objects", "pack")
				if err := os.MkdirAll(packDir, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(filepath.Join(outside, "x.pack"), filepath.Join(packDir, "x.pack")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "external-quoted-alternates",
			setup: func(t *testing.T, repo, outside string) {
				extObj := filepath.Join(outside, "alt objects")
				if err := os.MkdirAll(extObj, 0o755); err != nil {
					t.Fatal(err)
				}
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), `"`+extObj+`"`+"\n")
			},
		},
		{
			name: "symlinked-alternates-file",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "alternates"), "")
				infoDir := filepath.Join(repo, ".git", "objects", "info")
				if err := os.MkdirAll(infoDir, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(filepath.Join(outside, "alternates"), filepath.Join(infoDir, "alternates")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "cyclic-alternates",
			setup: func(t *testing.T, repo, _ string) {
				alt := filepath.Join(repo, ".git", "alt-obj")
				if err := os.MkdirAll(filepath.Join(alt, "info"), 0o755); err != nil {
					t.Fatal(err)
				}
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), alt+"\n")
				writeFile(t, filepath.Join(alt, "info", "alternates"), filepath.Join(repo, ".git", "objects")+"\n")
			},
		},
		{
			name: "alternates-symlink-dotdot-mismatch",
			setup: func(t *testing.T, repo, _ string) {
				altParent := filepath.Join(repo, ".git", "alt-parent")
				altTarget := filepath.Join(repo, ".git", "alt-target", "nested")
				if err := os.MkdirAll(altParent, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.MkdirAll(altTarget, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(altTarget, filepath.Join(altParent, "link")); err != nil {
					t.Fatal(err)
				}
				// Lexical normalization yields .git/alt-parent while component-order resolution yields .git/alt-target.
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), "../alt-parent/link/..\n")
			},
		},
		{
			name: "alternates-carriage-return",
			setup: func(t *testing.T, repo, _ string) {
				alt := filepath.Join(repo, ".git", "alt-cr")
				if err := os.MkdirAll(alt, 0o755); err != nil {
					t.Fatal(err)
				}
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), alt+"\r\n")
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reposRoot := t.TempDir()
			outside := t.TempDir()
			repo, _ := initTestRepo(t, reposRoot, "proj")
			tc.setup(t, repo, outside)

			ir := &interceptRunner{base: host.ExecRunner{}}
			_, err := NewDiffService(ir).GetSummary(context.Background(), DiffQuery{Project: "proj"}, DiffDeps{ReposRoot: reposRoot})
			if err == nil || err.Error() != "git-storage-outside-allowlist" {
				t.Fatalf("err = %v, want git-storage-outside-allowlist", err)
			}
			if ir.calls.Load() != 0 {
				t.Fatalf("expected 0 git calls, got %d", ir.calls.Load())
			}
		})
	}

	// 5. Repeated in-bounds alternates DAG deduplicates cleanly and succeeds.
	t.Run("in-bounds-alternates-dag", func(t *testing.T) {
		requireAttrSourceGit(t)
		reposRoot := t.TempDir()
		repo, _ := initTestRepo(t, reposRoot, "proj")
		altA := filepath.Join(repo, ".git", "altA")
		altB := filepath.Join(repo, ".git", "altB")
		altShared := filepath.Join(repo, ".git", "altShared")
		for _, d := range []string{altA, altB, altShared} {
			if err := os.MkdirAll(filepath.Join(d, "info"), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), altA+"\n"+altB+"\n")
		writeFile(t, filepath.Join(altA, "info", "alternates"), altShared+"\n")
		writeFile(t, filepath.Join(altB, "info", "alternates"), altShared+"\n")

		summary, err := NewDiffService(host.ExecRunner{}).GetSummary(context.Background(), DiffQuery{Project: "proj"}, DiffDeps{ReposRoot: reposRoot})
		if err != nil || !summary.Available {
			t.Fatalf("expected valid DAG alternates to succeed, got (%+v, %v)", summary, err)
		}
	})
}
