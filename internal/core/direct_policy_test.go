package core

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/unix"
)

func writePolicyFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

const activeDirectPreset = "## Deploy policy\n\n**Preset: `direct`**\n"

func TestMaskedPolicyLines(t *testing.T) {
	cases := []struct {
		name  string
		text  string
		check func(t *testing.T, lines []MaskedLine)
	}{
		{
			name: "backtick fence masks interior and closes on exact fence",
			text: "before\n```\n**Preset: `direct`**\n```\nafter\n",
			check: func(t *testing.T, lines []MaskedLine) {
				want := []bool{true, false, false, false, true}
				assertActive(t, lines, want)
			},
		},
		{
			name: "tilde fence masks interior",
			text: "~~~\n**Preset: `direct`**\n~~~\nafter\n",
			check: func(t *testing.T, lines []MaskedLine) {
				assertActive(t, lines, []bool{false, false, false, true})
			},
		},
		{
			name: "four backticks wrapping three backticks does not close early",
			text: "````markdown\n```go\n**Preset: `direct`**\n```\n````\nafter\n",
			check: func(t *testing.T, lines []MaskedLine) {
				assertActive(t, lines, []bool{false, false, false, false, false, true})
			},
		},
		{
			name: "opening fence with info string and trailing closing text",
			text: "```markdown\nline\n```end\nstill inside\n```\nafter\n",
			check: func(t *testing.T, lines []MaskedLine) {
				assertActive(t, lines, []bool{false, false, false, false, false, true})
			},
		},
		{
			name: "multi-line html comment masks interior",
			text: "a\n<!--\n**Preset: `direct`**\n-->\nb\n",
			check: func(t *testing.T, lines []MaskedLine) {
				assertActive(t, lines, []bool{true, false, false, false, true})
			},
		},
		{
			name: "closed comment then reopened comment on the same line masks the next line",
			text: "<!-- a --> <!-- b\n**Preset: `direct`**\n-->\n",
			check: func(t *testing.T, lines []MaskedLine) {
				assertActive(t, lines, []bool{false, false, false})
				if strings.TrimSpace(lines[0].Line) != "" {
					t.Fatalf("line 0 visible = %q, want only whitespace", lines[0].Line)
				}
			},
		},
		{
			name: "active text outside comments stays visible",
			text: "<!-- a --> active <!-- b\nnext\n",
			check: func(t *testing.T, lines []MaskedLine) {
				if !lines[0].Active || lines[0].Line != " active " {
					t.Fatalf("line 0 = %+v, want active line %q", lines[0], " active ")
				}
				if lines[1].Active {
					t.Fatalf("line 1 = %+v, want masked (comment still open)", lines[1])
				}
			},
		},
		{
			name: "comment closing line keeps only visible trailing prose",
			text: "<!--\n**Preset: `direct`**\n--> trailing prose\n",
			check: func(t *testing.T, lines []MaskedLine) {
				if lines[0].Active || lines[1].Active {
					t.Fatalf("comment interior lines must be masked: %+v", lines[:2])
				}
				if !lines[2].Active || lines[2].Line != " trailing prose" {
					t.Fatalf("line 2 = %+v, want active %q", lines[2], " trailing prose")
				}
			},
		},
		{
			name: "blockquote lines are inactive",
			text: "> **Preset: `direct`**\nafter\n",
			check: func(t *testing.T, lines []MaskedLine) {
				assertActive(t, lines, []bool{false, true})
			},
		},
		{
			name: "heading with inline comment stays active and strips the comment",
			text: "## Deploy policy <!-- CHOOSE ONE PRESET -->\n",
			check: func(t *testing.T, lines []MaskedLine) {
				if !lines[0].Active || lines[0].Line != "## Deploy policy " {
					t.Fatalf("line = %+v, want active %q", lines[0], "## Deploy policy ")
				}
			},
		},
		{
			name: "offsets point at line starts and crlf is stripped",
			text: "one\r\ntwo\r\nthree",
			check: func(t *testing.T, lines []MaskedLine) {
				wantOffsets := []int{0, 5, 10}
				for i, want := range wantOffsets {
					if lines[i].Offset != want {
						t.Fatalf("line %d offset = %d, want %d", i, lines[i].Offset, want)
					}
				}
				if lines[0].Line != "one" || lines[1].Line != "two" || lines[2].Line != "three" {
					t.Fatalf("lines = %+v, want CRLF-stripped text", lines)
				}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tc.check(t, MaskedPolicyLines(tc.text))
		})
	}
}

func assertActive(t *testing.T, lines []MaskedLine, want []bool) {
	t.Helper()
	if len(lines) != len(want) {
		t.Fatalf("got %d lines, want %d: %+v", len(lines), len(want), lines)
	}
	for i := range want {
		if lines[i].Active != want[i] {
			t.Fatalf("line %d %q active = %v, want %v", i, lines[i].Line, lines[i].Active, want[i])
		}
	}
}

func TestActiveDeployPolicyPresets(t *testing.T) {
	cases := []struct {
		name       string
		text       string
		want       []string
		wantDirect bool
	}{
		{
			name:       "single direct preset",
			text:       activeDirectPreset,
			want:       []string{"direct"},
			wantDirect: true,
		},
		{
			name:       "inline comment on heading and case-insensitive heading",
			text:       "## deploy policy <!-- CHOOSE ONE PRESET -->\n**Preset: `direct`**\n",
			want:       []string{"direct"},
			wantDirect: true,
		},
		{
			name: "non-exact heading is not entered",
			text: "## Deploy policy examples\n**Preset: `direct`**\n",
			want: nil,
		},
		{
			name: "section ends at next level-2 heading",
			text: "## Deploy policy\n**Preset: `single-branch`**\n## Threat model\n**Preset: `direct`**\n",
			want: []string{"single-branch"},
		},
		{
			name: "section ends at next level-1 heading",
			text: "## Deploy policy\n**Preset: `single-branch`**\n# Next\n**Preset: `direct`**\n",
			want: []string{"single-branch"},
		},
		{
			name:       "level-3 subheading does not terminate",
			text:       "## Deploy policy\n### Notes\n**Preset: `direct`**\n",
			want:       []string{"direct"},
			wantDirect: true,
		},
		{
			name: "fenced direct example is ignored",
			text: "## Deploy policy\n```\n**Preset: `direct`**\n```\n",
			want: nil,
		},
		{
			name: "four-backtick wrapped three-backtick example is ignored",
			text: "## Deploy policy\n````markdown\n```\n**Preset: `direct`**\n```\n````\n",
			want: nil,
		},
		{
			name: "tilde fenced example is ignored",
			text: "## Deploy policy\n~~~\n**Preset: `direct`**\n~~~\n",
			want: nil,
		},
		{
			name: "html commented example is ignored",
			text: "## Deploy policy\n<!--\n**Preset: `direct`**\n-->\n",
			want: nil,
		},
		{
			name: "blockquoted example is ignored",
			text: "## Deploy policy\n> **Preset: `direct`**\n",
			want: nil,
		},
		{
			name: "duplicate presets return more than one",
			text: "## Deploy policy\n**Preset: `single-branch`**\n**Preset: `direct`**\n",
			want: []string{"single-branch", "direct"},
		},
		{
			name: "two direct lines return more than one",
			text: "## Deploy policy\n**Preset: `direct`**\n**Preset: `direct`**\n",
			want: []string{"direct", "direct"},
		},
		{
			name: "single git preset",
			text: "## Deploy policy\n**Preset: `single-branch-pr`**\n",
			want: []string{"single-branch-pr"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ActiveDeployPolicyPresets(tc.text)
			if len(got) != len(tc.want) {
				t.Fatalf("presets = %v, want %v", got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Fatalf("presets = %v, want %v", got, tc.want)
				}
			}
			if IsActiveDirectPreset(tc.text) != tc.wantDirect {
				t.Fatalf("IsActiveDirectPreset = %v, want %v", IsActiveDirectPreset(tc.text), tc.wantDirect)
			}
		})
	}
}

func TestValidProfileName(t *testing.T) {
	valid := []string{"a", "abc-123", strings.Repeat("a", 64)}
	for _, name := range valid {
		if !ValidProfileName(name) {
			t.Fatalf("ValidProfileName(%q) = false, want true", name)
		}
	}
	invalid := []string{"", "A", "foo_bar", "foo..bar", "../escape", "-leading", "trailing-", "double--dash", strings.Repeat("a", 65)}
	for _, name := range invalid {
		if ValidProfileName(name) {
			t.Fatalf("ValidProfileName(%q) = true, want false", name)
		}
	}
}

func TestHasGitAncestor(t *testing.T) {
	t.Run("clean temp dir", func(t *testing.T) {
		dir := t.TempDir()
		has, err := HasGitAncestor(dir)
		if err != nil || has {
			t.Fatalf("HasGitAncestor = (%v, %v), want (false, nil)", has, err)
		}
	})
	for _, kind := range []string{"dir", "file", "symlink"} {
		t.Run("own .git "+kind, func(t *testing.T) {
			dir := t.TempDir()
			git := filepath.Join(dir, ".git")
			switch kind {
			case "dir":
				if err := os.Mkdir(git, 0o755); err != nil {
					t.Fatal(err)
				}
			case "file":
				writePolicyFile(t, git, "gitdir: /nowhere\n")
			case "symlink":
				if err := os.Symlink(filepath.Join(dir, "missing"), git); err != nil {
					t.Fatal(err)
				}
			}
			has, err := HasGitAncestor(dir)
			if err != nil || !has {
				t.Fatalf("HasGitAncestor = (%v, %v), want (true, nil)", has, err)
			}
		})
	}
	t.Run("ancestor .git", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.Mkdir(filepath.Join(dir, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
		sub := filepath.Join(dir, "nested", "deeper")
		if err := os.MkdirAll(sub, 0o755); err != nil {
			t.Fatal(err)
		}
		has, err := HasGitAncestor(sub)
		if err != nil || !has {
			t.Fatalf("HasGitAncestor = (%v, %v), want (true, nil)", has, err)
		}
	})
}

func TestReadSafeAgentsPolicy(t *testing.T) {
	t.Run("root outside allowlist", func(t *testing.T) {
		outside := t.TempDir()
		writePolicyFile(t, filepath.Join(outside, "AGENTS.md"), activeDirectPreset)
		allow := t.TempDir()
		_, _, err := ReadSafeAgentsPolicy(outside, allow)
		if !errors.Is(err, ErrPolicyOutsideAllowlist) {
			t.Fatalf("err = %v, want ErrPolicyOutsideAllowlist", err)
		}
	})
	t.Run("missing AGENTS.md", func(t *testing.T) {
		allow := t.TempDir()
		root := filepath.Join(allow, "project")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		text, found, err := ReadSafeAgentsPolicy(root, allow)
		if err != nil || found || text != "" {
			t.Fatalf("got (%q, %v, %v), want (\"\", false, nil)", text, found, err)
		}
	})
	t.Run("regular file", func(t *testing.T) {
		allow := t.TempDir()
		root := filepath.Join(allow, "project")
		writePolicyFile(t, filepath.Join(root, "AGENTS.md"), activeDirectPreset)
		text, found, err := ReadSafeAgentsPolicy(root, allow)
		if err != nil || !found || text != activeDirectPreset {
			t.Fatalf("got (%q, %v, %v)", text, found, err)
		}
	})
	t.Run("in-root symlink to in-root regular file", func(t *testing.T) {
		allow := t.TempDir()
		root := filepath.Join(allow, "project")
		writePolicyFile(t, filepath.Join(root, "policy.md"), activeDirectPreset)
		if err := os.Symlink(filepath.Join(root, "policy.md"), filepath.Join(root, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		text, found, err := ReadSafeAgentsPolicy(root, allow)
		if err != nil || !found || text != activeDirectPreset {
			t.Fatalf("got (%q, %v, %v)", text, found, err)
		}
	})
	t.Run("symlink escaping root", func(t *testing.T) {
		allow := t.TempDir()
		root := filepath.Join(allow, "project")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		outside := t.TempDir()
		writePolicyFile(t, filepath.Join(outside, "AGENTS.md"), activeDirectPreset)
		if err := os.Symlink(filepath.Join(outside, "AGENTS.md"), filepath.Join(root, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		_, _, err := ReadSafeAgentsPolicy(root, allow)
		if !errors.Is(err, ErrPolicyOutsideAllowlist) {
			t.Fatalf("err = %v, want ErrPolicyOutsideAllowlist", err)
		}
	})
	t.Run("dangling symlink escaping root", func(t *testing.T) {
		allow := t.TempDir()
		root := filepath.Join(allow, "project")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink("/nonexistent/elsewhere/AGENTS.md", filepath.Join(root, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		_, _, err := ReadSafeAgentsPolicy(root, allow)
		if !errors.Is(err, ErrPolicyOutsideAllowlist) {
			t.Fatalf("err = %v, want ErrPolicyOutsideAllowlist", err)
		}
	})
	t.Run("dangling symlink inside root", func(t *testing.T) {
		allow := t.TempDir()
		root := filepath.Join(allow, "project")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(root, "missing.md"), filepath.Join(root, "AGENTS.md")); err != nil {
			t.Fatal(err)
		}
		_, _, err := ReadSafeAgentsPolicy(root, allow)
		if !errors.Is(err, ErrPolicyInvalid) {
			t.Fatalf("err = %v, want ErrPolicyInvalid", err)
		}
	})
	t.Run("directory at AGENTS.md", func(t *testing.T) {
		allow := t.TempDir()
		root := filepath.Join(allow, "project")
		if err := os.MkdirAll(filepath.Join(root, "AGENTS.md"), 0o755); err != nil {
			t.Fatal(err)
		}
		_, _, err := ReadSafeAgentsPolicy(root, allow)
		if !errors.Is(err, ErrPolicyInvalid) {
			t.Fatalf("err = %v, want ErrPolicyInvalid", err)
		}
	})
	t.Run("fifo at AGENTS.md does not hang", func(t *testing.T) {
		allow := t.TempDir()
		root := filepath.Join(allow, "project")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := unix.Mkfifo(filepath.Join(root, "AGENTS.md"), 0o600); err != nil {
			t.Fatal(err)
		}
		_, _, err := ReadSafeAgentsPolicy(root, allow)
		if !errors.Is(err, ErrPolicyInvalid) {
			t.Fatalf("err = %v, want ErrPolicyInvalid", err)
		}
	})
	t.Run("oversized AGENTS.md", func(t *testing.T) {
		allow := t.TempDir()
		root := filepath.Join(allow, "project")
		if err := os.MkdirAll(root, 0o755); err != nil {
			t.Fatal(err)
		}
		content := activeDirectPreset + strings.Repeat("x", maxPolicyBytes+1)
		if err := os.WriteFile(filepath.Join(root, "AGENTS.md"), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		_, _, err := ReadSafeAgentsPolicy(root, allow)
		if !errors.Is(err, ErrPolicyTooLarge) {
			t.Fatalf("err = %v, want ErrPolicyTooLarge", err)
		}
	})
}

func TestIsNonGitDirectProject(t *testing.T) {
	t.Run("confirmed non-git direct project", func(t *testing.T) {
		allow := t.TempDir()
		dir := filepath.Join(allow, "project")
		writePolicyFile(t, filepath.Join(dir, "AGENTS.md"), activeDirectPreset)
		if !IsNonGitDirectProject(dir, allow) {
			t.Fatal("want true")
		}
	})
	t.Run("symlinked allowlist root", func(t *testing.T) {
		real := t.TempDir()
		dir := filepath.Join(real, "project")
		writePolicyFile(t, filepath.Join(dir, "AGENTS.md"), activeDirectPreset)
		link := filepath.Join(t.TempDir(), "repos")
		if err := os.Symlink(real, link); err != nil {
			t.Fatal(err)
		}
		if !IsNonGitDirectProject(dir, link) {
			t.Fatal("want true through symlinked allowlist root")
		}
	})
	t.Run("nonexistent allowlist or dir", func(t *testing.T) {
		if IsNonGitDirectProject("/repos/does-not-exist", "/repos") {
			t.Fatal("want false for nonexistent paths")
		}
		allow := t.TempDir()
		if IsNonGitDirectProject(filepath.Join(allow, "missing"), allow) {
			t.Fatal("want false for nonexistent dir")
		}
	})
	t.Run("dir escaping allowlist", func(t *testing.T) {
		allow := t.TempDir()
		outside := t.TempDir()
		writePolicyFile(t, filepath.Join(outside, "AGENTS.md"), activeDirectPreset)
		if IsNonGitDirectProject(outside, allow) {
			t.Fatal("want false for escaping dir")
		}
		link := filepath.Join(allow, "linked")
		if err := os.Symlink(outside, link); err != nil {
			t.Fatal(err)
		}
		if IsNonGitDirectProject(link, allow) {
			t.Fatal("want false for dir escaping via symlink")
		}
	})
	for _, kind := range []string{"dir", "file", "dangling"} {
		t.Run("git marker "+kind, func(t *testing.T) {
			allow := t.TempDir()
			dir := filepath.Join(allow, "project")
			writePolicyFile(t, filepath.Join(dir, "AGENTS.md"), activeDirectPreset)
			switch kind {
			case "dir":
				if err := os.Mkdir(filepath.Join(dir, ".git"), 0o755); err != nil {
					t.Fatal(err)
				}
			case "file":
				writePolicyFile(t, filepath.Join(dir, ".git"), "gitdir: /nowhere\n")
			case "dangling":
				if err := os.Symlink("/nonexistent/gitdir", filepath.Join(dir, ".git")); err != nil {
					t.Fatal(err)
				}
			}
			if IsNonGitDirectProject(dir, allow) {
				t.Fatal("want false when .git marker exists")
			}
		})
	}
	t.Run("nested inside parent git checkout", func(t *testing.T) {
		allow := t.TempDir()
		parent := filepath.Join(allow, "parent")
		if err := os.MkdirAll(filepath.Join(parent, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
		dir := filepath.Join(parent, "nested")
		writePolicyFile(t, filepath.Join(dir, "AGENTS.md"), activeDirectPreset)
		if IsNonGitDirectProject(dir, allow) {
			t.Fatal("want false for nested folder inside parent git checkout")
		}
	})
	t.Run("policy file variants", func(t *testing.T) {
		allow := t.TempDir()
		variants := map[string]func(t *testing.T, dir string){
			"missing": func(t *testing.T, dir string) {},
			"symlink": func(t *testing.T, dir string) {
				writePolicyFile(t, filepath.Join(dir, "real.md"), activeDirectPreset)
				if err := os.Symlink(filepath.Join(dir, "real.md"), filepath.Join(dir, "AGENTS.md")); err != nil {
					t.Fatal(err)
				}
			},
			"directory": func(t *testing.T, dir string) {
				if err := os.Mkdir(filepath.Join(dir, "AGENTS.md"), 0o755); err != nil {
					t.Fatal(err)
				}
			},
			"oversized": func(t *testing.T, dir string) {
				content := activeDirectPreset + strings.Repeat("x", maxPolicyBytes+1)
				writePolicyFile(t, filepath.Join(dir, "AGENTS.md"), content)
			},
			"git preset": func(t *testing.T, dir string) {
				writePolicyFile(t, filepath.Join(dir, "AGENTS.md"), "## Deploy policy\n**Preset: `single-branch`**\n")
			},
			"duplicate presets": func(t *testing.T, dir string) {
				writePolicyFile(t, filepath.Join(dir, "AGENTS.md"), "## Deploy policy\n**Preset: `single-branch`**\n**Preset: `direct`**\n")
			},
			"fenced only": func(t *testing.T, dir string) {
				writePolicyFile(t, filepath.Join(dir, "AGENTS.md"), "## Deploy policy\n```\n**Preset: `direct`**\n```\n")
			},
		}
		for name, setup := range variants {
			t.Run(name, func(t *testing.T) {
				dir := filepath.Join(t.TempDir(), "project")
				if err := os.MkdirAll(dir, 0o755); err != nil {
					t.Fatal(err)
				}
				setup(t, dir)
				if IsNonGitDirectProject(dir, allow) {
					t.Fatalf("want false for %s", name)
				}
			})
		}
	})
}
