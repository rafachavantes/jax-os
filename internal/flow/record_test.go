package flow

import (
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
)

const recordSeed = "---\nproject: Demo\nstage: spec\nbuilder: tech-lead\nflag: main client\ntmux: demo\nbranch: existing\narchived: false\nupdated: 2026-12-01T10:00:00-03:00\n---\n\n## Now\nOld summary.\n\n## Residuals\n- item one\n"

func setupRecordProject(t *testing.T, e *Env) (string, string) {
	t.Helper()
	project := filepath.Join(e.AllowlistRoot, "demo")
	writeFlowAgents(t, project, flowDirectPolicy)
	statusDir := filepath.Join(project, ".jax-os")
	if err := os.MkdirAll(statusDir, 0o755); err != nil {
		t.Fatal(err)
	}
	statusPath := filepath.Join(statusDir, "status.md")
	writeRecordStatus(t, statusPath, recordSeed)
	e.Cwd = func() (string, error) { return project, nil }
	return project, statusPath
}

func writeRecordStatus(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func statusText(t *testing.T, path string) string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func reportFrontmatter(t *testing.T, path string) map[string]string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	fields, _, _, ok := parseStatusFrontmatter(string(raw))
	if !ok {
		t.Fatalf("report frontmatter unparseable: %q", raw)
	}
	return fields
}

func withRecordID(t *testing.T, id string) {
	t.Helper()
	previous := recordIDGenerator
	recordIDGenerator = func(time.Time) string { return id }
	t.Cleanup(func() { recordIDGenerator = previous })
}

func TestRecordHappyPath(t *testing.T) {
	e, out, _ := testEnv(t)
	_, statusPath := setupRecordProject(t, e)
	reportPath, err := RunRecord(e, RecordArgs{
		Stage: "build", Summary: "Did the thing",
		Evidence: []string{"a", "b"}, Pending: []string{"next"},
	})
	if err != nil {
		t.Fatalf("record: %v", err)
	}
	if !regexp.MustCompile(`^direct-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}\.md$`).MatchString(filepath.Base(reportPath)) {
		t.Fatalf("report name = %s", filepath.Base(reportPath))
	}
	info, err := os.Stat(reportPath)
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("report mode = %v (%v), want 0600", info, err)
	}
	fields := reportFrontmatter(t, reportPath)
	if fields["kind"] != "direct" || fields["stage"] != "build" || fields["outcome"] != "in-progress" ||
		fields["summary"] != "Did the thing" || fields["project"] != "demo" {
		t.Fatalf("fields = %+v", fields)
	}
	if fields["record_id"] != strings.TrimSuffix(filepath.Base(reportPath), ".md") {
		t.Fatalf("record_id = %q", fields["record_id"])
	}
	if _, ok := fields["branch"]; ok {
		t.Fatalf("branch must be omitted: %+v", fields)
	}
	if _, ok := fields["gate"]; ok {
		t.Fatalf("gate must be omitted: %+v", fields)
	}
	if _, ok := fields["recorded_at"]; !ok {
		t.Fatal("recorded_at missing")
	}
	body, err := os.ReadFile(reportPath)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"## Verification & Evidence", "- a", "- b", "## Pending & Approvals", "- next"} {
		if !strings.Contains(string(body), want) {
			t.Fatalf("report missing %q:\n%s", want, body)
		}
	}
	status := statusText(t, statusPath)
	for _, want := range []string{
		"stage: build\n", "builder: direct\n", "branch: existing\n",
		"project: Demo\n", "flag: main client\n", "tmux: demo\n", "archived: false\n",
		"## Now\nDid the thing\n\n## Residuals\n- item one\n",
	} {
		if !strings.Contains(status, want) {
			t.Fatalf("status missing %q:\n%s", want, status)
		}
	}
	if strings.Contains(status, "gate:") {
		t.Fatalf("status gate not removed:\n%s", status)
	}
	if !strings.Contains(out.String(), "status.md updated (stage=build, outcome=in-progress)\n") ||
		!strings.Contains(out.String(), "report: "+reportPath+"\n") {
		t.Fatalf("stdout = %q", out.String())
	}
}

func TestRecordGitDirectProjects(t *testing.T) {
	t.Run("main checkout", func(t *testing.T) {
		e, _, _ := testEnv(t)
		project := filepath.Join(e.AllowlistRoot, "git-direct")
		newFlowGitRepo(t, project)
		writeFlowAgents(t, project, flowDirectPolicy)
		if err := os.MkdirAll(filepath.Join(project, ".jax-os"), 0o755); err != nil {
			t.Fatal(err)
		}
		writeRecordStatus(t, filepath.Join(project, ".jax-os", "status.md"), recordSeed)
		e.Cwd = func() (string, error) { return project, nil }
		if _, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "Git works"}); err != nil {
			t.Fatalf("record: %v", err)
		}
	})
	t.Run("separate git dir", func(t *testing.T) {
		e, _, _ := testEnv(t)
		project := filepath.Join(e.AllowlistRoot, "separate")
		if err := os.MkdirAll(project, 0o755); err != nil {
			t.Fatal(err)
		}
		external := filepath.Join(e.AllowlistRoot, "external-git")
		gitTest(t, project, "init", "-q", "--separate-git-dir", external, "-b", "main")
		writeFlowAgents(t, project, flowDirectPolicy)
		if err := os.MkdirAll(filepath.Join(project, ".jax-os"), 0o755); err != nil {
			t.Fatal(err)
		}
		writeRecordStatus(t, filepath.Join(project, ".jax-os", "status.md"), recordSeed)
		e.Cwd = func() (string, error) { return project, nil }
		if _, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "Separate git dir"}); err != nil {
			t.Fatalf("record: %v", err)
		}
	})
}

func TestRecordNoReport(t *testing.T) {
	e, out, _ := testEnv(t)
	project, statusPath := setupRecordProject(t, e)
	reportPath, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "Status only", NoReport: true})
	if err != nil || reportPath != "" {
		t.Fatalf("got (%q, %v)", reportPath, err)
	}
	if _, err := os.Stat(filepath.Join(project, ".local", "reports")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("--no-report must not create .local/reports")
	}
	status := statusText(t, statusPath)
	if !strings.Contains(status, "stage: build\n") || !strings.Contains(status, "## Now\nStatus only\n") {
		t.Fatalf("status = %q", status)
	}
	if out.String() != "status.md updated (stage=build)\n" {
		t.Fatalf("stdout = %q", out.String())
	}
}

func TestRecordBranchAndGate(t *testing.T) {
	t.Run("branch omitted preserves existing", func(t *testing.T) {
		e, _, _ := testEnv(t)
		_, statusPath := setupRecordProject(t, e)
		if _, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"}); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(statusText(t, statusPath), "branch: existing\n") {
			t.Fatalf("status = %q", statusText(t, statusPath))
		}
	})
	t.Run("branch written to report and status", func(t *testing.T) {
		e, _, _ := testEnv(t)
		_, statusPath := setupRecordProject(t, e)
		reportPath, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x", Branch: "dev-env", BranchSet: true})
		if err != nil {
			t.Fatal(err)
		}
		if fields := reportFrontmatter(t, reportPath); fields["branch"] != "dev-env" {
			t.Fatalf("report branch = %q", fields["branch"])
		}
		if !strings.Contains(statusText(t, statusPath), "branch: dev-env\n") {
			t.Fatalf("status = %q", statusText(t, statusPath))
		}
	})
	t.Run("gate removed when omitted", func(t *testing.T) {
		e, _, _ := testEnv(t)
		_, statusPath := setupRecordProject(t, e)
		seed := strings.Replace(recordSeed, "branch: existing\n", "branch: existing\ngate: blocked\n", 1)
		writeRecordStatus(t, statusPath, seed)
		if _, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"}); err != nil {
			t.Fatal(err)
		}
		if strings.Contains(statusText(t, statusPath), "gate:") {
			t.Fatalf("status = %q", statusText(t, statusPath))
		}
	})
	t.Run("gate written", func(t *testing.T) {
		e, _, _ := testEnv(t)
		_, statusPath := setupRecordProject(t, e)
		reportPath, err := RunRecord(e, RecordArgs{Stage: "ship", Summary: "x", Gate: "awaiting-approval", GateSet: true})
		if err != nil {
			t.Fatal(err)
		}
		if fields := reportFrontmatter(t, reportPath); fields["gate"] != "awaiting-approval" || fields["outcome"] != "in-progress" {
			t.Fatalf("fields = %+v", fields)
		}
		if !strings.Contains(statusText(t, statusPath), "gate: awaiting-approval\n") {
			t.Fatalf("status = %q", statusText(t, statusPath))
		}
	})
}

func TestRecordOutcomeDefaults(t *testing.T) {
	cases := []struct {
		name string
		args RecordArgs
		want string
	}{
		{"build default", RecordArgs{Stage: "build", Summary: "x"}, "in-progress"},
		{"ship default", RecordArgs{Stage: "ship", Summary: "x"}, "done"},
		{"ship awaiting", RecordArgs{Stage: "ship", Summary: "x", Gate: "awaiting-approval", GateSet: true}, "in-progress"},
		{"build blocked", RecordArgs{Stage: "build", Summary: "x", Gate: "blocked", GateSet: true}, "blocked"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, _, _ := testEnv(t)
			setupRecordProject(t, e)
			reportPath, err := RunRecord(e, tc.args)
			if err != nil {
				t.Fatal(err)
			}
			if fields := reportFrontmatter(t, reportPath); fields["outcome"] != tc.want {
				t.Fatalf("outcome = %q, want %q", fields["outcome"], tc.want)
			}
		})
	}
}

func TestRecordEmptySections(t *testing.T) {
	e, _, _ := testEnv(t)
	setupRecordProject(t, e)
	reportPath, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
	if err != nil {
		t.Fatal(err)
	}
	body, _ := os.ReadFile(reportPath)
	if !strings.Contains(string(body), "## Verification & Evidence\n\nNone recorded.\n") ||
		!strings.Contains(string(body), "## Pending & Approvals\n\nNone.\n") {
		t.Fatalf("body = %q", body)
	}
}

func TestRecordReplacesNowSection(t *testing.T) {
	e, _, _ := testEnv(t)
	_, statusPath := setupRecordProject(t, e)
	if _, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "One."}); err != nil {
		t.Fatal(err)
	}
	if _, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "Two."}); err != nil {
		t.Fatal(err)
	}
	status := statusText(t, statusPath)
	if !strings.Contains(status, "## Now\nTwo.\n") || strings.Contains(status, "One.") {
		t.Fatalf("status = %q", status)
	}
}

func TestRecordAdjacentEmptyNowKeepsResiduals(t *testing.T) {
	e, _, _ := testEnv(t)
	_, statusPath := setupRecordProject(t, e)
	seed := "---\nproject: Demo\nstage: spec\nbuilder: tech-lead\nupdated: 2026-12-01T10:00:00-03:00\n---\n\n## Now\n## Residuals\n- item\n"
	writeRecordStatus(t, statusPath, seed)
	if _, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "New."}); err != nil {
		t.Fatal(err)
	}
	if status := statusText(t, statusPath); !strings.Contains(status, "## Now\nNew.\n\n## Residuals\n- item\n") {
		t.Fatalf("status = %q", status)
	}
}

func TestRecordFlagRefusals(t *testing.T) {
	tooLongEvidence := make([]string, 5)
	for i := range tooLongEvidence {
		tooLongEvidence[i] = strings.Repeat("e", 4000)
	}
	combinedEvidence := []string{
		strings.Repeat("e", 3500),
		strings.Repeat("e", 3500),
		strings.Repeat("e", 3000),
	}
	combinedPending := []string{
		strings.Repeat("p", 3500),
		strings.Repeat("p", 3500),
		strings.Repeat("p", 3000),
	}
	cases := []struct {
		name string
		args RecordArgs
		want string
	}{
		{"missing stage", RecordArgs{Summary: "x"}, "record-invalid-stage"},
		{"bad stage", RecordArgs{Stage: "deploy", Summary: "x"}, "record-invalid-stage"},
		{"missing summary", RecordArgs{Stage: "build"}, "record-invalid-summary"},
		{"blank summary", RecordArgs{Stage: "build", Summary: "   "}, "record-invalid-summary"},
		{"newline summary", RecordArgs{Stage: "build", Summary: "a\nb"}, "record-invalid-summary"},
		{"trailing newline summary", RecordArgs{Stage: "build", Summary: "ok\n"}, "record-invalid-summary"},
		{"leading tab summary", RecordArgs{Stage: "build", Summary: "\tok"}, "record-invalid-summary"},
		{"long summary", RecordArgs{Stage: "build", Summary: strings.Repeat("x", 301)}, "record-invalid-summary"},
		{"heading summary", RecordArgs{Stage: "build", Summary: "  ## Heading"}, "record-invalid-summary"},
		{"blank branch", RecordArgs{Stage: "build", Summary: "x", Branch: " ", BranchSet: true}, "record-invalid-branch"},
		{"newline branch", RecordArgs{Stage: "build", Summary: "x", Branch: "a\nb", BranchSet: true}, "record-invalid-branch"},
		{"trailing newline branch", RecordArgs{Stage: "build", Summary: "x", Branch: "dev\n", BranchSet: true}, "record-invalid-branch"},
		{"leading tab branch", RecordArgs{Stage: "build", Summary: "x", Branch: "\tdev", BranchSet: true}, "record-invalid-branch"},
		{"long branch", RecordArgs{Stage: "build", Summary: "x", Branch: strings.Repeat("b", 129), BranchSet: true}, "record-invalid-branch"},
		{"bad gate", RecordArgs{Stage: "build", Summary: "x", Gate: "review", GateSet: true}, "record-invalid-gate"},
		{"bad outcome", RecordArgs{Stage: "build", Summary: "x", Outcome: "weird", OutcomeSet: true}, "record-invalid-outcome"},
		{"done with gate", RecordArgs{Stage: "build", Summary: "x", Outcome: "done", OutcomeSet: true, Gate: "awaiting-approval", GateSet: true}, "record-invalid-outcome"},
		{"blank evidence", RecordArgs{Stage: "build", Summary: "x", Evidence: []string{" "}}, "record-invalid-evidence"},
		{"newline evidence", RecordArgs{Stage: "build", Summary: "x", Evidence: []string{"a\nb"}}, "record-invalid-evidence"},
		{"trailing newline evidence", RecordArgs{Stage: "build", Summary: "x", Evidence: []string{"ok\n"}}, "record-invalid-evidence"},
		{"leading tab evidence", RecordArgs{Stage: "build", Summary: "x", Evidence: []string{"\tok"}}, "record-invalid-evidence"},
		{"blank pending", RecordArgs{Stage: "build", Summary: "x", Pending: []string{""}}, "record-invalid-pending"},
		{"trailing newline pending", RecordArgs{Stage: "build", Summary: "x", Pending: []string{"ok\n"}}, "record-invalid-pending"},
		{"leading tab pending", RecordArgs{Stage: "build", Summary: "x", Pending: []string{"\tok"}}, "record-invalid-pending"},
		{"long evidence", RecordArgs{Stage: "build", Summary: "x", Evidence: []string{strings.Repeat("e", 4001)}}, "record-field-too-long"},
		{"total too long", RecordArgs{Stage: "build", Summary: "x", Evidence: tooLongEvidence}, "record-field-too-long"},
		{"combined evidence and pending too long", RecordArgs{Stage: "build", Summary: "x", Evidence: combinedEvidence, Pending: combinedPending}, "record-field-too-long"},
		{"no-report evidence", RecordArgs{Stage: "build", Summary: "x", NoReport: true, Evidence: []string{"a"}}, "record-no-report-conflict"},
		{"no-report pending", RecordArgs{Stage: "build", Summary: "x", NoReport: true, Pending: []string{"a"}}, "record-no-report-conflict"},
		{"no-report outcome", RecordArgs{Stage: "build", Summary: "x", NoReport: true, Outcome: "done", OutcomeSet: true}, "record-no-report-conflict"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, _, _ := testEnv(t)
			_, statusPath := setupRecordProject(t, e)
			before := statusText(t, statusPath)
			_, err := RunRecord(e, tc.args)
			requireRefusal(t, err, tc.want)
			if got := statusText(t, statusPath); got != before {
				t.Fatal("refusal must not modify status.md")
			}
		})
	}
}

func TestRecordSecretRefusals(t *testing.T) {
	cases := []struct {
		name string
		args RecordArgs
	}{
		{"http url", RecordArgs{Stage: "build", Summary: "see http://example.com"}},
		{"https upper", RecordArgs{Stage: "build", Summary: "HTTPS://example.com"}},
		{"scheme relative", RecordArgs{Stage: "build", Summary: "see //cdn.example.com/a"}},
		{"markdown link", RecordArgs{Stage: "build", Summary: "[proof](//host/tok)"}},
		{"query with value", RecordArgs{Stage: "build", Summary: "reports/out?token=abc"}},
		{"query bare", RecordArgs{Stage: "build", Summary: "/path?opaque"}},
		{"query in evidence", RecordArgs{Stage: "build", Summary: "x", Evidence: []string{"/api/check?id=1"}}},
		{"openai key", RecordArgs{Stage: "build", Summary: "sk-abcdefghijklmnopqrstuvwxyz"}},
		{"jwt", RecordArgs{Stage: "build", Summary: "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJl"}},
		{"github token", RecordArgs{Stage: "build", Summary: "ghp_abcdefghijklmnopqrstuvwxyz01234"}},
		{"aws key", RecordArgs{Stage: "build", Summary: "AKIAIOSFODNN7EXAMPLE"}},
		{"private key", RecordArgs{Stage: "build", Summary: "-----BEGIN RSA PRIVATE KEY----- x -----END RSA PRIVATE KEY-----"}},
		{"credential url", RecordArgs{Stage: "build", Summary: "postgres://user:pass@host/db"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, _, _ := testEnv(t)
			_, statusPath := setupRecordProject(t, e)
			before := statusText(t, statusPath)
			_, err := RunRecord(e, tc.args)
			requireRefusal(t, err, "record-secret-detected")
			if got := statusText(t, statusPath); got != before {
				t.Fatal("refusal must not modify status.md")
			}
		})
	}
	t.Run("prose question allowed", func(t *testing.T) {
		e, _, _ := testEnv(t)
		setupRecordProject(t, e)
		if _, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "Publish to live?"}); err != nil {
			t.Fatalf("question refused: %v", err)
		}
	})
}

func TestRecordRedactsGenericSecrets(t *testing.T) {
	e, _, _ := testEnv(t)
	_, statusPath := setupRecordProject(t, e)
	reportPath, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "rotate api_key=mysecretvalue123 now"})
	if err != nil {
		t.Fatal(err)
	}
	body, _ := os.ReadFile(reportPath)
	status := statusText(t, statusPath)
	for _, text := range []string{string(body), status} {
		if strings.Contains(text, "mysecretvalue123") || !strings.Contains(text, "[REDACTED]") {
			t.Fatalf("value not redacted:\n%s", text)
		}
	}
}

func TestRecordRootRefusals(t *testing.T) {
	t.Run("outside allowlist", func(t *testing.T) {
		e, _, _ := testEnv(t)
		outside := t.TempDir()
		writeFlowAgents(t, outside, flowDirectPolicy)
		if err := os.MkdirAll(filepath.Join(outside, ".jax-os"), 0o755); err != nil {
			t.Fatal(err)
		}
		writeRecordStatus(t, filepath.Join(outside, ".jax-os", "status.md"), recordSeed)
		e.Cwd = func() (string, error) { return outside, nil }
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		requireRefusal(t, err, "path-outside-allowlist")
	})
	t.Run("corrupt git marker", func(t *testing.T) {
		e, _, _ := testEnv(t)
		project, _ := setupRecordProject(t, e)
		if err := os.WriteFile(filepath.Join(project, ".git"), []byte("not a gitdir\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		requireRefusal(t, err, "not-a-git-toplevel")
	})
	t.Run("corrupt ancestor marker", func(t *testing.T) {
		e, _, _ := testEnv(t)
		ancestor := filepath.Join(e.AllowlistRoot, "ancestor")
		if err := os.MkdirAll(ancestor, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(ancestor, ".git"), []byte("not a gitdir\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		project := filepath.Join(ancestor, "demo")
		writeFlowAgents(t, project, flowDirectPolicy)
		if err := os.MkdirAll(filepath.Join(project, ".jax-os"), 0o755); err != nil {
			t.Fatal(err)
		}
		writeRecordStatus(t, filepath.Join(project, ".jax-os", "status.md"), recordSeed)
		e.Cwd = func() (string, error) { return project, nil }
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		requireRefusal(t, err, "not-a-git-toplevel")
	})
	t.Run("linked worktree", func(t *testing.T) {
		e, _, _ := testEnv(t)
		control := filepath.Join(e.AllowlistRoot, "control")
		newFlowGitRepo(t, control)
		writeFlowAgents(t, control, flowDirectPolicy)
		if err := os.WriteFile(filepath.Join(control, ".gitignore"), []byte("AGENTS.md\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		gitTest(t, control, "add", ".gitignore")
		gitTest(t, control, "commit", "-q", "-m", "base")
		worktree := filepath.Join(e.AllowlistRoot, "control-feat")
		gitTest(t, control, "worktree", "add", "-q", "-b", "feat/r", worktree, "main")
		if err := os.MkdirAll(filepath.Join(worktree, ".jax-os"), 0o755); err != nil {
			t.Fatal(err)
		}
		writeRecordStatus(t, filepath.Join(worktree, ".jax-os", "status.md"), recordSeed)
		e.Cwd = func() (string, error) { return worktree, nil }
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		requireRefusal(t, err, "record-linked-worktree")
	})
	t.Run("policy variants", func(t *testing.T) {
		cases := []struct {
			name  string
			setup func(t *testing.T, project string)
			want  string
		}{
			{"escaping symlink", func(t *testing.T, project string) {
				outside := filepath.Join(filepath.Dir(project), "outside.md")
				if err := os.WriteFile(outside, []byte(flowDirectPolicy), 0o644); err != nil {
					t.Fatal(err)
				}
				if err := os.Remove(filepath.Join(project, "AGENTS.md")); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(outside, filepath.Join(project, "AGENTS.md")); err != nil {
					t.Fatal(err)
				}
			}, "path-outside-allowlist"},
			{"non-regular", func(t *testing.T, project string) {
				if err := os.Remove(filepath.Join(project, "AGENTS.md")); err != nil {
					t.Fatal(err)
				}
				if err := os.Mkdir(filepath.Join(project, "AGENTS.md"), 0o755); err != nil {
					t.Fatal(err)
				}
			}, "preset-unknown"},
			{"git preset", func(t *testing.T, project string) {
				writeFlowAgents(t, project, "## Deploy policy\n**Preset: `single-branch`**\n")
			}, "preset-not-direct"},
			{"missing policy", func(t *testing.T, project string) {
				if err := os.Remove(filepath.Join(project, "AGENTS.md")); err != nil {
					t.Fatal(err)
				}
			}, "preset-not-direct"},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				e, _, _ := testEnv(t)
				project, _ := setupRecordProject(t, e)
				tc.setup(t, project)
				_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
				requireRefusal(t, err, tc.want)
			})
		}
	})
}

func TestRecordDestinationRefusals(t *testing.T) {
	t.Run("missing status dir", func(t *testing.T) {
		e, _, _ := testEnv(t)
		project := filepath.Join(e.AllowlistRoot, "demo")
		writeFlowAgents(t, project, flowDirectPolicy)
		e.Cwd = func() (string, error) { return project, nil }
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		requireRefusal(t, err, "status-missing")
		if _, statErr := os.Stat(filepath.Join(project, ".local", "reports")); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatal("refusal must not publish a report")
		}
	})
	t.Run("missing status file", func(t *testing.T) {
		e, _, _ := testEnv(t)
		project := filepath.Join(e.AllowlistRoot, "demo")
		writeFlowAgents(t, project, flowDirectPolicy)
		if err := os.MkdirAll(filepath.Join(project, ".jax-os"), 0o755); err != nil {
			t.Fatal(err)
		}
		e.Cwd = func() (string, error) { return project, nil }
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		requireRefusal(t, err, "status-missing")
		if _, statErr := os.Stat(filepath.Join(project, ".local", "reports")); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatal("refusal must not publish a report")
		}
	})
	t.Run("unparseable status", func(t *testing.T) {
		e, _, _ := testEnv(t)
		_, statusPath := setupRecordProject(t, e)
		writeRecordStatus(t, statusPath, "no frontmatter\n")
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		requireRefusal(t, err, "status-invalid")
	})
	symlinkCases := []struct {
		name  string
		setup func(t *testing.T, project, statusPath string)
	}{
		{"status dir", func(t *testing.T, project, statusPath string) {
			external := t.TempDir()
			if err := os.MkdirAll(filepath.Join(external, ".jax-os"), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(external, ".jax-os", "status.md"), []byte(recordSeed), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.RemoveAll(filepath.Join(project, ".jax-os")); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(filepath.Join(external, ".jax-os"), filepath.Join(project, ".jax-os")); err != nil {
				t.Fatal(err)
			}
		}},
		{"status file", func(t *testing.T, project, statusPath string) {
			external := filepath.Join(project, "external-status.md")
			if err := os.WriteFile(external, []byte(recordSeed), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.Remove(statusPath); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(external, statusPath); err != nil {
				t.Fatal(err)
			}
		}},
		{"local dir", func(t *testing.T, project, statusPath string) {
			external := t.TempDir()
			if err := os.Symlink(external, filepath.Join(project, ".local")); err != nil {
				t.Fatal(err)
			}
		}},
		{"reports dir", func(t *testing.T, project, statusPath string) {
			external := t.TempDir()
			if err := os.MkdirAll(filepath.Join(project, ".local"), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(external, filepath.Join(project, ".local", "reports")); err != nil {
				t.Fatal(err)
			}
		}},
		{"status lock", func(t *testing.T, project, statusPath string) {
			lockDir := filepath.Join(project, ".local", "runs", "locks")
			if err := os.MkdirAll(lockDir, 0o755); err != nil {
				t.Fatal(err)
			}
			external := filepath.Join(project, "external.lock")
			if err := os.WriteFile(external, []byte{}, 0o600); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(external, filepath.Join(lockDir, "status.lock")); err != nil {
				t.Fatal(err)
			}
		}},
	}
	for _, tc := range symlinkCases {
		t.Run("symlink "+tc.name, func(t *testing.T) {
			e, _, _ := testEnv(t)
			project, statusPath := setupRecordProject(t, e)
			tc.setup(t, project, statusPath)
			_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
			requireRefusal(t, err, "path-outside-allowlist")
		})
	}
	t.Run("non-directory reports", func(t *testing.T) {
		e, _, _ := testEnv(t)
		project, statusPath := setupRecordProject(t, e)
		before := statusText(t, statusPath)
		if err := os.MkdirAll(filepath.Join(project, ".local"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(project, ".local", "reports"), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		requireRefusal(t, err, "report-write-failed")
		if statusText(t, statusPath) != before {
			t.Fatal("refusal must not modify status.md")
		}
	})
}

func TestRecordAtomicFailureSemantics(t *testing.T) {
	t.Run("temp collision leaves file untouched", func(t *testing.T) {
		e, _, _ := testEnv(t)
		project, statusPath := setupRecordProject(t, e)
		withRecordID(t, "direct-testabc")
		reportsDir := filepath.Join(project, ".local", "reports")
		if err := os.MkdirAll(reportsDir, 0o755); err != nil {
			t.Fatal(err)
		}
		tmpPath := filepath.Join(reportsDir, ".direct-testabc.md.tmp")
		if err := os.WriteFile(tmpPath, []byte("pre-existing\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		before := statusText(t, statusPath)
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		requireRefusal(t, err, "report-write-failed")
		if raw, readErr := os.ReadFile(tmpPath); readErr != nil || string(raw) != "pre-existing\n" {
			t.Fatalf("pre-existing temp file changed: %q (%v)", raw, readErr)
		}
		if _, statErr := os.Stat(filepath.Join(reportsDir, "direct-testabc.md")); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatal("final report must not exist")
		}
		if statusText(t, statusPath) != before {
			t.Fatal("status.md must be unchanged")
		}
	})
	t.Run("fsync failure keeps published report", func(t *testing.T) {
		e, _, _ := testEnv(t)
		project, statusPath := setupRecordProject(t, e)
		withRecordID(t, "direct-fsync1")
		previous := recordTestFsync
		recordTestFsync = func(int) error { return errors.New("boom") }
		t.Cleanup(func() { recordTestFsync = previous })
		before := statusText(t, statusPath)
		reportPath, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "report-write-failed" {
			t.Fatalf("err = %v", err)
		}
		if reportPath == "" || !strings.Contains(refusal.Hint, reportPath) {
			t.Fatalf("hint = %q, path = %q", refusal.Hint, reportPath)
		}
		if _, statErr := os.Stat(filepath.Join(project, ".local", "reports", "direct-fsync1.md")); statErr != nil {
			t.Fatal("published report must remain")
		}
		if statusText(t, statusPath) != before {
			t.Fatal("status.md must be unchanged")
		}
	})
	t.Run("status failure after publish", func(t *testing.T) {
		e, _, _ := testEnv(t)
		_, statusPath := setupRecordProject(t, e)
		previous := recordTestAfterPublish
		recordTestAfterPublish = func(string) { _ = os.Remove(statusPath) }
		t.Cleanup(func() { recordTestAfterPublish = previous })
		reportPath, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "status-write-failed" {
			t.Fatalf("err = %v", err)
		}
		if reportPath == "" || !strings.Contains(refusal.Hint, "report already written: "+reportPath) {
			t.Fatalf("hint = %q, path = %q", refusal.Hint, reportPath)
		}
		if _, statErr := os.Stat(reportPath); statErr != nil {
			t.Fatal("report must remain published")
		}
	})
	t.Run("no-report status failure has no hint", func(t *testing.T) {
		e, _, _ := testEnv(t)
		_, statusPath := setupRecordProject(t, e)
		previous := recordTestAfterPublish
		recordTestAfterPublish = func(string) { _ = os.Remove(statusPath) }
		t.Cleanup(func() { recordTestAfterPublish = previous })
		_, err := RunRecord(e, RecordArgs{Stage: "build", Summary: "x", NoReport: true})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "status-write-failed" || refusal.Hint != "" {
			t.Fatalf("err = %v", err)
		}
	})
}

func TestRecordCLI(t *testing.T) {
	e, out, _ := testEnv(t)
	setupRecordProject(t, e)
	code := RunCLI([]string{"record", "--stage", "build", "--summary", "Did", "--evidence", "a", "--evidence", "b"}, e)
	if code != 0 {
		t.Fatalf("code = %d, stderr = %s", code, e.Stderr)
	}
	if !strings.Contains(out.String(), "status.md updated (stage=build, outcome=in-progress)\n") ||
		!strings.Contains(out.String(), "report: ") {
		t.Fatalf("stdout = %q", out.String())
	}
	help := &Env{Stdout: out, Stderr: e.Stderr}
	if RunCLI([]string{"--help"}, help) != 0 {
		t.Fatal("help failed")
	}
	if !strings.Contains(out.String(), "record") {
		t.Fatal("help must list record")
	}
}
