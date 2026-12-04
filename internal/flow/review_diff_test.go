package flow

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type diffFixture struct {
	h        *dispatchHarness
	worktree string
	baseSHA  string
	headSHA  string
	planPath string
}

func newDiffFixture(t *testing.T) *diffFixture {
	t.Helper()
	h := newDispatchHarness(t)
	base := gitTest(t, h.repo, "rev-parse", "HEAD")
	planPath := h.writeFile("plan.md", "# Plan\n\nDo it.\n", 0o600)
	worktree := filepath.Join(h.root, "control-feat-p1")
	gitTest(t, h.repo, "worktree", "add", "-q", "-b", "feat/p1", worktree, base)
	if err := os.WriteFile(filepath.Join(worktree, "work.txt"), []byte("one\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	gitTest(t, worktree, "add", "work.txt")
	gitTest(t, worktree, "commit", "-q", "-m", "work")
	head := gitTest(t, worktree, "rev-parse", "HEAD")
	return &diffFixture{h: h, worktree: worktree, baseSHA: base, headSHA: head, planPath: planPath}
}

func (f *diffFixture) addBuilder(t *testing.T, runID, finishedHead string) {
	t.Helper()
	manifest := map[string]any{
		"kind": "build", "role": "builder", "project": "control", "phase": "p1",
		"repo": f.h.repo, "worktree": f.worktree, "branch": "feat/p1", "target": "feat/p1",
		"base_sha": f.baseSHA, "plan_path": f.planPath, "verify": "true",
		"runtime": "opencode-builder", "run_id": runID, "requested_profile": "default",
	}
	runDir := filepath.Join(f.h.repo, ".local", "runs", runID)
	if err := os.MkdirAll(runDir, 0o700); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(manifest)
	if err := os.WriteFile(filepath.Join(runDir, "manifest.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	f.h.insertEvent(runID, "control", "builder", "run-started", map[string]any{
		"phase": "p1", "runtime": "opencode-builder", "kind": "build", "target": "feat/p1",
		"repo": f.h.repo, "verify": "true", "session": "jax-control-build-" + runID,
		"requested_profile": "default",
	})
	f.h.insertEvent(runID, "control", "builder", "run-finished", map[string]any{
		"phase": "p1", "exit_code": 0, "contract_status": "ok", "result": "success",
		"head_sha": finishedHead,
	})
	reports := filepath.Join(f.worktree, ".local", "reports")
	if err := os.MkdirAll(reports, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(reports, runID+".tests.txt"), []byte("COMMAND: true\nEXIT: 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestDispatchDiffReviewReusesVerification(t *testing.T) {
	f := newDiffFixture(t)
	f.addBuilder(t, "bbbbbbbbbbbb", f.headSHA)
	f.h.runIDs = []string{"aaaaaaaaaaaa"}
	runID, err := DispatchDiffReview(f.h.e, ReviewArgs{Diff: "bbbbbbbbbbbb", Phase: "p1"})
	if err != nil {
		t.Fatalf("dispatch: %v", err)
	}
	manifest, err := readManifestNoFollow(filepath.Join(f.h.repo, ".local", "runs", runID, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	if strValue(manifest, "kind") != "diff" || strValue(manifest, "target") != "feat/p1" ||
		strValue(manifest, "base_sha") != f.baseSHA || strValue(manifest, "head_sha") != f.headSHA {
		t.Fatalf("manifest = %+v", manifest)
	}
	verify, _ := manifest["verify"].(map[string]any)
	if strValue(verify, "mode") != "reused" || strValue(verify, "reason") != "all-conditions-met" {
		t.Fatalf("verify = %+v", verify)
	}
	command := f.h.tmuxCalls[len(f.h.tmuxCalls)-1]
	if !strings.Contains(command[len(command)-1], shellQuote(f.h.exe)+" flow --run-worker ") {
		t.Fatalf("dispatch command = %v", command)
	}
}

func TestDispatchDiffReviewRerunsOnHeadChange(t *testing.T) {
	f := newDiffFixture(t)
	f.addBuilder(t, "bbbbbbbbbbbb", f.baseSHA)
	f.h.runIDs = []string{"aaaaaaaaaaaa"}
	runID, err := DispatchDiffReview(f.h.e, ReviewArgs{Diff: "bbbbbbbbbbbb", Phase: "p1"})
	if err != nil {
		t.Fatalf("dispatch: %v", err)
	}
	manifest, _ := readManifestNoFollow(filepath.Join(f.h.repo, ".local", "runs", runID, "manifest.json"))
	verify, _ := manifest["verify"].(map[string]any)
	if strValue(verify, "mode") != "rerun" || strValue(verify, "reason") != "head-sha-changed" {
		t.Fatalf("verify = %+v", verify)
	}
	tests, err := os.ReadFile(filepath.Join(f.worktree, ".local", "reports", "bbbbbbbbbbbb.tests.txt"))
	if err != nil || !strings.Contains(string(tests), "COMMAND: true") {
		t.Fatalf("tests = %q, %v", tests, err)
	}
}

func TestDispatchDiffReviewGuards(t *testing.T) {
	t.Run("review-running", func(t *testing.T) {
		f := newDiffFixture(t)
		f.addBuilder(t, "bbbbbbbbbbbb", f.headSHA)
		liveSession := "jax-control-diff-eeeeeeeeeeee"
		f.h.aliveSessions[liveSession] = true
		f.h.insertEvent("eeeeeeeeeeee", "control", "reviewer", "run-started", map[string]any{
			"phase": "p1", "runtime": "codex", "kind": "diff", "target": "feat/p1",
			"repo": f.h.repo, "session": liveSession,
		})
		_, err := DispatchDiffReview(f.h.e, ReviewArgs{Diff: "bbbbbbbbbbbb", Phase: "p1"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "review-running" {
			t.Fatalf("err = %v", err)
		}
		raw, readErr := os.ReadFile(filepath.Join(f.h.repo, ".local", "runs", "refusals.jsonl"))
		if readErr != nil || !strings.Contains(string(raw), `"reason":"review-running"`) {
			t.Fatalf("refusals = %q, %v", raw, readErr)
		}
	})
	t.Run("prior-review-accepted", func(t *testing.T) {
		f := newDiffFixture(t)
		f.addBuilder(t, "bbbbbbbbbbbb", f.headSHA)
		priorID := "dddddddddddd"
		priorManifest := map[string]any{
			"kind": "diff", "role": "reviewer", "project": "control", "phase": "p1",
			"repo": f.h.repo, "target": "feat/p1", "base_sha": f.baseSHA, "head_sha": f.baseSHA,
			"builder_run_id": "bbbbbbbbbbbb",
		}
		dir := filepath.Join(f.h.repo, ".local", "runs", priorID)
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		raw, _ := json.Marshal(priorManifest)
		if err := os.WriteFile(filepath.Join(dir, "manifest.json"), raw, 0o644); err != nil {
			t.Fatal(err)
		}
		f.h.insertEvent(priorID, "control", "reviewer", "run-started", map[string]any{
			"phase": "p1", "runtime": "codex", "kind": "diff", "target": "feat/p1",
			"repo": f.h.repo, "session": "jax-control-diff-" + priorID,
		})
		f.h.insertEvent(priorID, "control", "reviewer", "run-finished", map[string]any{
			"phase": "p1", "contract_status": "ok", "verdict": "approve", "summary": "looks good",
		})
		_, err := DispatchDiffReview(f.h.e, ReviewArgs{Diff: "bbbbbbbbbbbb", Phase: "p1"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "prior-review-accepted" {
			t.Fatalf("err = %v", err)
		}
		rawLedger, readErr := os.ReadFile(filepath.Join(f.h.repo, ".local", "runs", "refusals.jsonl"))
		if readErr != nil || !strings.Contains(string(rawLedger), `"reason":"prior-review-accepted"`) {
			t.Fatalf("refusals = %q, %v", rawLedger, readErr)
		}
	})
	t.Run("since-full-conflict", func(t *testing.T) {
		f := newDiffFixture(t)
		_, err := DispatchDiffReview(f.h.e, ReviewArgs{Diff: "bbbbbbbbbbbb", Since: "dddddddddddd", Full: "reason"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "since-full-conflict" {
			t.Fatalf("err = %v", err)
		}
	})
	t.Run("since-invalid", func(t *testing.T) {
		f := newDiffFixture(t)
		_, err := DispatchDiffReview(f.h.e, ReviewArgs{Diff: "bbbbbbbbbbbb", Since: "../bad"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "since-invalid" {
			t.Fatalf("err = %v", err)
		}
	})
}

func TestValidateSinceChainRefusals(t *testing.T) {
	f := newDiffFixture(t)
	valid := []map[string]any{
		{"target": "feat/p1", "builder_target": "feat/p1", "contract_status": "ok", "verdict": "approve",
			"base_sha": f.baseSHA, "head_sha": f.headSHA, "since_review_run_id": ""},
	}
	if code := validateSinceChain(f.h.e, valid, "feat/p1", f.baseSHA, f.worktree); code != "" {
		t.Fatalf("valid chain refused: %s", code)
	}
	lineage := []map[string]any{
		{"target": "other", "builder_target": "other", "contract_status": "ok", "verdict": "approve",
			"base_sha": f.baseSHA, "head_sha": f.headSHA},
	}
	if code := validateSinceChain(f.h.e, lineage, "feat/p1", f.baseSHA, f.worktree); code != "since-lineage-mismatch" {
		t.Fatalf("lineage = %s", code)
	}
	stale := []map[string]any{
		{"target": "feat/p1", "builder_target": "feat/p1", "contract_status": "ok", "verdict": "approve",
			"base_sha": f.headSHA, "head_sha": f.headSHA},
	}
	if code := validateSinceChain(f.h.e, stale, "feat/p1", f.baseSHA, f.worktree); code != "since-root-stale" {
		t.Fatalf("stale = %s", code)
	}
	nonTerminal := []map[string]any{
		{"target": "feat/p1", "builder_target": "feat/p1", "contract_status": "invalid", "verdict": "",
			"base_sha": f.baseSHA, "head_sha": f.headSHA},
	}
	if code := validateSinceChain(f.h.e, nonTerminal, "feat/p1", f.baseSHA, f.worktree); code != "since-not-terminal" {
		t.Fatalf("non-terminal = %s", code)
	}
}
