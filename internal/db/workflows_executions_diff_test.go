package db

import (
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func TestGetRunDiffMeta(t *testing.T) {
	h, err := OpenInMemory(testCtx())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()

	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	validHead := strings.Repeat("a", 40)
	olderHead := strings.Repeat("b", 40)

	// 1. Finished build run (with a jaxos-emitted run-started that must be ignored,
	// and two run-finished rows so latest head_sha wins).
	insertRawEvent(t, h, "proj", "run-started", "wrapper", core.FormatTS(now.Add(-5*time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "111111111111", "kind": "build", "role": "builder", "target": "feat/diff",
	})
	insertRawEvent(t, h, "proj", "run-started", "jaxos", core.FormatTS(now.Add(-4*time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "111111111111", "kind": "spec", "role": "lead", "target": "wrong/target",
	})
	insertRawEvent(t, h, "proj", "run-finished", "wrapper", core.FormatTS(now.Add(-3*time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "111111111111", "role": "builder", "contract_status": "ok", "head_sha": olderHead,
	})
	insertRawEvent(t, h, "proj", "run-finished", "wrapper", core.FormatTS(now.Add(-2*time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "111111111111", "role": "builder", "contract_status": "ok", "head_sha": validHead,
	})

	meta, err := GetRunDiffMeta(testCtx(), h.Reader(), "proj", "111111111111")
	if err != nil {
		t.Fatalf("finished build lookup failed: %v", err)
	}
	if meta == nil {
		t.Fatalf("expected non-nil meta")
	}
	if meta.RunID != "111111111111" || meta.Project != "proj" || meta.Role != "builder" ||
		meta.Kind != "build" || meta.Target != "feat/diff" || meta.HeadSHA != validHead || !meta.Finished {
		t.Fatalf("unexpected finished build meta: %+v", meta)
	}

	// 2. Unfinished build run.
	insertRawEvent(t, h, "proj", "run-started", "wrapper", core.FormatTS(now.Add(-1*time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "222222222222", "kind": "build", "role": "builder", "target": "feat/wip",
	})
	unfinished, err := GetRunDiffMeta(testCtx(), h.Reader(), "proj", "222222222222")
	if err != nil {
		t.Fatalf("unfinished build lookup failed: %v", err)
	}
	if unfinished == nil || unfinished.Finished || unfinished.HeadSHA != "" ||
		unfinished.Kind != "build" || unfinished.Role != "builder" || unfinished.Target != "feat/wip" {
		t.Fatalf("unexpected unfinished meta: %+v", unfinished)
	}

	// 3. Diff review run (role=reviewer, kind=diff).
	insertRawEvent(t, h, "proj", "run-started", "wrapper", core.FormatTS(now), nil, nil, nil, map[string]any{
		"run_id": "333333333333", "kind": "diff", "role": "reviewer", "target": "feat/diff",
	})
	insertRawEvent(t, h, "proj", "run-finished", "wrapper", core.FormatTS(now.Add(time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "333333333333", "role": "reviewer", "contract_status": "ok", "verdict": "approve",
	})
	diffRun, err := GetRunDiffMeta(testCtx(), h.Reader(), "proj", "333333333333")
	if err != nil {
		t.Fatalf("diff review lookup failed: %v", err)
	}
	if diffRun == nil || !diffRun.Finished || diffRun.Kind != "diff" || diffRun.Role != "reviewer" || diffRun.Target != "feat/diff" || diffRun.HeadSHA != "" {
		t.Fatalf("unexpected diff review meta: %+v", diffRun)
	}

	// 4. Invalid head_sha (uppercase / wrong length) is ignored while Finished stays true.
	insertRawEvent(t, h, "proj", "run-started", "wrapper", core.FormatTS(now), nil, nil, nil, map[string]any{
		"run_id": "444444444444", "kind": "build", "role": "builder", "target": "feat/bad-sha",
	})
	insertRawEvent(t, h, "proj", "run-finished", "wrapper", core.FormatTS(now.Add(time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "444444444444", "role": "builder", "contract_status": "ok", "head_sha": "NOT-A-VALID-SHA",
	})
	badSha, err := GetRunDiffMeta(testCtx(), h.Reader(), "proj", "444444444444")
	if err != nil {
		t.Fatalf("bad sha lookup failed: %v", err)
	}
	if badSha == nil || !badSha.Finished || badSha.HeadSHA != "" {
		t.Fatalf("invalid head_sha must be ignored, got %+v", badSha)
	}

	// 5. Latest run-started emitted by jaxos sets Role while non-jaxos start supplies Kind and Target.
	insertRawEvent(t, h, "proj", "run-started", "wrapper", core.FormatTS(now), nil, nil, nil, map[string]any{
		"run_id": "555555555555", "kind": "build", "role": "builder", "target": "feat/latest-role",
	})
	insertRawEvent(t, h, "proj", "run-started", "jaxos", core.FormatTS(now.Add(time.Minute)), nil, nil, nil, map[string]any{
		"run_id": "555555555555", "kind": "spec", "role": "lead", "target": "wrong/target",
	})
	jaxosLatest, err := GetRunDiffMeta(testCtx(), h.Reader(), "proj", "555555555555")
	if err != nil {
		t.Fatalf("jaxos-latest lookup failed: %v", err)
	}
	if jaxosLatest == nil || jaxosLatest.Finished || jaxosLatest.Role != "lead" ||
		jaxosLatest.Kind != "build" || jaxosLatest.Target != "feat/latest-role" {
		t.Fatalf("unexpected jaxos-latest meta: %+v", jaxosLatest)
	}

	// 6. Run with only a jaxos-emitted run-started row still returns non-nil metadata with its Role.
	insertRawEvent(t, h, "proj", "run-started", "jaxos", core.FormatTS(now), nil, nil, nil, map[string]any{
		"run_id": "666666666666", "kind": "spec", "role": "lead", "target": "ignored/target",
	})
	jaxosOnly, err := GetRunDiffMeta(testCtx(), h.Reader(), "proj", "666666666666")
	if err != nil {
		t.Fatalf("jaxos-only lookup failed: %v", err)
	}
	if jaxosOnly == nil || jaxosOnly.Finished || jaxosOnly.Role != "lead" ||
		jaxosOnly.Kind != "" || jaxosOnly.Target != "" {
		t.Fatalf("unexpected jaxos-only meta: %+v", jaxosOnly)
	}

	// 7. Missing run returns (nil, nil).
	missing, err := GetRunDiffMeta(testCtx(), h.Reader(), "proj", "999999999999")
	if err != nil {
		t.Fatalf("missing run returned error: %v", err)
	}
	if missing != nil {
		t.Fatalf("expected nil for missing run, got %+v", missing)
	}
}
