package db

import (
	"sync"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
)

func TestClaimStructuredAnswer(t *testing.T) {
	h := openMemory(t)
	q, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-1", "%1"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	outcome, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q.ID, Reply: "1: 2"}, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if !outcome.OK || outcome.Claim.ToolUseID == nil || *outcome.Claim.ToolUseID != "tu-1" {
		t.Fatalf("outcome = %#v", outcome)
	}
	if len(outcome.Claim.Answers) != 1 || outcome.Claim.Answers[0].Kind != "options" || outcome.Claim.Answers[0].Values[0] != 2 {
		t.Fatalf("answers = %#v", outcome.Claim.Answers)
	}
	if outcome.Claim.MutationID <= 0 {
		t.Fatalf("mutation = %d", outcome.Claim.MutationID)
	}
	again, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q.ID, Reply: "1: 2"}, baseNow)
	if err != nil || again.OK || again.Reason != "not-pending" {
		t.Fatalf("second = %#v err=%v", again, err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-answer'"); got != 1 {
		t.Fatalf("mutations = %d", got)
	}
}

func TestClaimStructuredAnswerConcurrent(t *testing.T) {
	h := openMemory(t)
	q, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-race", "%1"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	results := make([]ClaimOutcome, 2)
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i], _ = ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q.ID, Reply: "1: 1"}, baseNow)
		}(i)
	}
	wg.Wait()
	wins := 0
	for _, result := range results {
		if result.OK {
			wins++
		}
	}
	if wins != 1 {
		t.Fatalf("wins = %d", wins)
	}
}

func TestClaimStructuredAnswerRefusesMalformedAndPaneConflicts(t *testing.T) {
	h := openMemory(t)
	q, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-1", "%1"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if outcome, _ := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q.ID, Reply: "1: 9"}, baseNow); outcome.OK || outcome.Reason != "invalid-answer" {
		t.Fatalf("outcome = %#v", outcome)
	}
	first, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q.ID, Reply: "1: 1"}, baseNow)
	if err != nil || !first.OK {
		t.Fatalf("first = %#v err=%v", first, err)
	}
	// A second question on the same pane is blocked while the first is injecting.
	second, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-2", "%1"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if outcome, _ := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: second.ID, Reply: "1: 1"}, baseNow); outcome.OK || outcome.Reason != "not-pending" {
		t.Fatalf("pane lock outcome = %#v", outcome)
	}
}

func TestClaimFreeformAnswerGuards(t *testing.T) {
	h := openMemory(t)
	makeStopped := func() core.WorkflowEventRow {
		ev := core.IngressEvent{
			Project: testProject, Role: "lead", Type: "turn-stopped", Source: "deterministic",
			Emitter: "claude-stop", Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation),
			HarnessSession: strPtr("sess-1"), Payload: map[string]any{"capsule_status": "done"},
		}
		row, err := InsertWorkflowEvent(testCtx(), h.Writer(), ev, true, true, baseNow)
		if err != nil {
			t.Fatal(err)
		}
		return row
	}
	for _, tc := range []struct {
		reply  string
		reason string
	}{
		{"/help", "reply must not start with /"},
		{"   /help", "reply must not start with /"},
		{"line one\nline two", "newline"},
		{"hello\tworld", "control characters"},
		{string(make([]byte, core.WorkflowLimitFreeformReply+1)), "length"},
	} {
		row := makeStopped()
		outcome, err := ClaimFreeformAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: row.ID, Reply: tc.reply}, baseNow)
		if err != nil || outcome.OK || outcome.Reason != tc.reason {
			t.Fatalf("%q outcome=%#v err=%v want %s", tc.reply, outcome, err, tc.reason)
		}
	}
	row := makeStopped()
	outcome, err := ClaimFreeformAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: row.ID, Reply: "ship it"}, baseNow)
	if err != nil || !outcome.OK || outcome.Claim.Kind != "freeform" || *outcome.Claim.Text != "ship it" {
		t.Fatalf("outcome = %#v err=%v", outcome, err)
	}
	again, _ := ClaimFreeformAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: row.ID, Reply: "second"}, baseNow)
	if again.OK {
		t.Fatal("second freeform claim must fail")
	}
}

func TestClaimFreeformAnswerNotIdle(t *testing.T) {
	h := openMemory(t)
	stopped, err := InsertWorkflowEvent(testCtx(), h.Writer(), core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-stopped", Source: "deterministic",
		Emitter: "claude-stop", Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation),
		HarnessSession: strPtr("sess-1"), Payload: map[string]any{"capsule_status": "done"},
	}, true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic",
		Emitter: "claude-userprompt", Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation),
		HarnessSession: strPtr("sess-1"), Payload: map[string]any{},
	}, true, true, baseNow); err != nil {
		t.Fatal(err)
	}
	outcome, err := ClaimFreeformAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: stopped.ID, Reply: "ship it"}, baseNow)
	if err != nil || outcome.OK || outcome.Reason != "not-idle" {
		t.Fatalf("outcome = %#v err=%v", outcome, err)
	}
}

func TestFinishAnswerAndFailFinalization(t *testing.T) {
	h := openMemory(t)
	q, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-1", "%1"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	claimed, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q.ID, Reply: "1: 1"}, baseNow)
	if err != nil || !claimed.OK {
		t.Fatalf("claimed = %#v err=%v", claimed, err)
	}
	if err := FinishAnswer(testCtx(), h.Writer(), claimed.Claim, true, nil, baseNow); err != nil {
		t.Fatal(err)
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT status FROM workflow_answer_claims WHERE source_event_id = ?", q.ID); got != "done" {
		t.Fatalf("status = %s", got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE type = 'question-answered' AND json_extract(payload, '$.ok') = 1"); got != 1 {
		t.Fatalf("question-answered = %d", got)
	}

	q2, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-2", "%2"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	claimed2, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q2.ID, Reply: "1: 1"}, baseNow)
	if err != nil || !claimed2.OK {
		t.Fatalf("claimed2 = %#v err=%v", claimed2, err)
	}
	failed, err := FailAnswerFinalization(testCtx(), h.Writer(), claimed2.Claim, baseNow)
	if err != nil || !failed {
		t.Fatalf("failed=%v err=%v", failed, err)
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT status FROM workflow_answer_claims WHERE source_event_id = ?", q2.ID); got != "failed" {
		t.Fatalf("status = %s", got)
	}
	if again, _ := FailAnswerFinalization(testCtx(), h.Writer(), claimed2.Claim, baseNow); again {
		t.Fatal("second finalization must be a no-op")
	}
}
