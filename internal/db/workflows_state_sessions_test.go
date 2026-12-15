package db

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func readWorkflowSessionStateRow(ctx context.Context, writer *DbWriter, transport, project, key string) (*workflowSessionStateRow, error) {
	var row *workflowSessionStateRow
	err := writer.probeRead(ctx, func(conn *sql.Conn) error {
		var err error
		row, err = scanWorkflowSessionStateRow(conn.QueryRowContext(ctx,
			"SELECT "+workflowSessionStateColumns+" FROM workflow_session_state WHERE transport = ? AND project = ? AND session_key = ?",
			transport, project, key))
		if errors.Is(err, sql.ErrNoRows) {
			row = nil
			return nil
		}
		return err
	})
	return row, err
}

func sessionState(t *testing.T, w *DbWriter, transport, project, key string) workflowSessionStateRow {
	t.Helper()
	row, err := readWorkflowSessionStateRow(testCtx(), w, transport, project, key)
	if err != nil {
		t.Fatal(err)
	}
	if row == nil {
		t.Fatalf("missing session state %s/%s/%s", transport, project, key)
	}
	return *row
}

func sessionStateDump(t *testing.T, w *DbWriter) []workflowSessionStateRow {
	t.Helper()
	out := make([]workflowSessionStateRow, 0)
	err := w.probeRead(testCtx(), func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(testCtx(),
			"SELECT "+workflowSessionStateColumns+" FROM workflow_session_state ORDER BY transport, project, session_key")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			row, err := scanWorkflowSessionStateRow(rows)
			if err != nil {
				return err
			}
			out = append(out, *row)
		}
		return rows.Err()
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func insertResolved(t *testing.T, h *DbHandle, project, pane, incarnation, tool string, now time.Duration) int64 {
	t.Helper()
	ev := core.IngressEvent{
		Project: project, Role: "lead", Type: "question-resolved", Source: "deterministic", Emitter: "claude-posttool",
		Pane: strPtr(pane), TmuxIncarnation: strPtr(incarnation), Payload: map[string]any{"tool_use_id": tool},
	}
	row, err := InsertWorkflowEvent(testCtx(), h.Writer(), ev, true, true, baseNow.Add(now))
	if err != nil {
		t.Fatal(err)
	}
	return row.ID
}

func TestWorkflowSessionStatePendingQuestions(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	key := core.PaneKey("%1", testIncarnation)

	q1, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-1", "%1"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	row := sessionState(t, h.Writer(), "pane", testProject, key)
	if !row.PendingQuestionID.Valid || row.PendingQuestionID.Int64 != q1.ID {
		t.Fatalf("pending after q1 = %+v", row)
	}
	if !row.LastEventID.Valid || row.LastEventID.Int64 != q1.ID || row.LastEventTS.String != FormatTS(baseNow) {
		t.Fatalf("last event = %+v", row)
	}
	if row.NewestSession.Valid || !row.NewestSessionEventID.Valid || row.NewestSessionEventID.Int64 != q1.ID {
		t.Fatalf("newest session absence = %+v %+v", row.NewestSession, row.NewestSessionEventID)
	}
	if !row.AnswerSourceID.Valid || row.AnswerSourceID.Int64 != q1.ID || row.ClaimStatus.Valid || row.SuccessfulAnswerEventID.Valid {
		t.Fatalf("answer state = %+v", row)
	}

	q2, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-2", "%1"), true, true, baseNow.Add(time.Second))
	if err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.PendingQuestionID.Int64 != q2.ID || row.AnswerSourceID.Int64 != q2.ID {
		t.Fatalf("pending after q2 = %+v", row)
	}
	// Resolving the newer question makes the prior eligible question reappear.
	insertResolved(t, h, testProject, "%1", testIncarnation, "tu-2", 2*time.Second)
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if !row.PendingQuestionID.Valid || row.PendingQuestionID.Int64 != q1.ID || row.AnswerSourceID.Int64 != q1.ID {
		t.Fatalf("pending after resolving q2 = %+v", row)
	}

	// A resolution by another tool ID does not close the question.
	q3, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-3", "%1"), true, true, baseNow.Add(3*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	insertResolved(t, h, testProject, "%1", testIncarnation, "different-tool", 4*time.Second)
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.PendingQuestionID.Int64 != q3.ID {
		t.Fatalf("unrelated resolution closed question: %+v", row)
	}
	// Resolution is scoped to the pane.
	insertResolved(t, h, testProject, "%2", testIncarnation, "tu-3", 5*time.Second)
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.PendingQuestionID.Int64 != q3.ID {
		t.Fatalf("other-pane resolution closed question: %+v", row)
	}
	insertResolved(t, h, "other-project", "%1", testIncarnation, "tu-3", 6*time.Second)
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.PendingQuestionID.Int64 != q3.ID {
		t.Fatalf("other-project resolution closed question: %+v", row)
	}
	insertResolved(t, h, testProject, "%1", testIncarnation, "tu-3", 7*time.Second)
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.PendingQuestionID.Int64 != q1.ID {
		t.Fatalf("pending after resolving q3 = %+v", row)
	}

	// A later stop removes the displayed question.
	stop, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%1", map[string]any{
		"capsule_rule": "tag", "capsule_status": "blocked",
	}), true, true, baseNow.Add(8*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.PendingQuestionID.Valid || !row.LastTurnStopID.Valid || row.LastTurnStopID.Int64 != stop.ID {
		t.Fatalf("after stop = %+v", row)
	}
	if !row.AnswerSourceID.Valid || row.AnswerSourceID.Int64 != stop.ID {
		t.Fatalf("answer source after stop = %+v", row.AnswerSourceID)
	}
	if row.StopStatus.String != "blocked" || row.StopRule.String != "tag" {
		t.Fatalf("stop classification = %+v", row)
	}

	// A pane-less question stays local and creates no pane state row.
	beforeCount := len(sessionStateDump(t, h.Writer()))
	paneLess := questionEvent("tu-local", "%9")
	paneLess.Pane = nil
	paneLess.TmuxIncarnation = nil
	localRow, err := InsertWorkflowEvent(testCtx(), h.Writer(), paneLess, true, true, baseNow.Add(9*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if localRow.Delivery != "local" {
		t.Fatalf("pane-less delivery = %q", localRow.Delivery)
	}
	if got := len(sessionStateDump(t, h.Writer())); got != beforeCount {
		t.Fatalf("pane-less question created state: %d -> %d", beforeCount, got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-question-expired'"); got != 1 {
		t.Fatalf("expired mutations = %d", got)
	}
}

func TestWorkflowSessionStateStopEditsAndPrompt(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	key := core.PaneKey("%2", testIncarnation)
	stop1, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%2", map[string]any{"message_tail": "ambiguous prose"}), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	row := sessionState(t, h.Writer(), "pane", testProject, key)
	if row.StopStatus.String != "unknown" || row.StopRule.String != "deferred" || row.LastTurnStopID.Int64 != stop1.ID {
		t.Fatalf("deferred stop = %+v", row)
	}
	// Indeterminate abandonment updates the persisted classification.
	settled, err := ClassifyDeferredWorkflowEvent(testCtx(), h.Writer(), stop1.ID, ClassifyOutcome{Indeterminate: true})
	if err != nil || !settled {
		t.Fatalf("indeterminate settled=%v err=%v", settled, err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.StopStatus.String != "unknown" || row.StopRule.String != "abandoned" {
		t.Fatalf("indeterminate state = %+v", row)
	}

	// Attempt-limit abandonment.
	stop2, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%3", map[string]any{"message_tail": "ambiguous"}), true, true, baseNow.Add(time.Second))
	if err != nil {
		t.Fatal(err)
	}
	key3 := core.PaneKey("%3", testIncarnation)
	for i := 1; i <= 5; i++ {
		if settled, err := ClassifyDeferredWorkflowEvent(testCtx(), h.Writer(), stop2.ID, ClassifyOutcome{Failed: true}); err != nil || !settled {
			t.Fatalf("attempt %d settled=%v err=%v", i, settled, err)
		}
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key3)
	if row.StopRule.String != "abandoned" {
		t.Fatalf("attempt-limit state = %+v", row)
	}

	// A newer stop wins; editing the older deferred stop must not replace it.
	stopOlder, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%4", map[string]any{"message_tail": "ambiguous"}), true, true, baseNow.Add(2*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	stopNewer, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%4", map[string]any{
		"capsule_rule": "tag", "capsule_status": "done",
	}), true, true, baseNow.Add(3*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	key4 := core.PaneKey("%4", testIncarnation)
	if settled, err := ClassifyDeferredWorkflowEvent(testCtx(), h.Writer(), stopOlder.ID, ClassifyOutcome{Status: "needs_input"}); err != nil || !settled {
		t.Fatalf("older edit settled=%v err=%v", settled, err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key4)
	if row.LastTurnStopID.Int64 != stopNewer.ID || row.StopStatus.String != "done" || row.StopRule.String != "tag" {
		t.Fatalf("older edit replaced newer stop: %+v", row)
	}
	if got := scanWriterOne[string](t, h.Writer(), "SELECT json_extract(payload, '$.capsule_rule') FROM workflow_events WHERE id = ?", stopOlder.ID); got != "classified" {
		t.Fatalf("older stop edit not applied: %q", got)
	}

	// A newer prompt updates the turn start selector.
	prompt := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "claude-userprompt",
		Pane: strPtr("%4"), TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{},
	}
	promptRow, err := InsertWorkflowEvent(testCtx(), h.Writer(), prompt, true, true, baseNow.Add(4*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key4)
	if !row.LastTurnStartID.Valid || row.LastTurnStartID.Int64 != promptRow.ID || row.LastEventID.Int64 != promptRow.ID {
		t.Fatalf("prompt state = %+v", row)
	}
}

func TestWorkflowSessionStateSessionEvidenceAndKeys(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	key := core.PaneKey("%5", testIncarnation)
	withSession := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "claude-userprompt",
		Pane: strPtr("%5"), TmuxIncarnation: strPtr(testIncarnation), HarnessSession: strPtr("sess-a"), Payload: map[string]any{},
	}
	first, err := InsertWorkflowEvent(testCtx(), h.Writer(), withSession, true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	row := sessionState(t, h.Writer(), "pane", testProject, key)
	if !row.NewestSession.Valid || row.NewestSession.String != "sess-a" || row.NewestSessionEventID.Int64 != first.ID {
		t.Fatalf("newest session = %+v", row)
	}
	if !row.LastSession.Valid || row.LastSession.String != "sess-a" || row.LastSessionEventID.Int64 != first.ID {
		t.Fatalf("last session = %+v", row)
	}
	// An event without a session makes newest absence visible while preserving
	// the last nonempty session evidence.
	absent := withSession
	absent.HarnessSession = nil
	absent.Payload = map[string]any{"message_tail": "x"}
	second, err := InsertWorkflowEvent(testCtx(), h.Writer(), absent, true, true, baseNow.Add(time.Second))
	if err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.NewestSession.Valid || !row.NewestSessionEventID.Valid || row.NewestSessionEventID.Int64 != second.ID {
		t.Fatalf("newest absence = %+v", row)
	}
	if !row.LastSession.Valid || row.LastSession.String != "sess-a" || row.LastSessionEventID.Int64 != first.ID {
		t.Fatalf("last nonempty session = %+v", row)
	}
	// Takeover: a new session on the same pane becomes the newest and last.
	withSession.HarnessSession = strPtr("sess-b")
	third, err := InsertWorkflowEvent(testCtx(), h.Writer(), withSession, true, true, baseNow.Add(2*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.NewestSession.String != "sess-b" || row.LastSession.String != "sess-b" || row.LastSessionEventID.Int64 != third.ID {
		t.Fatalf("takeover = %+v", row)
	}

	// The same pane number with a new incarnation is a separate key.
	newIncarnation := "100:201"
	reused := withSession
	reused.TmuxIncarnation = strPtr(newIncarnation)
	reusedEvent, err := InsertWorkflowEvent(testCtx(), h.Writer(), reused, true, true, baseNow.Add(3*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	reusedKey := core.PaneKey("%5", newIncarnation)
	row = sessionState(t, h.Writer(), "pane", testProject, reusedKey)
	if row.LastEventID.Int64 != reusedEvent.ID || row.Pane.String != "%5" || row.TmuxIncarnation.String != newIncarnation {
		t.Fatalf("reused pane = %+v", row)
	}
	oldRow := sessionState(t, h.Writer(), "pane", testProject, key)
	if oldRow.LastEventID.Int64 != third.ID {
		t.Fatalf("old incarnation changed: %+v", oldRow)
	}

	// Codex thread keys are separate from pane keys; codex events never become
	// pane evidence even when they carry a pane.
	thread := "11111111-1111-4111-8111-111111111111"
	codexPrompt := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "codex-userprompt",
		HarnessSession: strPtr(thread), Pane: strPtr("%5"), TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{},
	}
	cp, err := InsertWorkflowEvent(testCtx(), h.Writer(), codexPrompt, true, true, baseNow.Add(4*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	unchanged := sessionState(t, h.Writer(), "pane", testProject, key)
	if unchanged.LastEventID.Int64 != third.ID || unchanged.NewestSession.String != "sess-b" {
		t.Fatalf("codex event entered pane state: %+v", unchanged)
	}
	codexRow := sessionState(t, h.Writer(), "codex", testProject, thread)
	if codexRow.LastEventID.Int64 != cp.ID || codexRow.LastTurnStartID.Int64 != cp.ID {
		t.Fatalf("codex start state = %+v", codexRow)
	}
	if codexRow.LastSession.String != thread || codexRow.NewestSession.String != thread {
		t.Fatalf("codex session evidence = %+v", codexRow)
	}
	codexStop := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-stopped", Source: "deterministic", Emitter: "codex-stop",
		HarnessSession: strPtr(thread), Pane: strPtr("%5"), TmuxIncarnation: strPtr(testIncarnation),
		Payload: map[string]any{"capsule_rule": "tag", "capsule_status": "done"},
	}
	cs, err := InsertWorkflowEvent(testCtx(), h.Writer(), codexStop, true, true, baseNow.Add(5*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	codexRow = sessionState(t, h.Writer(), "codex", testProject, thread)
	if codexRow.LastTurnStopID.Int64 != cs.ID || codexRow.StopStatus.String != "done" || codexRow.StopRule.String != "tag" {
		t.Fatalf("codex stop = %+v", codexRow)
	}
	if !codexRow.AnswerSourceID.Valid || codexRow.AnswerSourceID.Int64 != cs.ID {
		t.Fatalf("codex answer source = %+v", codexRow)
	}
	codexAttention := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "attention-needed", Source: "deterministic", Emitter: "codex-permission",
		HarnessSession: strPtr(thread), Pane: strPtr("%5"), TmuxIncarnation: strPtr(testIncarnation),
		Payload: map[string]any{"reason": "permission"},
	}
	ca, err := InsertWorkflowEvent(testCtx(), h.Writer(), codexAttention, true, true, baseNow.Add(6*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	codexRow = sessionState(t, h.Writer(), "codex", testProject, thread)
	if codexRow.LastAttentionID.Int64 != ca.ID {
		t.Fatalf("codex attention = %+v", codexRow)
	}
	if paneAfter := sessionState(t, h.Writer(), "pane", testProject, key); paneAfter.LastEventID.Int64 != third.ID {
		t.Fatalf("codex stop entered pane state: %+v", paneAfter)
	}
}

func TestWorkflowSessionStateProjectsAndRegistration(t *testing.T) {
	h := openTestHandle(t)
	pane := "%6"
	incarnation := "10:20"
	key := core.PaneKey(pane, incarnation)
	// A registration with no events still counts as a pane row.
	err := UpsertWorkflowSession(testCtx(), h.Writer(), core.WorkflowSessionInput{
		Project: "proj-a", Session: "sess-a", Pane: pane, TmuxIncarnation: incarnation, Role: "lead",
	}, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	row := sessionState(t, h.Writer(), "pane", "proj-a", key)
	if row.LastEventID.Valid || !row.RegistrationSession.Valid || row.RegistrationSession.String != "sess-a" || row.RegisteredAt.String != FormatTS(baseNow) {
		t.Fatalf("registration-only row = %+v", row)
	}
	// Events in two projects keep separate rows.
	eventIn := func(project string, offset int) int64 {
		t.Helper()
		ev := core.IngressEvent{
			Project: project, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "claude-userprompt",
			Pane: strPtr(pane), TmuxIncarnation: strPtr(incarnation), HarnessSession: strPtr("sess-" + project), Payload: map[string]any{},
		}
		res, err := InsertWorkflowEvent(testCtx(), h.Writer(), ev, true, true, baseNow.Add(time.Duration(offset)*time.Second))
		if err != nil {
			t.Fatal(err)
		}
		return res.ID
	}
	aEvent := eventIn("proj-a", 1)
	bEvent := eventIn("proj-b", 2)
	rowA := sessionState(t, h.Writer(), "pane", "proj-a", key)
	if rowA.LastEventID.Int64 != aEvent || rowA.NewestSession.String != "sess-proj-a" || rowA.RegistrationSession.String != "sess-a" {
		t.Fatalf("proj-a row = %+v", rowA)
	}
	rowB := sessionState(t, h.Writer(), "pane", "proj-b", key)
	if rowB.LastEventID.Int64 != bEvent || rowB.NewestSession.String != "sess-proj-b" || rowB.RegistrationSession.Valid {
		t.Fatalf("proj-b row = %+v", rowB)
	}
	// Registration replacement clears the old association without dropping
	// events in the former project and creates a registration-only new row.
	err = UpsertWorkflowSession(testCtx(), h.Writer(), core.WorkflowSessionInput{
		Project: "proj-c", Session: "sess-c", Pane: pane, TmuxIncarnation: incarnation, Role: "lead",
	}, baseNow.Add(3*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	rowA = sessionState(t, h.Writer(), "pane", "proj-a", key)
	if rowA.RegistrationSession.Valid || rowA.RegisteredAt.Valid {
		t.Fatalf("stale registration kept on proj-a: %+v", rowA)
	}
	if rowA.LastEventID.Int64 != aEvent || rowA.NewestSession.String != "sess-proj-a" {
		t.Fatalf("proj-a events dropped on replacement: %+v", rowA)
	}
	rowC := sessionState(t, h.Writer(), "pane", "proj-c", key)
	if rowC.LastEventID.Valid || rowC.RegistrationSession.String != "sess-c" || rowC.RegisteredAt.String != FormatTS(baseNow.Add(3*time.Second)) {
		t.Fatalf("proj-c registration row = %+v", rowC)
	}
	// The stored timestamps preserve the registration-wins-ties rule.
	if !rowA.LastEventTS.Valid || rowA.LastEventTS.String != FormatTS(baseNow.Add(time.Second)) {
		t.Fatalf("event timestamp = %+v", rowA.LastEventTS)
	}
}

func TestWorkflowSessionStateClaimsAndAnswers(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	key := core.PaneKey("%7", testIncarnation)
	q1, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-1", "%7"), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	q2, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-2", "%7"), true, true, baseNow.Add(time.Second))
	if err != nil {
		t.Fatal(err)
	}
	outcome, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q2.ID, Reply: "1: 1"}, baseNow.Add(2*time.Second))
	if err != nil || !outcome.OK {
		t.Fatalf("claim = %+v err=%v", outcome, err)
	}
	row := sessionState(t, h.Writer(), "pane", testProject, key)
	if row.PendingQuestionID.Valid && row.PendingQuestionID.Int64 != q1.ID {
		t.Fatalf("claimed question still displayed: %+v", row)
	}
	if !row.AnswerSourceID.Valid || row.AnswerSourceID.Int64 != q2.ID || !row.ClaimStatus.Valid || row.ClaimStatus.String != "injecting" {
		t.Fatalf("claim state = %+v", row)
	}
	if row.SuccessfulAnswerEventID.Valid {
		t.Fatalf("injecting claim fabricated success: %+v", row)
	}
	if err := FinishAnswer(testCtx(), h.Writer(), outcome.Claim, true, nil, baseNow.Add(3*time.Second)); err != nil {
		t.Fatal(err)
	}
	answeredID := scanReaderOne[int64](t, h.Reader(), "SELECT MAX(id) FROM workflow_events WHERE type = 'question-answered'")
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if !row.ClaimStatus.Valid || row.ClaimStatus.String != "done" || !row.SuccessfulAnswerEventID.Valid || row.SuccessfulAnswerEventID.Int64 != answeredID {
		t.Fatalf("successful answer state = %+v", row)
	}
	if row.PendingQuestionID.Int64 != q1.ID {
		t.Fatalf("prior eligible question not restored after claim: %+v", row)
	}

	// Failed finalization must not fabricate success.
	q3, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-3", "%7"), true, true, baseNow.Add(4*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	failedClaim, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q3.ID, Reply: "1: 1"}, baseNow.Add(5*time.Second))
	if err != nil || !failedClaim.OK {
		t.Fatalf("failed claim = %+v err=%v", failedClaim, err)
	}
	reason := "boom"
	if err := FinishAnswer(testCtx(), h.Writer(), failedClaim.Claim, false, &reason, baseNow.Add(6*time.Second)); err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if !row.AnswerSourceID.Valid || row.AnswerSourceID.Int64 != q3.ID || row.ClaimStatus.String != "failed" || row.SuccessfulAnswerEventID.Valid {
		t.Fatalf("failed finalization state = %+v", row)
	}

	// FailAnswerFinalization without an event updates the claim state.
	q4, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-4", "%7"), true, true, baseNow.Add(7*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	stuckClaim, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q4.ID, Reply: "1: 1"}, baseNow.Add(8*time.Second))
	if err != nil || !stuckClaim.OK {
		t.Fatalf("stuck claim = %+v err=%v", stuckClaim, err)
	}
	failed, err := FailAnswerFinalization(testCtx(), h.Writer(), stuckClaim.Claim, baseNow.Add(9*time.Second))
	if err != nil || !failed {
		t.Fatalf("fail finalization failed=%v err=%v", failed, err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.ClaimStatus.String != "failed" || row.SuccessfulAnswerEventID.Valid {
		t.Fatalf("fail-without-event state = %+v", row)
	}

	// AbandonInjectingAnswers updates the claim state without an event.
	abandonKey := core.PaneKey("%12", testIncarnation)
	abandonQuestion, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-abandon", "%12"), true, true, baseNow.Add(10*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	abandonClaim, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: abandonQuestion.ID, Reply: "1: 1"}, baseNow.Add(11*time.Second))
	if err != nil || !abandonClaim.OK {
		t.Fatalf("abandon claim = %+v err=%v", abandonClaim, err)
	}
	if count, err := AbandonInjectingAnswers(testCtx(), h.Writer()); err != nil || count != 1 {
		t.Fatalf("abandoned count=%d err=%v", count, err)
	}
	abandonRow := sessionState(t, h.Writer(), "pane", testProject, abandonKey)
	if !abandonRow.AnswerSourceID.Valid || abandonRow.AnswerSourceID.Int64 != abandonQuestion.ID || abandonRow.ClaimStatus.String != "abandoned" || abandonRow.SuccessfulAnswerEventID.Valid {
		t.Fatalf("abandoned state = %+v", abandonRow)
	}

	// Pending -> delivered preserves eligibility and does not change state.
	stopKey := core.PaneKey("%8", testIncarnation)
	pending, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-pending", "%8"), true, true, baseNow.Add(11*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if pending.Delivery != "pending" {
		t.Fatalf("pending delivery = %q", pending.Delivery)
	}
	before := sessionState(t, h.Writer(), "pane", testProject, stopKey)
	if changed, err := MarkWorkflowEventsDelivered(testCtx(), h.Writer(), []int64{pending.ID}, baseNow.Add(12*time.Second)); err != nil || changed != 1 {
		t.Fatalf("mark delivered changed=%d err=%v", changed, err)
	}
	after := sessionState(t, h.Writer(), "pane", testProject, stopKey)
	if before != after {
		t.Fatalf("delivery changed session facts:\n before %+v\n after %+v", before, after)
	}
	if after.PendingQuestionID.Int64 != pending.ID {
		t.Fatalf("delivered question ineligible: %+v", after)
	}
}

func TestWorkflowSessionStateFreeformAndLegacyAnswers(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	key := core.PaneKey("%9", testIncarnation)
	stopWithSession := stopEvent("%9", map[string]any{
		"capsule_rule": "tag", "capsule_status": "needs_input",
	})
	stopWithSession.HarnessSession = strPtr("sess-free")
	stop, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopWithSession, true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	claim, err := ClaimFreeformAnswer(testCtx(), h.Writer(), core.AnswerRequest{
		QuestionEventID: stop.ID, Reply: "yes",
	}, baseNow.Add(time.Second))
	if err != nil || !claim.OK {
		t.Fatalf("freeform claim = %+v err=%v", claim, err)
	}
	row := sessionState(t, h.Writer(), "pane", testProject, key)
	if row.AnswerSourceID.Int64 != stop.ID || row.ClaimStatus.String != "injecting" || row.SuccessfulAnswerEventID.Valid {
		t.Fatalf("freeform claim state = %+v", row)
	}
	if err := FinishAnswer(testCtx(), h.Writer(), claim.Claim, true, nil, baseNow.Add(2*time.Second)); err != nil {
		t.Fatal(err)
	}
	answeredID := scanReaderOne[int64](t, h.Reader(), "SELECT MAX(id) FROM workflow_events WHERE type = 'question-answered'")
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.ClaimStatus.String != "done" || row.SuccessfulAnswerEventID.Int64 != answeredID || row.StopStatus.String != "needs_input" {
		t.Fatalf("freeform answered state = %+v", row)
	}

	// A legacy successful answer without kind/role keeps only its source ID and ok.
	legacyKey := core.PaneKey("%10", testIncarnation)
	legacyQuestion := seedWorkflowEvent(t, h.Writer(), workflowEventSeed{
		Project: testProject, Role: "lead", Type: "question", Emitter: "claude-pretool",
		Pane: strPtr("%10"), Incarnation: strPtr(testIncarnation), Delivery: "pending",
		Payload: map[string]any{"tool_use_id": "tu-legacy", "questions": []any{}},
	})
	legacyAnswered := seedWorkflowEvent(t, h.Writer(), workflowEventSeed{
		Project: testProject, Role: "lead", Type: "question-answered", Emitter: "jaxos",
		Payload: map[string]any{"question_event_id": legacyQuestion, "ok": true},
	})
	seedWorkflowEvent(t, h.Writer(), workflowEventSeed{
		Project: testProject, Role: "lead", Type: "question-answered", Emitter: "jaxos",
		Payload: map[string]any{"question_event_id": fmt.Sprint(legacyQuestion), "ok": true},
	})
	if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := rebuildWorkflowStateTx(testCtx(), tx)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	legacyRow := sessionState(t, h.Writer(), "pane", testProject, legacyKey)
	if !legacyRow.AnswerSourceID.Valid || legacyRow.AnswerSourceID.Int64 != legacyQuestion {
		t.Fatalf("legacy answer source = %+v", legacyRow)
	}
	if legacyRow.ClaimStatus.Valid {
		t.Fatalf("legacy answer fabricated claim: %+v", legacyRow.ClaimStatus)
	}
	if !legacyRow.SuccessfulAnswerEventID.Valid || legacyRow.SuccessfulAnswerEventID.Int64 != legacyAnswered {
		t.Fatalf("legacy answer success = %+v", legacyRow.SuccessfulAnswerEventID)
	}
}

func TestWorkflowSessionStateTelemetrySyntheticAlertsAndPruning(t *testing.T) {
	previous := workflowPruneState.Swap(0)
	t.Cleanup(func() { workflowPruneState.Store(previous) })
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	key := core.PaneKey("%1", testIncarnation)
	first, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%1", map[string]any{
		"capsule_rule": "tag", "capsule_status": "needs_input",
	}), true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	// Telemetry is excluded from durable evidence even while it remains retained.
	telemetry := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "tool-used", Source: "deterministic", Emitter: "claude-toolused",
		Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{"tool": "Bash"},
	}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), telemetry, true, true, baseNow.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	row := sessionState(t, h.Writer(), "pane", testProject, key)
	if row.LastEventID.Int64 != first.ID || row.StopStatus.String != "needs_input" {
		t.Fatalf("telemetry entered facts: %+v", row)
	}
	// A stale synthetic alert must not replace agent evidence.
	synthetic := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "attention-needed", Source: "deterministic", Emitter: "jaxos",
		Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation),
		Payload: map[string]any{"reason": "no-signal", "reference_event_id": first.ID},
	}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), synthetic, true, true, baseNow.Add(2*time.Second)); err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.LastEventID.Int64 != first.ID || row.LastAttentionID.Valid || row.StopStatus.String != "needs_input" {
		t.Fatalf("synthetic alert entered facts: %+v", row)
	}

	// Old prunable telemetry is deleted by actual insertion pruning; old
	// retained turns stay in facts and replay.
	oldTelemetry := seedWorkflowEvent(t, h.Writer(), workflowEventSeed{
		TS: FormatTS(baseNow.Add(-3 * core.HookTelemetryRetention)), Project: testProject, Role: "lead",
		Type: "tool-used", Emitter: "claude-toolused", Pane: strPtr("%1"), Incarnation: strPtr(testIncarnation),
		Payload: map[string]any{"tool": "old"},
	})
	oldStopKey := core.PaneKey("%11", testIncarnation)
	oldStop := seedWorkflowEvent(t, h.Writer(), workflowEventSeed{
		TS: FormatTS(baseNow.Add(-2 * core.HookTelemetryRetention)), Project: testProject, Role: "lead",
		Type: "turn-stopped", Emitter: "claude-stop", Pane: strPtr("%11"), Incarnation: strPtr(testIncarnation),
		Payload: map[string]any{"capsule_status": "done", "capsule_rule": "tag"},
	})
	pruneTrigger := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "claude-userprompt",
		Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{},
	}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), pruneTrigger, true, true, baseNow.Add(2*time.Minute)); err != nil {
		t.Fatal(err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE id = ?", oldTelemetry); got != 0 {
		t.Fatalf("old telemetry not pruned: %d", got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE id = ?", oldStop); got != 1 {
		t.Fatal("old retained turn was pruned")
	}
	if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := rebuildWorkflowStateTx(testCtx(), tx)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	oldRow := sessionState(t, h.Writer(), "pane", testProject, oldStopKey)
	if oldRow.LastEventID.Int64 != oldStop || oldRow.StopStatus.String != "done" {
		t.Fatalf("old retained turn missing from replay: %+v", oldRow)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, key)
	if row.LastAttentionID.Valid || row.LastEventID.Int64 != scanReaderOne[int64](t, h.Reader(), "SELECT MAX(id) FROM workflow_events") {
		t.Fatalf("replay used synthetic/telemetry evidence: %+v", row)
	}
}

func TestWorkflowSessionStateRebuildParityAndCorrection(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	// Populate representative pane, codex, question, claim and answer rows.
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-1", "%1"), true, true, baseNow); err != nil {
		t.Fatal(err)
	}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%1", map[string]any{
		"capsule_rule": "tag", "capsule_status": "blocked",
	}), true, true, baseNow.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	thread := "22222222-2222-4222-8222-222222222222"
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "codex-userprompt",
		HarnessSession: strPtr(thread), Pane: strPtr("%2"), TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{},
	}, true, true, baseNow.Add(2*time.Second)); err != nil {
		t.Fatal(err)
	}
	if err := UpsertWorkflowSession(testCtx(), h.Writer(), core.WorkflowSessionInput{
		Project: "proj-reg", Session: "sess-reg", Pane: "%3", TmuxIncarnation: testIncarnation, Role: "lead",
	}, baseNow.Add(3*time.Second)); err != nil {
		t.Fatal(err)
	}
	before := sessionStateDump(t, h.Writer())
	if len(before) != 3 {
		t.Fatalf("expected 3 rows, got %d: %+v", len(before), before)
	}
	// Corrupt derived rows and verify rebuild restores the full table.
	execWrite(t, h.Writer(),
		"UPDATE workflow_session_state SET pending_question_id = 999999, stop_status = 'bogus', last_event_id = NULL",
		"DELETE FROM workflow_session_state WHERE transport = 'codex'",
		"INSERT INTO workflow_session_state (transport, project, session_key, answer_source_id) VALUES ('pane', 'bogus', 'bogus', 42)")
	if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		counts, err := rebuildWorkflowStateTx(testCtx(), tx)
		if err != nil {
			return err
		}
		if counts.Sessions != len(before) {
			return fmt.Errorf("rebuilt sessions = %d want %d", counts.Sessions, len(before))
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	after := sessionStateDump(t, h.Writer())
	if fmt.Sprintf("%+v", before) != fmt.Sprintf("%+v", after) {
		t.Fatalf("rebuild mismatch:\n before %+v\n after  %+v", before, after)
	}
}

func TestWorkflowSessionStateRollbackOnProjectionFailure(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	key := core.PaneKey("%1", testIncarnation)
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-1", "%1"), true, true, baseNow); err != nil {
		t.Fatal(err)
	}
	claim, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: 1, Reply: "1: 1"}, baseNow.Add(time.Second))
	if err != nil || !claim.OK {
		t.Fatalf("claim = %+v err=%v", claim, err)
	}
	execWrite(t, h.Writer(),
		"CREATE TRIGGER fail_session_state BEFORE UPDATE ON workflow_session_state BEGIN SELECT RAISE(ABORT, 'projection failure'); END",
		"CREATE TRIGGER fail_session_state_insert BEFORE INSERT ON workflow_session_state BEGIN SELECT RAISE(ABORT, 'projection failure'); END")
	beforeState := sessionState(t, h.Writer(), "pane", testProject, key)
	eventsBefore := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events")
	mutationsBefore := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations")
	if err := FinishAnswer(testCtx(), h.Writer(), claim.Claim, true, nil, baseNow.Add(2*time.Second)); err == nil {
		t.Fatal("FinishAnswer succeeded despite projection failure")
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT status FROM workflow_answer_claims WHERE source_event_id = 1"); got != "injecting" {
		t.Fatalf("claim status after rollback = %q", got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events"); got != eventsBefore {
		t.Fatalf("answer event survived rollback: %d -> %d", eventsBefore, got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-answer' AND json_extract(payload, '$.outcome') = 'done'"); got != 0 {
		t.Fatalf("audit mutation survived rollback: %d", got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != mutationsBefore {
		t.Fatalf("mutations after rollback = %d want %d", got, mutationsBefore)
	}
	if afterState := sessionState(t, h.Writer(), "pane", testProject, key); afterState != beforeState {
		t.Fatalf("session facts changed on rollback:\n before %+v\n after  %+v", beforeState, afterState)
	}

	// Event insert rollback keeps event, audit and derived state together.
	execWrite(t, h.Writer(),
		"CREATE TRIGGER fail_run_state BEFORE INSERT ON workflow_run_state BEGIN SELECT RAISE(ABORT, 'projection failure'); END")
	runEventsBefore := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE type = 'run-finished'")
	runMutationsBefore := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations")
	finish := core.IngressEvent{RunID: strPtr("aaaaaaaaaaaa"), Project: "p2", Role: "builder", Type: "run-finished",
		Source: "deterministic", Emitter: "wrapper", Payload: map[string]any{"contract_status": "ok", "result": "success"}}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), finish, true, true, baseNow.Add(3*time.Second)); err == nil {
		t.Fatal("run insert succeeded despite projection failure")
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE type = 'run-finished'"); got != runEventsBefore {
		t.Fatalf("run event survived rollback: %d -> %d", runEventsBefore, got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != runMutationsBefore {
		t.Fatalf("mutations after run rollback = %d want %d", got, runMutationsBefore)
	}
	if row, err := readWorkflowRunStateRow(testCtx(), h.Writer(), "p2", "aaaaaaaaaaaa"); err != nil || row != nil {
		t.Fatalf("run facts survived rollback: %+v err=%v", row, err)
	}
}

func TestWorkflowSessionStateFullRowFixture(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	key := core.PaneKey("%1", testIncarnation)
	start := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "claude-userprompt",
		Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation), HarnessSession: strPtr("sess-a"), Payload: map[string]any{},
	}
	started, err := InsertWorkflowEvent(testCtx(), h.Writer(), start, true, true, baseNow)
	if err != nil {
		t.Fatal(err)
	}
	question := questionEvent("tu-1", "%1")
	question.HarnessSession = strPtr("sess-a")
	asked, err := InsertWorkflowEvent(testCtx(), h.Writer(), question, true, true, baseNow.Add(time.Second))
	if err != nil {
		t.Fatal(err)
	}
	attention := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "attention-needed", Source: "behavioral", Emitter: "claude-notification",
		Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{"reason": "needs input"},
	}
	attentionRow, err := InsertWorkflowEvent(testCtx(), h.Writer(), attention, true, true, baseNow.Add(2*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	stopped, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%1", map[string]any{
		"capsule_rule": "tag", "capsule_status": "blocked",
	}), true, true, baseNow.Add(3*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if err := UpsertWorkflowSession(testCtx(), h.Writer(), core.WorkflowSessionInput{
		Project: testProject, Session: "sess-reg", Pane: "%1", TmuxIncarnation: testIncarnation, Role: "lead",
	}, baseNow.Add(4*time.Second)); err != nil {
		t.Fatal(err)
	}

	thread := "33333333-3333-4333-8333-333333333333"
	codexStart := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "codex-userprompt",
		HarnessSession: strPtr(thread), Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{},
	}
	codexStarted, err := InsertWorkflowEvent(testCtx(), h.Writer(), codexStart, true, true, baseNow.Add(5*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	codexStop := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-stopped", Source: "deterministic", Emitter: "codex-stop",
		HarnessSession: strPtr(thread), Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation),
		Payload: map[string]any{"capsule_rule": "tag", "capsule_status": "done"},
	}
	codexStopped, err := InsertWorkflowEvent(testCtx(), h.Writer(), codexStop, true, true, baseNow.Add(6*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	codexAttention := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "attention-needed", Source: "deterministic", Emitter: "codex-permission",
		HarnessSession: strPtr(thread), Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation),
		Payload: map[string]any{"reason": "permission"},
	}
	codexAttended, err := InsertWorkflowEvent(testCtx(), h.Writer(), codexAttention, true, true, baseNow.Add(7*time.Second))
	if err != nil {
		t.Fatal(err)
	}

	expectedPane := workflowSessionStateRow{
		Transport: "pane", Project: testProject, SessionKey: key,
		Pane: nullString("%1"), TmuxIncarnation: nullString(testIncarnation),
		LastEventID: validInt64(stopped.ID), LastEventTS: nullString(FormatTS(baseNow.Add(3 * time.Second))),
		NewestSession: sql.NullString{}, NewestSessionEventID: validInt64(stopped.ID),
		LastSession: nullString("sess-a"), LastSessionEventID: validInt64(asked.ID),
		LastTurnStartID: validInt64(started.ID), LastTurnStopID: validInt64(stopped.ID), LastAttentionID: validInt64(attentionRow.ID),
		StopStatus: nullString("blocked"), StopRule: nullString("tag"),
		PendingQuestionID: sql.NullInt64{}, AnswerSourceID: validInt64(stopped.ID),
		ClaimStatus: sql.NullString{}, SuccessfulAnswerEventID: sql.NullInt64{},
		RegistrationSession: nullString("sess-reg"), RegisteredAt: nullString(FormatTS(baseNow.Add(4 * time.Second))),
	}
	if got := sessionState(t, h.Writer(), "pane", testProject, key); got != expectedPane {
		t.Fatalf("pane row mismatch:\n got %+v\nwant %+v", got, expectedPane)
	}
	expectedCodex := workflowSessionStateRow{
		Transport: "codex", Project: testProject, SessionKey: thread,
		LastEventID: validInt64(codexAttended.ID), LastEventTS: nullString(FormatTS(baseNow.Add(7 * time.Second))),
		NewestSession: nullString(thread), NewestSessionEventID: validInt64(codexAttended.ID),
		LastSession: nullString(thread), LastSessionEventID: validInt64(codexAttended.ID),
		LastTurnStartID: validInt64(codexStarted.ID), LastTurnStopID: validInt64(codexStopped.ID),
		LastAttentionID: validInt64(codexAttended.ID),
		StopStatus:      nullString("done"), StopRule: nullString("tag"),
		AnswerSourceID: validInt64(codexStopped.ID),
	}
	if got := sessionState(t, h.Writer(), "codex", testProject, thread); got != expectedCodex {
		t.Fatalf("codex row mismatch:\n got %+v\nwant %+v", got, expectedCodex)
	}
}

func TestWorkflowSessionStateIncrementalMatchesRebuild(t *testing.T) {
	h := openTestHandle(t)
	setAfkAllForward(t, h)
	at := func(seconds int) time.Time { return baseNow.Add(time.Duration(seconds) * time.Second) }
	checkRepair := func(step string) {
		t.Helper()
		live := sessionStateDump(t, h.Writer())
		if err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
			_, err := rebuildWorkflowStateTx(testCtx(), tx)
			return err
		}); err != nil {
			t.Fatalf("%s rebuild: %v", step, err)
		}
		repaired := sessionStateDump(t, h.Writer())
		if fmt.Sprintf("%+v", live) != fmt.Sprintf("%+v", repaired) {
			t.Fatalf("%s repair mismatch:\n live     %+v\n repaired %+v", step, live, repaired)
		}
	}

	paneKey := core.PaneKey("%1", testIncarnation)
	prompt := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "claude-userprompt",
		Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation), HarnessSession: strPtr("sess-a"), Payload: map[string]any{},
	}
	firstPrompt, err := InsertWorkflowEvent(testCtx(), h.Writer(), prompt, true, true, at(0))
	if err != nil {
		t.Fatal(err)
	}
	stop1, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%1", map[string]any{"message_tail": "ambiguous"}), true, true, at(1))
	if err != nil {
		t.Fatal(err)
	}
	stop2, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%1", map[string]any{
		"capsule_rule": "tag", "capsule_status": "done",
	}), true, true, at(2))
	if err != nil {
		t.Fatal(err)
	}
	if settled, err := ClassifyDeferredWorkflowEvent(testCtx(), h.Writer(), stop1.ID, ClassifyOutcome{Status: "needs_input"}); err != nil || !settled {
		t.Fatalf("older stop edit settled=%v err=%v", settled, err)
	}
	row := sessionState(t, h.Writer(), "pane", testProject, paneKey)
	if row.LastTurnStopID.Int64 != stop2.ID || row.StopStatus.String != "done" || row.StopRule.String != "tag" || row.LastEventID.Int64 != stop2.ID || row.PendingQuestionID.Valid || row.AnswerSourceID.Int64 != stop2.ID {
		t.Fatalf("older stop edit changed current stop: %+v", row)
	}
	checkRepair("stop edit")

	absentSessionPrompt := prompt
	absentSessionPrompt.HarnessSession = nil
	nullPrompt, err := InsertWorkflowEvent(testCtx(), h.Writer(), absentSessionPrompt, true, true, at(3))
	if err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, paneKey)
	if row.NewestSession.Valid || row.NewestSessionEventID.Int64 != nullPrompt.ID {
		t.Fatalf("null newest session = %+v", row)
	}
	if row.LastSession.String != "sess-a" || row.LastSessionEventID.Int64 != firstPrompt.ID {
		t.Fatalf("previous nonempty session lost = %+v", row)
	}
	if row.LastTurnStartID.Int64 != nullPrompt.ID || row.AnswerSourceID.Int64 != stop2.ID {
		t.Fatalf("prompt state = %+v", row)
	}
	checkRepair("null session prompt")

	q1, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-1", "%1"), true, true, at(4))
	if err != nil {
		t.Fatal(err)
	}
	q2, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-2", "%1"), true, true, at(5))
	if err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, paneKey)
	if row.PendingQuestionID.Int64 != q2.ID || row.AnswerSourceID.Int64 != q2.ID {
		t.Fatalf("two pending questions = %+v", row)
	}
	// An interleaved project on the same pane keeps separate facts.
	interleaved := prompt
	interleaved.Project = "proj-b"
	interleaved.HarnessSession = strPtr("sess-b")
	interleavedEvent, err := InsertWorkflowEvent(testCtx(), h.Writer(), interleaved, true, true, at(6))
	if err != nil {
		t.Fatal(err)
	}
	if got := sessionState(t, h.Writer(), "pane", "proj-b", paneKey); got.LastEventID.Int64 != interleavedEvent.ID || got.NewestSession.String != "sess-b" {
		t.Fatalf("interleaved project event row = %+v", got)
	}
	projBResolution := insertResolved(t, h, "proj-b", "%1", testIncarnation, "tu-2", 7*time.Second)
	if got := sessionState(t, h.Writer(), "pane", "proj-b", paneKey); got.LastEventID.Int64 != projBResolution || got.PendingQuestionID.Valid {
		t.Fatalf("interleaved project row = %+v", got)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, paneKey)
	if row.PendingQuestionID.Int64 != q2.ID {
		t.Fatalf("other-project resolution affected pending = %+v", row)
	}
	// A later claim on the older question leaves the newer pending display and source intact.
	olderClaim, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q1.ID, Reply: "1: 1"}, at(8))
	if err != nil || !olderClaim.OK {
		t.Fatalf("older claim = %+v err=%v", olderClaim, err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, paneKey)
	if row.PendingQuestionID.Int64 != q2.ID || row.AnswerSourceID.Int64 != q2.ID || row.ClaimStatus.Valid || row.SuccessfulAnswerEventID.Valid {
		t.Fatalf("later claim on older question = %+v", row)
	}
	// Resolving the newer question falls back to the prior eligible question; the older claim becomes the source.
	insertResolved(t, h, testProject, "%1", testIncarnation, "tu-2", 9*time.Second)
	row = sessionState(t, h.Writer(), "pane", testProject, paneKey)
	if row.PendingQuestionID.Valid || row.AnswerSourceID.Int64 != q1.ID || row.ClaimStatus.String != "injecting" || row.SuccessfulAnswerEventID.Valid {
		t.Fatalf("fallback after newer resolved = %+v", row)
	}
	if err := FinishAnswer(testCtx(), h.Writer(), olderClaim.Claim, true, nil, at(10)); err != nil {
		t.Fatal(err)
	}
	answeredQ1 := scanReaderOne[int64](t, h.Reader(), "SELECT MAX(id) FROM workflow_events WHERE type = 'question-answered'")
	row = sessionState(t, h.Writer(), "pane", testProject, paneKey)
	if row.PendingQuestionID.Valid || row.AnswerSourceID.Int64 != q1.ID || row.ClaimStatus.String != "done" || row.SuccessfulAnswerEventID.Int64 != answeredQ1 {
		t.Fatalf("successful older answer = %+v", row)
	}
	checkRepair("older claim and answer")

	// A later question answered with failure keeps claim evidence without fabricating success.
	q3, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-3", "%1"), true, true, at(11))
	if err != nil {
		t.Fatal(err)
	}
	failedClaim, err := ClaimStructuredAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: q3.ID, Reply: "1: 1"}, at(12))
	if err != nil || !failedClaim.OK {
		t.Fatalf("failed claim = %+v err=%v", failedClaim, err)
	}
	reason := "boom"
	if err := FinishAnswer(testCtx(), h.Writer(), failedClaim.Claim, false, &reason, at(13)); err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, paneKey)
	if row.PendingQuestionID.Valid || row.AnswerSourceID.Int64 != q3.ID || row.ClaimStatus.String != "failed" || row.SuccessfulAnswerEventID.Valid {
		t.Fatalf("failed answer = %+v", row)
	}
	// Takeover and reused panes update their own keys only.
	takeover := prompt
	takeover.HarnessSession = strPtr("sess-b")
	takeoverEvent, err := InsertWorkflowEvent(testCtx(), h.Writer(), takeover, true, true, at(14))
	if err != nil {
		t.Fatal(err)
	}
	row = sessionState(t, h.Writer(), "pane", testProject, paneKey)
	if row.NewestSession.String != "sess-b" || row.LastSession.String != "sess-b" || row.LastSessionEventID.Int64 != takeoverEvent.ID || row.LastEventID.Int64 != takeoverEvent.ID {
		t.Fatalf("takeover = %+v", row)
	}
	newIncarnation := "200:300"
	reused := prompt
	reused.HarnessSession = strPtr("sess-c")
	reused.TmuxIncarnation = strPtr(newIncarnation)
	reusedEvent, err := InsertWorkflowEvent(testCtx(), h.Writer(), reused, true, true, at(15))
	if err != nil {
		t.Fatal(err)
	}
	reusedKey := core.PaneKey("%1", newIncarnation)
	row = sessionState(t, h.Writer(), "pane", testProject, reusedKey)
	if row.LastEventID.Int64 != reusedEvent.ID || row.NewestSession.String != "sess-c" || row.Pane.String != "%1" {
		t.Fatalf("reused pane = %+v", row)
	}
	if oldRow := sessionState(t, h.Writer(), "pane", testProject, paneKey); oldRow.LastEventID.Int64 != takeoverEvent.ID {
		t.Fatalf("old incarnation changed = %+v", oldRow)
	}
	checkRepair("takeover and reused pane")

	// One Codex thread with freeform claim, successful answer and stop evidence.
	thread := "44444444-4444-4444-8444-444444444444"
	codexPrompt := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "codex-userprompt",
		HarnessSession: strPtr(thread), Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation), Payload: map[string]any{},
	}
	codexStarted, err := InsertWorkflowEvent(testCtx(), h.Writer(), codexPrompt, true, true, at(16))
	if err != nil {
		t.Fatal(err)
	}
	codexStop := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "turn-stopped", Source: "deterministic", Emitter: "codex-stop",
		HarnessSession: strPtr(thread), Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation),
		Payload: map[string]any{"capsule_rule": "tag", "capsule_status": "needs_input"},
	}
	codexStopped, err := InsertWorkflowEvent(testCtx(), h.Writer(), codexStop, true, true, at(17))
	if err != nil {
		t.Fatal(err)
	}
	codexAttention := core.IngressEvent{
		Project: testProject, Role: "lead", Type: "attention-needed", Source: "deterministic", Emitter: "codex-permission",
		HarnessSession: strPtr(thread), Pane: strPtr("%1"), TmuxIncarnation: strPtr(testIncarnation),
		Payload: map[string]any{"reason": "permission"},
	}
	codexAttended, err := InsertWorkflowEvent(testCtx(), h.Writer(), codexAttention, true, true, at(18))
	if err != nil {
		t.Fatal(err)
	}
	codexRow := sessionState(t, h.Writer(), "codex", testProject, thread)
	if codexRow.LastEventID.Int64 != codexAttended.ID || codexRow.LastTurnStartID.Int64 != codexStarted.ID ||
		codexRow.LastTurnStopID.Int64 != codexStopped.ID || codexRow.LastAttentionID.Int64 != codexAttended.ID ||
		codexRow.StopStatus.String != "needs_input" || codexRow.StopRule.String != "tag" ||
		codexRow.AnswerSourceID.Int64 != codexStopped.ID {
		t.Fatalf("codex evidence = %+v", codexRow)
	}
	codexClaim, err := ClaimFreeformAnswer(testCtx(), h.Writer(), core.AnswerRequest{QuestionEventID: codexStopped.ID, Reply: "yes"}, at(19))
	if err != nil || !codexClaim.OK {
		t.Fatalf("codex claim = %+v err=%v", codexClaim, err)
	}
	if err := FinishAnswer(testCtx(), h.Writer(), codexClaim.Claim, true, nil, at(20)); err != nil {
		t.Fatal(err)
	}
	codexAnswered := scanReaderOne[int64](t, h.Reader(), "SELECT MAX(id) FROM workflow_events WHERE type = 'question-answered'")
	codexRow = sessionState(t, h.Writer(), "codex", testProject, thread)
	if codexRow.AnswerSourceID.Int64 != codexStopped.ID || codexRow.ClaimStatus.String != "done" || codexRow.SuccessfulAnswerEventID.Int64 != codexAnswered {
		t.Fatalf("codex answer state = %+v", codexRow)
	}
	checkRepair("codex thread")

	// Unchanged and replaced registrations preserve historical event facts.
	regPane := "%4"
	regKey := core.PaneKey(regPane, testIncarnation)
	registration := core.WorkflowSessionInput{
		Project: "proj-reg", Session: "sess-reg", Pane: regPane, TmuxIncarnation: testIncarnation, Role: "lead",
	}
	if err := UpsertWorkflowSession(testCtx(), h.Writer(), registration, at(21)); err != nil {
		t.Fatal(err)
	}
	regEvent, err := InsertWorkflowEvent(testCtx(), h.Writer(), core.IngressEvent{
		Project: "proj-reg", Role: "lead", Type: "turn-started", Source: "deterministic", Emitter: "claude-userprompt",
		Pane: strPtr(regPane), TmuxIncarnation: strPtr(testIncarnation), HarnessSession: strPtr("sess-reg"), Payload: map[string]any{},
	}, true, true, at(22))
	if err != nil {
		t.Fatal(err)
	}
	beforeUnchanged := sessionStateDump(t, h.Writer())
	if err := UpsertWorkflowSession(testCtx(), h.Writer(), registration, at(21)); err != nil {
		t.Fatal(err)
	}
	if afterUnchanged := sessionStateDump(t, h.Writer()); fmt.Sprintf("%+v", beforeUnchanged) != fmt.Sprintf("%+v", afterUnchanged) {
		t.Fatalf("unchanged registration altered facts:\n before %+v\n after  %+v", beforeUnchanged, afterUnchanged)
	}
	if err := UpsertWorkflowSession(testCtx(), h.Writer(), core.WorkflowSessionInput{
		Project: "proj-other", Session: "sess-other", Pane: regPane, TmuxIncarnation: testIncarnation, Role: "lead",
	}, at(23)); err != nil {
		t.Fatal(err)
	}
	oldRegRow := sessionState(t, h.Writer(), "pane", "proj-reg", regKey)
	if oldRegRow.RegistrationSession.Valid || oldRegRow.RegisteredAt.Valid || oldRegRow.LastEventID.Int64 != regEvent.ID {
		t.Fatalf("old registration project row = %+v", oldRegRow)
	}
	newRegRow := sessionState(t, h.Writer(), "pane", "proj-other", regKey)
	if newRegRow.RegistrationSession.String != "sess-other" || newRegRow.RegisteredAt.String != FormatTS(at(23)) || newRegRow.LastEventID.Valid {
		t.Fatalf("new registration project row = %+v", newRegRow)
	}
	checkRepair("registration replacement")
}
