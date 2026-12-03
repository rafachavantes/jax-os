package db

import (
	"errors"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func TestWorkflowPrefsDefaults(t *testing.T) {
	h := openMemory(t)
	if enabled, err := GetAfkEnabled(testCtx(), h.Reader()); err != nil || enabled {
		t.Fatalf("afk = %v,%v", enabled, err)
	}
	types, err := GetForwardTypes(testCtx(), h.Reader())
	if err != nil || !reflect.DeepEqual(types, core.DefaultForwardTypes) {
		t.Fatalf("types = %v,%v", types, err)
	}
	if days, err := GetArchiveAfterDays(testCtx(), h.Reader()); err != nil || days != ArchiveAfterDaysDefault {
		t.Fatalf("days = %d,%v", days, err)
	}
	prefs, err := GetProjectPrefs(testCtx(), h.Reader())
	if err != nil || len(prefs) != 0 {
		t.Fatalf("prefs = %v,%v", prefs, err)
	}
}

func TestWorkflowPrefsWritesPreserveSiblings(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	if err := SetAfk(testCtx(), h.Writer(), true, now); err != nil {
		t.Fatal(err)
	}
	if err := SetForwardTypes(testCtx(), h.Writer(), []string{"question"}, now.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if err := SetArchiveAfterDays(testCtx(), h.Writer(), 20, now.Add(2*time.Second)); err != nil {
		t.Fatal(err)
	}
	if enabled, _ := GetAfkEnabled(testCtx(), h.Reader()); !enabled {
		t.Fatal("afk must stay enabled")
	}
	if types, _ := GetForwardTypes(testCtx(), h.Reader()); !reflect.DeepEqual(types, []string{"question"}) {
		t.Fatalf("types = %v", types)
	}
	if days, _ := GetArchiveAfterDays(testCtx(), h.Reader()); days != 20 {
		t.Fatalf("days = %d", days)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-afk-toggle'"); got != 1 {
		t.Fatalf("afk mutations = %d", got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-forward-types'"); got != 1 {
		t.Fatalf("forward mutations = %d", got)
	}
	payload := scanReaderOne[string](t, h.Reader(),
		"SELECT payload FROM mutations WHERE kind = 'mission-archive-after-days'")
	if !strings.Contains(payload, `"previous":14`) || !strings.Contains(payload, `"days":20`) {
		t.Fatalf("archive payload = %s", payload)
	}
	if err := SetArchiveAfterDays(testCtx(), h.Writer(), 0, now); err == nil || err.Error() != "archive_after_days must be an integer 1-30" {
		t.Fatalf("0 err = %v", err)
	}
	if err := SetArchiveAfterDays(testCtx(), h.Writer(), 31, now); err == nil || err.Error() != "archive_after_days must be an integer 1-30" {
		t.Fatalf("31 err = %v", err)
	}
}

func TestProjectPrefs(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	hidden := true
	prefs, err := SetProjectPrefs(testCtx(), h.Writer(), "jax-os", ProjectPrefsPatch{Hidden: &hidden}, now)
	if err != nil {
		t.Fatal(err)
	}
	if prefs.Pinned || prefs.HiddenAt == nil || *prefs.HiddenAt != FormatTS(now) {
		t.Fatalf("hide prefs = %+v", prefs)
	}
	pinned := true
	prefs, err = SetProjectPrefs(testCtx(), h.Writer(), "jax-os", ProjectPrefsPatch{Pinned: &pinned}, now.Add(time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !prefs.Pinned || prefs.HiddenAt == nil || *prefs.HiddenAt != FormatTS(now) {
		t.Fatalf("pin must not disturb hiddenAt: %+v", prefs)
	}
	unhidden := false
	prefs, err = SetProjectPrefs(testCtx(), h.Writer(), "jax-os", ProjectPrefsPatch{Hidden: &unhidden}, now.Add(2*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !prefs.Pinned || prefs.HiddenAt != nil {
		t.Fatalf("unhide prefs = %+v", prefs)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'mission-prefs'"); got != 3 {
		t.Fatalf("mission-prefs mutations = %d", got)
	}
}

func insertMissionEvent(t *testing.T, h *DbHandle, eventType string, webhook bool, now time.Time, lastPrune *atomic.Int64) {
	t.Helper()
	err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		return insertMissionEventTx(testCtx(), tx, eventType, map[string]any{"missionId": 1}, webhook, now, lastPrune)
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestInsertMissionEventDeliveryLadder(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	lastPrune := atomic.Int64{}
	lastPrune.Store(now.UnixMilli())

	insertMissionEvent(t, h, "question", true, now, &lastPrune)
	if got := scanReaderOne[string](t, h.Reader(), "SELECT delivery FROM workflow_events ORDER BY id DESC LIMIT 1"); got != "local" {
		t.Fatalf("afk off delivery = %q", got)
	}

	if err := SetAfk(testCtx(), h.Writer(), true, now); err != nil {
		t.Fatal(err)
	}
	insertMissionEvent(t, h, "question", true, now.Add(time.Second), &lastPrune)
	if got := scanReaderOne[string](t, h.Reader(), "SELECT delivery FROM workflow_events ORDER BY id DESC LIMIT 1"); got != "pending" {
		t.Fatalf("forwarded delivery = %q", got)
	}
	insertMissionEvent(t, h, "run-finished", true, now.Add(2*time.Second), &lastPrune)
	if got := scanReaderOne[string](t, h.Reader(), "SELECT delivery FROM workflow_events ORDER BY id DESC LIMIT 1"); got != "local" {
		t.Fatalf("non-opted type delivery = %q", got)
	}
	insertMissionEvent(t, h, "question", false, now.Add(3*time.Second), &lastPrune)
	if got := scanReaderOne[string](t, h.Reader(), "SELECT delivery FROM workflow_events ORDER BY id DESC LIMIT 1"); got != "local" {
		t.Fatalf("webhook-off delivery = %q", got)
	}
}

func TestInsertMissionEventPrune(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	old := FormatTS(now.Add(-31 * 24 * time.Hour))
	execWrite(t, h.Writer(),
		"INSERT INTO workflow_events (ts, project, type, source, emitter, delivery) VALUES ('"+old+"','p','tool-used','deterministic','wrapper','local')",
		"INSERT INTO workflow_events (ts, project, type, source, emitter, delivery) VALUES ('"+old+"','p','question','deterministic','wrapper','local')")

	lastPrune := atomic.Int64{}
	insertMissionEvent(t, h, "question", true, now, &lastPrune)
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE type = 'tool-used'"); got != 0 {
		t.Fatalf("old telemetry = %d", got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE type = 'question' AND ts = ?", old); got != 1 {
		t.Fatalf("old non-telemetry = %d", got)
	}

	execWrite(t, h.Writer(),
		"INSERT INTO workflow_events (ts, project, type, source, emitter, delivery) VALUES ('"+old+"','p','subagent-started','deterministic','wrapper','local')")
	throttled := atomic.Int64{}
	throttled.Store(now.Add(-30 * time.Second).UnixMilli())
	insertMissionEvent(t, h, "question", true, now.Add(time.Second), &throttled)
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE type = 'subagent-started'"); got != 1 {
		t.Fatalf("throttled prune deleted rows: %d", got)
	}
}

func TestMissions(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	mission, err := StartMission(testCtx(), h.Writer(), StartMissionInput{
		Name: "Mission", Goal: "Goal", Milestones: []string{"Build", "Ship"}, Autonomous: true,
	}, now)
	if err != nil {
		t.Fatal(err)
	}
	if mission.StatusLine != "" || mission.State != core.MissionActive || !mission.Autonomous || len(mission.Milestones) != 2 {
		t.Fatalf("mission = %+v", mission)
	}
	for _, milestone := range mission.Milestones {
		if milestone.State != core.MilestonePending {
			t.Fatalf("milestone = %+v", milestone)
		}
	}
	active, err := GetActiveMission(testCtx(), h.Reader())
	if err != nil || active == nil || active.ID != mission.ID {
		t.Fatalf("active = %+v,%v", active, err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'mission-start'"); got != 1 {
		t.Fatalf("mission-start mutations = %d", got)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events"); got != 0 {
		t.Fatalf("start must not insert events: %d", got)
	}
	if _, err := StartMission(testCtx(), h.Writer(), StartMissionInput{Name: "Again", Goal: "g", Milestones: []string{"a"}}, now); !errors.Is(err, ErrMissionActive) {
		t.Fatalf("second start err = %v", err)
	}

	updated, err := UpdateMissionStatus(testCtx(), h.Writer(), "on track", false, now.Add(time.Second))
	if err != nil || updated.StatusLine != "on track" {
		t.Fatalf("status = %+v,%v", updated, err)
	}
	if got := scanReaderOne[string](t, h.Reader(), "SELECT delivery FROM workflow_events WHERE type = 'mission-status-updated' ORDER BY id DESC LIMIT 1"); got != "local" {
		t.Fatalf("status event delivery = %q", got)
	}

	updated, err = UpdateMissionMilestone(testCtx(), h.Writer(), "1", core.MilestoneInProgress, false, now.Add(2*time.Second))
	if err != nil || updated.Milestones[0].State != core.MilestoneInProgress {
		t.Fatalf("milestone 1 = %+v,%v", updated, err)
	}
	updated, err = UpdateMissionMilestone(testCtx(), h.Writer(), "Ship", core.MilestoneDone, false, now.Add(3*time.Second))
	if err != nil || updated.Milestones[1].State != core.MilestoneDone {
		t.Fatalf("milestone ship = %+v,%v", updated, err)
	}
	if _, err := UpdateMissionMilestone(testCtx(), h.Writer(), "nope", core.MilestoneDone, false, now); !errors.Is(err, ErrUnknownMilestone) {
		t.Fatalf("unknown err = %v", err)
	}
	if _, err := UpdateMissionMilestone(testCtx(), h.Writer(), "3", core.MilestoneDone, false, now); !errors.Is(err, ErrUnknownMilestone) {
		t.Fatalf("oob err = %v", err)
	}

	finished, err := FinishMission(testCtx(), h.Writer(), "done", false, now.Add(4*time.Second))
	if err != nil || finished.State != core.MissionDone || finished.EndedAt == nil {
		t.Fatalf("finish = %+v,%v", finished, err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events WHERE type = 'mission-finished'"); got != 1 {
		t.Fatalf("finish events = %d", got)
	}
	if _, err := FinishMission(testCtx(), h.Writer(), "done", false, now); !errors.Is(err, ErrNoActiveMission) {
		t.Fatalf("repeat finish err = %v", err)
	}
	if _, err := UpdateMissionStatus(testCtx(), h.Writer(), "late", false, now); !errors.Is(err, ErrNoActiveMission) {
		t.Fatalf("status after finish err = %v", err)
	}
}

func startMissionForRollback(t *testing.T, h *DbHandle) {
	t.Helper()
	if _, err := StartMission(testCtx(), h.Writer(), StartMissionInput{
		Name: "Mission", Goal: "Goal", Milestones: []string{"Build", "Ship"},
	}, time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)); err != nil {
		t.Fatal(err)
	}
}

func TestMissionRollbackAtomicity(t *testing.T) {
	const eventsTrigger = "CREATE TRIGGER abort_events BEFORE INSERT ON workflow_events BEGIN SELECT RAISE(ABORT, 'boom'); END"
	const mutationsTrigger = "CREATE TRIGGER abort_mutations BEFORE INSERT ON mutations BEGIN SELECT RAISE(ABORT, 'boom'); END"

	t.Run("status rolls back on event failure", func(t *testing.T) {
		h := openMemory(t)
		startMissionForRollback(t, h)
		execWrite(t, h.Writer(), eventsTrigger)
		mutationsBefore := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations")
		if _, err := UpdateMissionStatus(testCtx(), h.Writer(), "should not persist", false, time.Now()); err == nil {
			t.Fatal("expected error")
		}
		if got := scanReaderOne[string](t, h.Reader(), "SELECT status_line FROM missions"); got != "" {
			t.Fatalf("status_line = %q", got)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != mutationsBefore {
			t.Fatalf("mutations = %d want %d", got, mutationsBefore)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events"); got != 0 {
			t.Fatalf("events = %d", got)
		}
	})

	t.Run("milestone rolls back on event failure", func(t *testing.T) {
		h := openMemory(t)
		startMissionForRollback(t, h)
		execWrite(t, h.Writer(), eventsTrigger)
		if _, err := UpdateMissionMilestone(testCtx(), h.Writer(), "1", core.MilestoneDone, false, time.Now()); err == nil {
			t.Fatal("expected error")
		}
		if got := scanReaderOne[string](t, h.Reader(), "SELECT milestones FROM missions"); strings.Contains(got, "done") {
			t.Fatalf("milestones = %s", got)
		}
	})

	t.Run("finish rolls back on event failure", func(t *testing.T) {
		h := openMemory(t)
		startMissionForRollback(t, h)
		execWrite(t, h.Writer(), eventsTrigger)
		if _, err := FinishMission(testCtx(), h.Writer(), "done", false, time.Now()); err == nil {
			t.Fatal("expected error")
		}
		if got := scanReaderOne[string](t, h.Reader(), "SELECT state FROM missions"); got != "active" {
			t.Fatalf("state = %q", got)
		}
	})

	t.Run("status rolls back on mutation failure", func(t *testing.T) {
		h := openMemory(t)
		startMissionForRollback(t, h)
		execWrite(t, h.Writer(), mutationsTrigger)
		if _, err := UpdateMissionStatus(testCtx(), h.Writer(), "nope", false, time.Now()); err == nil {
			t.Fatal("expected error")
		}
		if got := scanReaderOne[string](t, h.Reader(), "SELECT status_line FROM missions"); got != "" {
			t.Fatalf("status_line = %q", got)
		}
		if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM workflow_events"); got != 0 {
			t.Fatalf("events = %d", got)
		}
	})
}

func layoutEntries(projects ...string) []core.LayoutEntry {
	out := make([]core.LayoutEntry, len(projects))
	for i, project := range projects {
		out[i] = core.LayoutEntry{Project: project, Width: core.WidthThird}
	}
	return out
}

func TestCockpitPrefs(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	snapshot, err := GetCockpitPrefs(testCtx(), h.Reader())
	if err != nil || snapshot.Revision != 1 || snapshot.Layout != nil || snapshot.PrScope != core.PrScopeMine {
		t.Fatalf("defaults = %+v,%v", snapshot, err)
	}

	saved, err := SaveCockpitLayout(testCtx(), h.Writer(), 1, layoutEntries("a", "b"), now)
	if err != nil || saved.Conflict || saved.Snapshot.Revision != 2 || len(saved.Snapshot.Layout) != 2 {
		t.Fatalf("save = %+v,%v", saved, err)
	}
	saved, err = SaveCockpitLayout(testCtx(), h.Writer(), 2, layoutEntries("b"), now.Add(time.Second))
	if err != nil || len(saved.Snapshot.Layout) != 2 || saved.Snapshot.Layout[0].Project != "b" || saved.Snapshot.Layout[1].Project != "a" {
		t.Fatalf("merge = %+v,%v", saved, err)
	}

	mutationsBefore := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations")
	stale, err := SaveCockpitLayout(testCtx(), h.Writer(), 1, layoutEntries("z"), now)
	if err != nil || !stale.Conflict || stale.Snapshot.Revision != 3 {
		t.Fatalf("stale = %+v,%v", stale, err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != mutationsBefore {
		t.Fatalf("stale save wrote mutations")
	}

	snapshot, err = SetPrScope(testCtx(), h.Writer(), core.PrScopeAll, now.Add(2*time.Second))
	if err != nil || snapshot.PrScope != core.PrScopeAll || snapshot.Revision != 3 || len(snapshot.Layout) != 2 {
		t.Fatalf("pr scope = %+v,%v", snapshot, err)
	}

	reset, err := ResetCockpitLayout(testCtx(), h.Writer(), 3, now.Add(3*time.Second))
	if err != nil || reset.Conflict || reset.Snapshot.Layout != nil || reset.Snapshot.Revision != 4 || reset.Snapshot.PrScope != core.PrScopeAll {
		t.Fatalf("reset = %+v,%v", reset, err)
	}
	resetMutation := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'cockpit-layout-reset'")
	if resetMutation != 1 {
		t.Fatalf("reset mutations = %d", resetMutation)
	}

	mutationsBefore = scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations")
	staleReset, err := ResetCockpitLayout(testCtx(), h.Writer(), 2, now)
	if err != nil || !staleReset.Conflict || staleReset.Snapshot.Revision != 4 {
		t.Fatalf("stale reset = %+v,%v", staleReset, err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != mutationsBefore {
		t.Fatalf("stale reset wrote mutations")
	}

	tooMany := make([]core.LayoutEntry, core.MaxLayoutProjects+1)
	for i := range tooMany {
		tooMany[i] = core.LayoutEntry{Project: "p" + strings.Repeat("x", i), Width: core.WidthHalf}
	}
	if _, err := SaveCockpitLayout(testCtx(), h.Writer(), 4, tooMany, now); !errors.Is(err, ErrValidation) {
		t.Fatalf("too many err = %v", err)
	}
}

func seedAllRuleDocs(t *testing.T, h *DbHandle) core.RuleDocs {
	t.Helper()
	docs := core.RuleDocs{Global: "global\n", Claude: "claude\n", Codex: "codex\n", Opencode: "opencode\n", Agy: "agy\n"}
	err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		for _, slot := range core.RuleSlots {
			if _, err := tx.ExecContext(testCtx(),
				"INSERT INTO rule_docs (slot, content, updated_at) VALUES (?, ?, 't')", slot, ruleContent(docs, slot)); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return docs
}

func ruleContent(docs core.RuleDocs, slot string) string {
	switch slot {
	case "global":
		return docs.Global
	case "claude":
		return docs.Claude
	case "codex":
		return docs.Codex
	case "opencode":
		return docs.Opencode
	default:
		return docs.Agy
	}
}

func TestRules(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	if _, err := GetRuleDocs(testCtx(), h.Reader()); !errors.Is(err, ErrRuleDocsUninitialized) {
		t.Fatalf("empty err = %v", err)
	}
	docs := seedAllRuleDocs(t, h)
	loaded, err := GetRuleDocs(testCtx(), h.Reader())
	if err != nil || loaded != docs {
		t.Fatalf("docs = %+v,%v", loaded, err)
	}

	globalRev := core.SHA256Hex([]byte(docs.Global))
	mutationsBefore := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations")
	stale, err := SetRuleDoc(testCtx(), h.Writer(), "global", "new global\n", strings.Repeat("0", 64), now)
	if err != nil || !stale.Stale {
		t.Fatalf("stale = %+v,%v", stale, err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations"); got != mutationsBefore {
		t.Fatalf("stale edit wrote mutations")
	}

	result, err := SetRuleDoc(testCtx(), h.Writer(), "global", "new global\n", globalRev, now)
	if err != nil || result.Stale || result.Revision != core.SHA256Hex([]byte("new global\n")) {
		t.Fatalf("edit = %+v,%v", result, err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'rules-edit'"); got != 1 {
		t.Fatalf("rules-edit = %d", got)
	}
	claudeRev := core.SHA256Hex([]byte(docs.Claude))
	if _, err := SetRuleDoc(testCtx(), h.Writer(), "claude", "new claude\n", claudeRev, now); err != nil {
		t.Fatal(err)
	}
	if got := scanReaderOne[int](t, h.Reader(), "SELECT COUNT(*) FROM mutations WHERE kind = 'rules-exception-edit'"); got != 1 {
		t.Fatalf("rules-exception-edit = %d", got)
	}

	docs, err = GetRuleDocs(testCtx(), h.Reader())
	if err != nil {
		t.Fatal(err)
	}
	globalRev = core.SHA256Hex([]byte(docs.Global))
	claudeRev = core.SHA256Hex([]byte(docs.Claude))
	var composed string
	value, err := WithVerifiedRuleApplyTx(testCtx(), h.Writer(), "claude", globalRev, claudeRev, func(c string) (int, error) {
		composed = c
		return 7, nil
	})
	if err != nil || value != 7 || composed != core.Compose(docs.Claude, docs.Global) {
		t.Fatalf("apply = %d,%v composed=%q", value, err, composed)
	}
	called := false
	if _, err := WithVerifiedRuleApplyTx(testCtx(), h.Writer(), "claude", strings.Repeat("0", 64), claudeRev, func(string) (int, error) {
		called = true
		return 0, nil
	}); !errors.Is(err, ErrStaleRevision) || !errors.Is(err, ErrStaleCanonicalRevision) ||
		errors.Is(err, ErrStaleExceptionRevision) || called {
		t.Fatalf("stale apply err = %v called = %v", err, called)
	}
	called = false
	if _, err := WithVerifiedRuleApplyTx(testCtx(), h.Writer(), "claude", globalRev, strings.Repeat("0", 64), func(string) (int, error) {
		called = true
		return 0, nil
	}); !errors.Is(err, ErrStaleRevision) || !errors.Is(err, ErrStaleExceptionRevision) ||
		errors.Is(err, ErrStaleCanonicalRevision) || called {
		t.Fatalf("stale exception err = %v called = %v", err, called)
	}
}

func TestGetRuleDocsFailsWithMissingSlot(t *testing.T) {
	h := openMemory(t)
	execWrite(t, h.Writer(),
		"INSERT INTO rule_docs (slot, content, updated_at) VALUES ('global','g','t')")
	if _, err := GetRuleDocs(testCtx(), h.Reader()); !errors.Is(err, ErrRuleDocsUninitialized) {
		t.Fatalf("missing slot err = %v", err)
	}
}
