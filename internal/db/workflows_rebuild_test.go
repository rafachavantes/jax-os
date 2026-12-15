package db

import (
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func withRawWriter(t *testing.T, path string, fn func(*DbWriter)) {
	t.Helper()
	w := rawWriter(t, path)
	defer func() { _ = w.db.Close() }()
	fn(w)
}

func rawExecStmts(t *testing.T, path string, stmts ...string) {
	t.Helper()
	withRawWriter(t, path, func(w *DbWriter) {
		execWrite(t, w, stmts...)
	})
}

func rawScalar[T any](t *testing.T, path, query string, args ...any) T {
	t.Helper()
	var value T
	withRawWriter(t, path, func(w *DbWriter) {
		value = scanWriterOne[T](t, w, query, args...)
	})
	return value
}

func seededRebuildDB(t *testing.T, path string) {
	t.Helper()
	h, err := OpenFile(testCtx(), path)
	if err != nil {
		t.Fatal(err)
	}
	setAfkAllForward(t, h)
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), questionEvent("tu-1", "%1"), true, true, baseNow); err != nil {
		t.Fatal(err)
	}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), stopEvent("%1", map[string]any{
		"capsule_rule": "tag", "capsule_status": "blocked",
	}), true, true, baseNow.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if _, err := InsertWorkflowEvent(testCtx(), h.Writer(), core.IngressEvent{
		RunID: strPtr("aaaaaaaaaaaa"), Project: testProject, Role: "builder", Type: "run-started",
		Source: "deterministic", Emitter: "wrapper", Payload: map[string]any{"kind": "build", "branch": "feat/x", "caller": "claude"},
	}, true, true, baseNow.Add(2*time.Second)); err != nil {
		t.Fatal(err)
	}
	if err := UpsertWorkflowSession(testCtx(), h.Writer(), core.WorkflowSessionInput{
		Project: testProject, Session: "sess-reg", Pane: "%2", TmuxIncarnation: testIncarnation, Role: "lead",
	}, baseNow.Add(3*time.Second)); err != nil {
		t.Fatal(err)
	}
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
}

func rebuildDBCounts(t *testing.T, path string) (events, claims, mutations, runs, sessions int) {
	t.Helper()
	withRawWriter(t, path, func(w *DbWriter) {
		if err := w.probeRead(testCtx(), func(conn *sql.Conn) error {
			if err := conn.QueryRowContext(testCtx(), "SELECT COUNT(*) FROM workflow_events").Scan(&events); err != nil {
				return err
			}
			if err := conn.QueryRowContext(testCtx(), "SELECT COUNT(*) FROM workflow_answer_claims").Scan(&claims); err != nil {
				return err
			}
			if err := conn.QueryRowContext(testCtx(), "SELECT COUNT(*) FROM mutations").Scan(&mutations); err != nil {
				return err
			}
			if err := conn.QueryRowContext(testCtx(), "SELECT COUNT(*) FROM workflow_run_state").Scan(&runs); err != nil {
				return err
			}
			return conn.QueryRowContext(testCtx(), "SELECT COUNT(*) FROM workflow_session_state").Scan(&sessions)
		}); err != nil {
			t.Fatal(err)
		}
	})
	return
}

func TestRebuildWorkflowStateMissing(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "jaxos.db")
	if _, err := RebuildWorkflowState(testCtx(), missing, baseNow); !errors.Is(err, ErrRebuildDatabaseMissing) {
		t.Fatalf("missing err = %v", err)
	}
	if _, err := os.Stat(missing); !os.IsNotExist(err) {
		t.Fatalf("missing db was created: %v", err)
	}
}

func TestRebuildWorkflowStateUnsupported(t *testing.T) {
	cases := []struct {
		name    string
		version int
	}{{name: "v20 untouched", version: 20}, {name: "future schema untouched", version: 22}}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "jaxos.db")
			var before string
			withRawWriter(t, path, func(w *DbWriter) {
				if err := migrateUpTo(testCtx(), w, 21); err != nil {
					t.Fatal(err)
				}
				execWrite(t, w,
					fmt.Sprintf("PRAGMA user_version = %d", tc.version),
					"CREATE TABLE marker (value TEXT)",
					"INSERT INTO marker (value) VALUES ('keep')")
				before = snapshotWorkflowEvents(t, w)
			})
			if _, err := RebuildWorkflowState(testCtx(), path, baseNow); !errors.Is(err, ErrRebuildSchema) {
				t.Fatalf("err = %v", err)
			}
			if got := rawScalar[int](t, path, "PRAGMA user_version"); got != tc.version {
				t.Fatalf("user_version = %d", got)
			}
			if got := rawScalar[string](t, path, "SELECT value FROM marker"); got != "keep" {
				t.Fatalf("marker = %q", got)
			}
			var after string
			withRawWriter(t, path, func(w *DbWriter) { after = snapshotWorkflowEvents(t, w) })
			if after != before {
				t.Fatal("events changed on refusal")
			}
		})
	}
}

func TestRebuildWorkflowStateIdleServiceAndCompetingWriter(t *testing.T) {
	path := filepath.Join(t.TempDir(), "jaxos.db")
	seededRebuildDB(t, path)

	t.Run("idle WAL handle refused", func(t *testing.T) {
		h, err := OpenFile(testCtx(), path)
		if err != nil {
			t.Fatal(err)
		}
		_, rebuildErr := RebuildWorkflowState(testCtx(), path, baseNow.Add(time.Minute))
		if rebuildErr == nil {
			_ = h.Close()
			t.Fatal("rebuild succeeded with idle WAL handle open")
		}
		if !errors.Is(rebuildErr, ErrRebuildBusy) && !errors.Is(rebuildErr, ErrRebuildExclusive) {
			_ = h.Close()
			t.Fatalf("idle handle err = %v", rebuildErr)
		}
		if err := h.Close(); err != nil {
			t.Fatal(err)
		}
		if _, err := RebuildWorkflowState(testCtx(), path, baseNow.Add(time.Minute)); err != nil {
			t.Fatalf("rebuild after close: %v", err)
		}
	})

	t.Run("competing writer refused then commits before replay", func(t *testing.T) {
		w := rawWriter(t, path)
		defer func() { _ = w.db.Close() }()
		started := make(chan struct{})
		release := make(chan struct{})
		done := make(chan error, 1)
		go func() {
			done <- w.WriteTx(testCtx(), func(tx *Tx) error {
				if _, err := tx.ExecContext(testCtx(),
					`INSERT INTO workflow_events (ts, project, role, type, source, emitter, payload, delivery)
					 VALUES (?, 'p1', 'lead', 'attention-needed', 'deterministic', 'claude-notification', '{}', 'local')`,
					FormatTS(baseNow.Add(10*time.Second))); err != nil {
					return err
				}
				close(started)
				<-release
				return nil
			})
		}()
		<-started
		_, rebuildErr := RebuildWorkflowState(testCtx(), path, baseNow.Add(time.Minute))
		if rebuildErr == nil {
			close(release)
			if err := <-done; err != nil {
				t.Fatal(err)
			}
			t.Fatal("rebuild succeeded while competing writer held transaction")
		}
		if !errors.Is(rebuildErr, ErrRebuildBusy) && !errors.Is(rebuildErr, ErrRebuildExclusive) {
			close(release)
			if err := <-done; err != nil {
				t.Fatal(err)
			}
			t.Fatalf("competing writer err = %v", rebuildErr)
		}
		close(release)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		_ = w.db.Close()
		// The committed racing write is seen by the subsequent replay.
		if _, err := RebuildWorkflowState(testCtx(), path, baseNow.Add(time.Minute)); err != nil {
			t.Fatal(err)
		}
		events, _, _, _, _ := rebuildDBCounts(t, path)
		if events != 4 {
			t.Fatalf("events after rebuild = %d want 4", events)
		}
		if got := rawScalar[int](t, path,
			"SELECT COUNT(*) FROM workflow_session_state WHERE project = 'p1' AND session_key = '%1:100:200'"); got != 1 {
			t.Fatalf("raced event missing from replay: %d", got)
		}
	})
}

func TestRebuildWorkflowStateCorrectionAndAudit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "jaxos.db")
	seededRebuildDB(t, path)
	eventsBefore, claimsBefore, mutationsBefore, runsBefore, sessionsBefore := rebuildDBCounts(t, path)
	// Corrupt both projections.
	rawExecStmts(t, path,
		"UPDATE workflow_run_state SET outcome = 'bogus', latest_finish_id = 999",
		"DELETE FROM workflow_session_state",
		"INSERT INTO workflow_session_state (transport, project, session_key, answer_source_id) VALUES ('pane', 'bogus', 'bogus', 123)")
	// Rebuild twice: both runs correct corruption and audit one mutation each.
	for i := 0; i < 2; i++ {
		counts, err := RebuildWorkflowState(testCtx(), path, baseNow.Add(time.Duration(i+1)*time.Minute))
		if err != nil {
			t.Fatalf("rebuild %d: %v", i+1, err)
		}
		if counts.Runs != runsBefore || counts.Sessions != sessionsBefore {
			t.Fatalf("counts = %+v want runs=%d sessions=%d", counts, runsBefore, sessionsBefore)
		}
		if i == 0 {
			rawExecStmts(t, path,
				"UPDATE workflow_run_state SET outcome = 'bogus-again'",
				"UPDATE workflow_session_state SET stop_status = 'bogus-again'")
		}
	}
	eventsAfter, claimsAfter, mutationsAfter, runsAfter, sessionsAfter := rebuildDBCounts(t, path)
	if eventsAfter != eventsBefore || claimsAfter != claimsBefore || runsAfter != runsBefore || sessionsAfter != sessionsBefore {
		t.Fatalf("counts changed: events %d->%d claims %d->%d runs %d->%d sessions %d->%d",
			eventsBefore, eventsAfter, claimsBefore, claimsAfter, runsBefore, runsAfter, sessionsBefore, sessionsAfter)
	}
	if mutationsAfter != mutationsBefore+2 {
		t.Fatalf("mutations = %d want %d", mutationsAfter, mutationsBefore+2)
	}
	if got := rawScalar[int](t, path, "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-rebuild' AND ok = 1"); got != 2 {
		t.Fatalf("rebuild audit count = %d", got)
	}
	if got := rawScalar[string](t, path, "SELECT outcome FROM workflow_run_state WHERE run_id = 'aaaaaaaaaaaa'"); got != "open" {
		t.Fatalf("run state not corrected: %q", got)
	}
	if got := rawScalar[string](t, path, "SELECT stop_status FROM workflow_session_state WHERE transport = 'pane' AND session_key = '%1:100:200'"); got != "blocked" {
		t.Fatalf("session state not corrected: %q", got)
	}
	if got := rawScalar[int](t, path, "SELECT COUNT(*) FROM workflow_session_state WHERE project = 'bogus'"); got != 0 {
		t.Fatalf("bogus row survived: %d", got)
	}
	if got := rawScalar[int](t, path, "SELECT COUNT(*) FROM rule_docs"); got != 0 {
		t.Fatalf("rebuild seeded rule docs: %d", got)
	}
	if got := rawScalar[int](t, path, "SELECT COUNT(*) FROM mutations WHERE kind = 'workflow-question-expired'"); got != 0 {
		t.Fatalf("rebuild created question-expired mutations: %d", got)
	}
}

func TestRebuildWorkflowStateFailureAtomic(t *testing.T) {
	path := filepath.Join(t.TempDir(), "jaxos.db")
	seededRebuildDB(t, path)
	// Both projections carry old sentinel values; a failing derived write must
	// roll back the whole rebuild and preserve both.
	rawExecStmts(t, path,
		"UPDATE workflow_run_state SET outcome = 'old-run'",
		"UPDATE workflow_session_state SET stop_status = 'old-session'",
		"CREATE TRIGGER fail_session_rebuild BEFORE INSERT ON workflow_session_state BEGIN SELECT RAISE(ABORT, 'projection failure'); END")
	oldRun := rawScalar[string](t, path, "SELECT outcome FROM workflow_run_state WHERE run_id = 'aaaaaaaaaaaa'")
	oldSession := rawScalar[string](t, path, "SELECT stop_status FROM workflow_session_state WHERE session_key = '%1:100:200'")
	mutationsBefore := rawScalar[int](t, path, "SELECT COUNT(*) FROM mutations")
	sessionsBefore := rawScalar[int](t, path, "SELECT COUNT(*) FROM workflow_session_state")
	_, err := RebuildWorkflowState(testCtx(), path, baseNow.Add(time.Minute))
	if err == nil {
		t.Fatal("rebuild succeeded despite derived write failure")
	}
	if !errors.Is(err, ErrRebuildFailed) {
		t.Fatalf("sanitized err = %v", err)
	}
	if strings.Contains(err.Error(), path) || strings.Contains(err.Error(), "projection failure") {
		t.Fatalf("err leaks details: %v", err)
	}
	if got := rawScalar[string](t, path, "SELECT outcome FROM workflow_run_state WHERE run_id = 'aaaaaaaaaaaa'"); got != oldRun {
		t.Fatalf("run projection rollback = %q want %q", got, oldRun)
	}
	if got := rawScalar[string](t, path, "SELECT stop_status FROM workflow_session_state WHERE session_key = '%1:100:200'"); got != oldSession {
		t.Fatalf("session projection rollback = %q want %q", got, oldSession)
	}
	if got := rawScalar[int](t, path, "SELECT COUNT(*) FROM mutations"); got != mutationsBefore {
		t.Fatalf("mutation survived failure: %d want %d", got, mutationsBefore)
	}
	if got := rawScalar[int](t, path, "SELECT COUNT(*) FROM workflow_session_state"); got != sessionsBefore {
		t.Fatalf("derived rows after failure = %d want %d", got, sessionsBefore)
	}
}
