package httpapi

import (
	"context"
	"net/http"

	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/executions"
)

func (s *Server) handleExecutionsGet(w http.ResponseWriter, r *http.Request) {
	filters, message := db.ParseExecutionSearch(r.URL.Query())
	if message != "" {
		writeErr(w, http.StatusOK, message)
		return
	}
	var cursor *db.ExecutionCursor
	if r.URL.Query().Has("cursor") {
		decoded, ok := db.DecodeExecutionCursor(r.URL.Query().Get("cursor"))
		if !ok {
			writeErr(w, http.StatusOK, "invalid cursor")
			return
		}
		cursor = decoded
	}
	page, err := db.QueryExecutions(r.Context(), s.opts.DB.Reader(), filters, cursor, s.opts.Now().UnixMilli())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, page)
}

func (s *Server) executionCurrentLookup(ctx context.Context, selectors []executions.InspectionSelector) []executions.CurrentState {
	dbSelectors := make([]db.ExecutionSelector, 0, len(selectors))
	for _, selector := range selectors {
		dbSelectors = append(dbSelectors, db.ExecutionSelector{Destination: selector.Destination, RunID: selector.RunID})
	}
	states, err := db.GetCurrentRunStates(ctx, s.opts.DB.Reader(), dbSelectors)
	if err != nil {
		return nil
	}
	out := make([]executions.CurrentState, 0, len(states))
	for _, state := range states {
		current := executions.CurrentState{
			Destination: state.Destination, RunID: state.RunID,
			StartEventID: state.StartEventID, FinishEventID: state.FinishEventID,
			AttemptStartedAt: state.AttemptStartedAt, AttemptSession: state.AttemptSession,
		}
		if state.Row != nil {
			current.Row = &executions.CurrentRow{
				Outcome: state.Row.Outcome, Terminal: state.Row.Terminal,
				FinishEventID: state.Row.FinishEventID, FinishedAt: state.Row.FinishedAt,
				ContractStatus: state.Row.ContractStatus, DurationMs: state.Row.DurationMs,
				Warnings: state.Row.Warnings,
			}
		}
		out = append(out, current)
	}
	return out
}

func (s *Server) handleExecutionsInspectionGet(w http.ResponseWriter, r *http.Request) {
	selectors, message := executions.ParseInspectionSelectors(r.URL)
	if message != "" {
		writeErr(w, http.StatusOK, message)
		return
	}
	repoRoot := s.opts.WorkflowRepoRoot
	launcher := ""
	if repoRoot != "" {
		launcher = repoRoot + "/scripts/jaxflow.py"
	}
	rows, err := s.inspectionCoordinator.Inspect(r.Context(), selectors, executions.Deps{
		Now:           s.opts.Now,
		ReposRoot:     s.reposRoot(),
		Tmux:          nil,
		LauncherPath:  launcher,
		CurrentLookup: s.executionCurrentLookup,
	})
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, rows)
}
