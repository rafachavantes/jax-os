package httpapi

import (
	"net/http"
	"net/url"

	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/executions"
)

func (s *Server) outputDeps() executions.OutputDeps {
	var reader *db.DbReader
	if s.opts.DB != nil {
		reader = s.opts.DB.Reader()
	}
	return executions.OutputDeps{
		ReposRoot:    s.reposRoot(),
		DBReader:     reader,
		Now:          s.opts.Now,
		Tmux:         s.inspectionTmux,
		Proc:         s.inspectionProc,
		LauncherPath: s.opts.WorkflowExecutable,
	}
}

func parseOutputQuery(values url.Values) (executions.OutputQuery, bool) {
	for key := range values {
		if key != "project" && key != "run" {
			return executions.OutputQuery{}, false
		}
	}
	project, hasProject, okProject := singleQueryParam(values, "project")
	runID, hasRun, okRun := singleQueryParam(values, "run")
	if !okProject || !hasProject || !okRun || !hasRun {
		return executions.OutputQuery{}, false
	}
	return executions.OutputQuery{
		Project: project,
		RunID:   runID,
	}, true
}

func (s *Server) handleExecutionsOutputGet(w http.ResponseWriter, r *http.Request) {
	values, err := url.ParseQuery(r.URL.RawQuery)
	if err != nil {
		writeErr(w, http.StatusOK, "invalid-params")
		return
	}
	query, ok := parseOutputQuery(values)
	if !ok {
		writeErr(w, http.StatusOK, "invalid-params")
		return
	}
	resp, err := executions.GetRunOutput(r.Context(), query, s.outputDeps())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, resp)
}
