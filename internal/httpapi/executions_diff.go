package httpapi

import (
	"net/http"
	"net/url"

	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/executions"
)

func isValidSHA40(s string) bool {
	if len(s) != 40 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// singleQueryParam preserves parameter presence. When absent it returns
// ("", false, true); when present it requires exactly one non-empty value.
func singleQueryParam(values url.Values, key string) (string, bool, bool) {
	vals, present := values[key]
	if !present {
		return "", false, true
	}
	if len(vals) != 1 || vals[0] == "" {
		return "", true, false
	}
	return vals[0], true, true
}

func parseDiffTargetQuery(values url.Values) (executions.DiffQuery, bool) {
	project, projectPresent, ok := singleQueryParam(values, "project")
	if !ok || !projectPresent {
		return executions.DiffQuery{}, false
	}
	runID, runPresent, ok := singleQueryParam(values, "run")
	if !ok {
		return executions.DiffQuery{}, false
	}
	branch, branchPresent, ok := singleQueryParam(values, "branch")
	if !ok {
		return executions.DiffQuery{}, false
	}
	base, basePresent, ok := singleQueryParam(values, "base")
	if !ok {
		return executions.DiffQuery{}, false
	}
	if runPresent && (branchPresent || basePresent) {
		return executions.DiffQuery{}, false
	}
	return executions.DiffQuery{
		Project: project,
		RunID:   runID,
		Branch:  branch,
		Base:    base,
	}, true
}

func (s *Server) diffDeps() executions.DiffDeps {
	var reader *db.DbReader
	if s.opts.DB != nil {
		reader = s.opts.DB.Reader()
	}
	return executions.DiffDeps{
		ReposRoot: s.reposRoot(),
		DBReader:  reader,
		Now:       s.opts.Now,
	}
}

func (s *Server) handleExecutionsDiffGet(w http.ResponseWriter, r *http.Request) {
	values, err := url.ParseQuery(r.URL.RawQuery)
	if err != nil {
		writeErr(w, http.StatusOK, "invalid-params")
		return
	}
	query, ok := parseDiffTargetQuery(values)
	if !ok {
		writeErr(w, http.StatusOK, "invalid-params")
		return
	}
	summary, err := s.diffService.GetSummary(r.Context(), query, s.diffDeps())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, summary)
}

func (s *Server) handleExecutionsDiffFileGet(w http.ResponseWriter, r *http.Request) {
	values, err := url.ParseQuery(r.URL.RawQuery)
	if err != nil {
		writeErr(w, http.StatusOK, "invalid-params")
		return
	}
	target, ok := parseDiffTargetQuery(values)
	if !ok {
		writeErr(w, http.StatusOK, "invalid-params")
		return
	}
	path, pathPresent, ok := singleQueryParam(values, "path")
	if !ok || !pathPresent {
		writeErr(w, http.StatusOK, "invalid-params")
		return
	}
	baseSHA, basePresent, ok := singleQueryParam(values, "baseSha")
	if !ok || (basePresent && !isValidSHA40(baseSHA)) {
		writeErr(w, http.StatusOK, "invalid-params")
		return
	}
	headSHA, headPresent, ok := singleQueryParam(values, "headSha")
	if !ok || (headPresent && !isValidSHA40(headSHA)) {
		writeErr(w, http.StatusOK, "invalid-params")
		return
	}
	fileContent, err := s.diffService.GetFile(r.Context(), executions.DiffFileQuery{
		DiffQuery: target,
		Path:      path,
		BaseSHA:   baseSHA,
		HeadSHA:   headSHA,
	}, s.diffDeps())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, fileContent)
}
