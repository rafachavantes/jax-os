package httpapi

import (
	"net/http"
	"time"
	"unicode/utf16"

	"github.com/rafachavantes/jax-os/internal/db"
)

const usageFilterMaxUnits = 256

func usageFilter(value string) (*string, bool) {
	if value == "" {
		return nil, true
	}
	if len(utf16.Encode([]rune(value))) > usageFilterMaxUnits {
		return nil, false
	}
	for _, r := range value {
		if r <= 0x1f || r == 0x7f {
			return nil, false
		}
	}
	return &value, true
}

func (s *Server) handleTokensUsage(w http.ResponseWriter, r *http.Request) {
	query := r.URL.Query()
	dates, err := db.ParseDayRange(query.Get("from"), query.Get("to"), s.opts.Now().Unix())
	if err != nil {
		writeErr(w, http.StatusBadRequest, "bad date range")
		return
	}
	rawRange := "7d"
	if query.Has("range") {
		rawRange = query.Get("range")
	}
	period := 0
	switch rawRange {
	case "7d":
		period = 7
	case "30d":
		period = 30
	case "90d":
		period = 90
	}
	if dates == nil && period == 0 {
		writeErr(w, http.StatusBadRequest, "bad range")
		return
	}
	agent, ok := usageFilter(query.Get("agent"))
	if !ok {
		writeErr(w, http.StatusBadRequest, "bad agent filter")
		return
	}
	model, ok := usageFilter(query.Get("model"))
	if !ok {
		writeErr(w, http.StatusBadRequest, "bad model filter")
		return
	}
	project, ok := usageFilter(query.Get("project"))
	if !ok {
		writeErr(w, http.StatusBadRequest, "bad project filter")
		return
	}
	params := db.UsageQueryParams{Range: period, Agent: agent, Model: model, Project: project}
	if dates != nil {
		params.From = &dates.From
		params.To = &dates.To
	}
	if s.opts.DB == nil {
		writeErr(w, http.StatusOK, "usage unavailable")
		return
	}
	snapshot, err := db.QueryTokensUsage(r.Context(), s.opts.DB.Reader(), params, s.opts.Now().Unix())
	if err != nil {
		writeErr(w, http.StatusOK, "usage unavailable")
		return
	}
	writeOK(w, snapshot)
}

func (s *Server) handleUsageCollect(w http.ResponseWriter, r *http.Request) {
	if s.opts.DB == nil || s.usageCollector == nil {
		writeErr(w, http.StatusOK, "usage unavailable")
		return
	}
	result, err := s.usageCollector.RunCatchUpLoop(r.Context(), 30*time.Second)
	if err != nil {
		writeErr(w, http.StatusOK, "usage unavailable")
		return
	}
	writeOK(w, result)
}
