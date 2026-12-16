package httpapi

import (
	"math"
	"net/http"
	"regexp"
	"strconv"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

var strictDecimalRe = regexp.MustCompile(`^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$`)

func parseHealthRange(raw string) db.HealthRange {
	switch db.HealthRange(raw) {
	case db.Range1h, db.Range24h, db.Range7d, db.Range90d:
		return db.HealthRange(raw)
	}
	return db.Range24h
}

type healthLatestPayload struct {
	Latest *db.HealthLatest `json:"latest"`
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.URL.Query().Get("view") == "latest" {
		latest, err := db.QueryLatestMetric(r.Context(), s.opts.DB.Reader())
		if err != nil {
			writeCollectorErr(w, err)
			return
		}
		writeOK(w, healthLatestPayload{Latest: latest})
		return
	}
	hostname, err := s.opts.Hostname()
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	payload, err := db.QueryMetrics(r.Context(), s.opts.DB.Reader(), parseHealthRange(r.URL.Query().Get("range")),
		s.opts.Now(), s.opts.Cores(), hostname)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, payload)
}

// validAuditBound intentionally narrows Date.parse freeform strings to
// ISO-8601 (spec §6.2.2): the UI and callers emit ISO only.
func validAuditBound(v string) bool {
	if len(v) == 0 || len(v) > 64 {
		return false
	}
	for _, r := range v {
		if r <= 0x1f || r == 0x7f {
			return false
		}
	}
	layouts := []string{
		"2006-01-02",
		"2006-01-02T15:04Z07:00",
		"2006-01-02T15:04",
		time.RFC3339Nano,
		"2006-01-02T15:04:05.999999999",
	}
	for _, layout := range layouts {
		if _, err := time.Parse(layout, v); err == nil {
			return true
		}
	}
	return false
}

// parseAuditLimit intentionally narrows parsing to strict base-10 decimal
// syntax (spec §6.2.2), then mirrors JS Number coercion and clamping.
func parseAuditLimit(raw string) int {
	trimmed := core.TrimJSWhitespace(raw)
	if trimmed == "" || !strictDecimalRe.MatchString(trimmed) {
		return 50
	}
	f, err := strconv.ParseFloat(trimmed, 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || math.Trunc(f) != f || f <= 0 {
		return 50
	}
	if f > 200 {
		return 200
	}
	return int(f)
}

func (s *Server) handleAudit(w http.ResponseWriter, r *http.Request) {
	query := r.URL.Query()
	if query.Has("offset") {
		writeErr(w, http.StatusOK, "offset is not supported")
		return
	}
	kind := query.Get("kind")
	if kind != "" && len(kind) > 256 {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	from := query.Get("from")
	to := query.Get("to")
	if (from != "" && !validAuditBound(from)) || (to != "" && !validAuditBound(to)) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	var cursor *db.MutationCursor
	if query.Has("cursor") {
		decoded, ok := db.DecodeMutationCursor(query.Get("cursor"))
		if !ok {
			writeErr(w, http.StatusOK, "invalid cursor")
			return
		}
		cursor = decoded
	}
	page, err := db.QueryMutations(r.Context(), s.opts.DB.Reader(), db.MutationQuery{
		Kind:   kind,
		From:   from,
		To:     to,
		Limit:  parseAuditLimit(query.Get("limit")),
		Cursor: cursor,
	})
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, page)
}
