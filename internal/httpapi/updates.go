package httpapi

import (
	"context"
	"errors"
	"net/http"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/update"
)

func (s *Server) handleUpdatesGet(w http.ResponseWriter, r *http.Request) {
	var (
		snapshot *update.UpdateSnapshot
		err      error
	)
	if r.URL.Query().Get("cached") == "1" {
		snapshot, err = s.updateChecker.GetCached(r.Context())
	} else {
		snapshot, err = s.updateChecker.Get(r.Context())
	}
	writeUpdateSnapshot(w, snapshot, err)
}

func (s *Server) handleUpdatesCheckPost(w http.ResponseWriter, r *http.Request) {
	snapshot, err := s.updateChecker.ForceCheck(r.Context())
	writeUpdateSnapshot(w, snapshot, err)
}

func writeUpdateSnapshot(w http.ResponseWriter, snapshot *update.UpdateSnapshot, err error) {
	if err != nil {
		switch {
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			writeErr(w, http.StatusOK, "request-canceled")
		case errors.Is(err, core.ErrSettingsUnreadable):
			writeErr(w, http.StatusOK, "settings-unreadable")
		case errors.Is(err, core.ErrSettingsMalformed):
			writeErr(w, http.StatusOK, "settings-malformed")
		default:
			writeErr(w, http.StatusOK, "update-check-failed")
		}
		return
	}
	writeOK(w, snapshot)
}
