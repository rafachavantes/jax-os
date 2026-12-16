package httpapi

import (
	"crypto/rand"
	"net/http"
	"time"
)

const (
	missionWaiterCap   = 16
	missionWaitTimeout = 25 * time.Second
)

func (s *Server) publishMissionChange() {
	s.missionMu.Lock()
	s.missionRevision = rand.Text()
	previous := s.missionChanged
	s.missionChanged = make(chan struct{})
	close(previous)
	s.missionMu.Unlock()
}

func (s *Server) handleMissionChanges(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	since := r.URL.Query().Get("since")
	s.missionMu.Lock()
	current := s.missionRevision
	if since == "" || since != current {
		s.missionMu.Unlock()
		writeOK(w, current)
		return
	}
	if s.missionWaiters >= missionWaiterCap {
		s.missionMu.Unlock()
		writeErr(w, http.StatusServiceUnavailable, "too many waiters")
		return
	}
	s.missionWaiters++
	changed := s.missionChanged
	s.missionMu.Unlock()
	defer func() {
		s.missionMu.Lock()
		s.missionWaiters--
		s.missionMu.Unlock()
	}()

	timer := time.NewTimer(missionWaitTimeout)
	defer timer.Stop()
	select {
	case <-changed:
	case <-timer.C:
	case <-r.Context().Done():
		return
	}
	s.missionMu.Lock()
	revision := s.missionRevision
	s.missionMu.Unlock()
	writeOK(w, revision)
}
