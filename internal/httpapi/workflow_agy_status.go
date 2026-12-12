package httpapi

import (
	"bytes"
	"encoding/json"
	"errors"
	"io/fs"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

const agyStatusBodyCap = 4 * 1024

// agyStatusStore keeps the newest native observation per pane and incarnation.
type agyStatusStore struct {
	mu      sync.Mutex
	entries map[string]core.AgyStatusObservation
}

func (s *Server) handleWorkflowAgyStatusPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, agyStatusBodyCap)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	fields, ok := parsePlainObject(raw)
	if !ok || len(fields) != 8 {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	for _, key := range []string{"project", "pane", "tmux_incarnation", "pid", "start_time", "conversation_id", "running_count", "observed_at"} {
		if value, present := fields[key]; !present || bytes.Equal(value, []byte("null")) {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
	}
	var observation core.AgyStatusObservation
	if err := json.Unmarshal(raw, &observation); err != nil {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	if msg := validateAgyStatusObservation(observation, s.opts.Now()); msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	stat, err := s.opts.WorkflowReadProcStat(observation.PID)
	if err != nil || stat == nil || stat.PID != observation.PID ||
		stat.StartTime != observation.StartTime || !host.IsLiveAgyStat(stat) {
		writeErr(w, http.StatusOK, "producer not found")
		return
	}
	s.storeAgyStatus(observation)
	writeOK(w, map[string]bool{"accepted": true})
}

func validateAgyStatusObservation(observation core.AgyStatusObservation, now time.Time) string {
	if !core.PaneRe.MatchString(observation.Pane) || !core.IncarnationRe.MatchString(observation.TmuxIncarnation) {
		return "invalid pane identity"
	}
	if observation.PID <= 0 || observation.StartTime <= 0 {
		return "invalid producer identity"
	}
	if observation.RunningCount < 0 || observation.RunningCount > 1024 {
		return "invalid running count"
	}
	if observation.ObservedAt.IsZero() {
		return "invalid observation time"
	}
	age := now.Sub(observation.ObservedAt)
	if age < 0 || age > 30*time.Second {
		return "observation outside the admission window"
	}
	if observation.Project == "" && observation.ConversationID == "" {
		if observation.RunningCount != 0 {
			return "invalid startup clear"
		}
		return ""
	}
	if !boundedText(observation.Project, 256) || !core.UUIDRe.MatchString(observation.ConversationID) {
		return "invalid observation identity"
	}
	return ""
}

func (s *Server) storeAgyStatus(observation core.AgyStatusObservation) {
	key := core.PaneKey(observation.Pane, observation.TmuxIncarnation)
	s.agyStatus.mu.Lock()
	defer s.agyStatus.mu.Unlock()
	if s.agyStatus.entries == nil {
		s.agyStatus.entries = make(map[string]core.AgyStatusObservation)
	}
	if current, ok := s.agyStatus.entries[key]; ok {
		if current.StartTime > observation.StartTime {
			return
		}
		if current.StartTime == observation.StartTime && !observation.ObservedAt.After(current.ObservedAt) {
			return
		}
	}
	s.agyStatus.entries[key] = observation
}

// liveAgyStatuses qualifies stored observations against the current tmux and
// process facts. Failures suppress a contribution for this pass and keep the
// observation for revalidation; confirmed pane or producer removal discards it.
func (s *Server) liveAgyStatuses(tmuxOK bool, panes []host.LivePane) map[string]core.AgyStatusObservation {
	if !tmuxOK {
		return nil
	}
	s.agyStatus.mu.Lock()
	copied := make(map[string]core.AgyStatusObservation, len(s.agyStatus.entries))
	for key, observation := range s.agyStatus.entries {
		copied[key] = observation
	}
	s.agyStatus.mu.Unlock()
	byPane := make(map[string]host.LivePane, len(panes))
	for _, pane := range panes {
		byPane[pane.Pane] = pane
	}
	qualified := make(map[string]core.AgyStatusObservation, len(copied))
	for key, observation := range copied {
		pane, ok := byPane[observation.Pane]
		if !ok || pane.Incarnation != observation.TmuxIncarnation || pane.PaneDead {
			s.dropAgyStatus(key, observation)
			continue
		}
		if !agyPaneCommand(pane.CurrentCommand) {
			continue
		}
		stat, err := s.opts.WorkflowReadProcStat(observation.PID)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				s.dropAgyStatus(key, observation)
			}
			continue
		}
		if stat == nil || stat.PID != observation.PID {
			continue
		}
		if stat.StartTime != observation.StartTime || !host.IsLiveAgyStat(stat) {
			s.dropAgyStatus(key, observation)
			continue
		}
		qualified[key] = observation
	}
	return qualified
}

func agyPaneCommand(command string) bool {
	return strings.EqualFold(filepath.Base(command), "agy")
}

func (s *Server) dropAgyStatus(key string, expected core.AgyStatusObservation) {
	s.agyStatus.mu.Lock()
	defer s.agyStatus.mu.Unlock()
	if current, ok := s.agyStatus.entries[key]; ok && sameAgyStatus(current, expected) {
		delete(s.agyStatus.entries, key)
	}
}

func sameAgyStatus(a, b core.AgyStatusObservation) bool {
	return a.Project == b.Project && a.Pane == b.Pane && a.TmuxIncarnation == b.TmuxIncarnation &&
		a.PID == b.PID && a.StartTime == b.StartTime && a.ConversationID == b.ConversationID &&
		a.RunningCount == b.RunningCount && a.ObservedAt.Equal(b.ObservedAt)
}
