package httpapi

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

const (
	missionNameMax       = 80
	missionGoalMax       = 280
	missionStatusLineMax = 280
	milestoneTitleMax    = 60
	milestonesMax        = 12
)

func parseMissionMilestones(raw json.RawMessage) ([]string, string) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, "malformed milestone"
	}
	var items []json.RawMessage
	if err := json.Unmarshal(trimmed, &items); err != nil {
		return nil, "malformed milestone"
	}
	if len(items) < 1 {
		return nil, "malformed milestone"
	}
	if len(items) > milestonesMax {
		return nil, "too-many-milestones"
	}
	out := make([]string, 0, len(items))
	for _, item := range items {
		title, ok := decodeStrictString(item)
		if !ok {
			return nil, "malformed milestone"
		}
		out = append(out, title)
	}
	if err := core.ValidateMilestones(out); err != nil {
		if errors.Is(err, core.ErrTooManyMilestones) {
			return nil, "too-many-milestones"
		}
		return nil, "malformed milestone"
	}
	return out, ""
}

func (s *Server) handleMissionStart(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, 4096)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	obj, ok := parsePlainObject(raw)
	if !ok {
		writeErr(w, http.StatusOK, "malformed name")
		return
	}
	name, ok := decodeStrictString(obj["name"])
	if !ok || !core.ValidMissionText(name, missionNameMax) {
		writeErr(w, http.StatusOK, "malformed name")
		return
	}
	goal, ok := decodeStrictString(obj["goal"])
	if !ok || !core.ValidMissionText(goal, missionGoalMax) {
		writeErr(w, http.StatusOK, "malformed goal")
		return
	}
	autonomous := false
	if rawAutonomous, present := obj["autonomous"]; present {
		value, ok := decodeStrictBool(rawAutonomous)
		if !ok {
			writeErr(w, http.StatusOK, "malformed autonomous")
			return
		}
		autonomous = value
	}
	milestones, errKey := parseMissionMilestones(obj["milestones"])
	if errKey != "" {
		writeErr(w, http.StatusOK, errKey)
		return
	}
	mission, err := db.StartMission(r.Context(), s.opts.DB.Writer(), db.StartMissionInput{
		Name:       name,
		Goal:       goal,
		Milestones: milestones,
		Autonomous: autonomous,
	}, s.opts.Now())
	if err != nil {
		if errors.Is(err, db.ErrMissionActive) {
			writeErr(w, http.StatusOK, "mission-active")
			return
		}
		writeErr(w, http.StatusOK, "mission-write-failed")
		return
	}
	writeOK(w, mission)
}

func (s *Server) handleMissionCurrent(w http.ResponseWriter, r *http.Request) {
	mission, err := db.GetActiveMission(r.Context(), s.opts.DB.Reader())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, mission)
}

func (s *Server) handleMissionStatus(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, 4096)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	obj, ok := parsePlainObject(raw)
	if !ok {
		writeErr(w, http.StatusOK, "malformed status")
		return
	}
	statusLine, ok := decodeStrictString(obj["status_line"])
	if !ok || !core.ValidMissionText(statusLine, missionStatusLineMax) {
		writeErr(w, http.StatusOK, "malformed status")
		return
	}
	webhookEnabled := s.webhookEnabled()
	mission, err := db.UpdateMissionStatus(r.Context(), s.opts.DB.Writer(), statusLine, webhookEnabled, s.opts.Now())
	if err != nil {
		if errors.Is(err, db.ErrNoActiveMission) {
			writeErr(w, http.StatusOK, "no-active-mission")
			return
		}
		writeErr(w, http.StatusOK, "mission-write-failed")
		return
	}
	writeOK(w, mission)
}

func (s *Server) handleMissionMilestone(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, 4096)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	obj, ok := parsePlainObject(raw)
	if !ok {
		writeErr(w, http.StatusOK, "unknown-milestone")
		return
	}
	ref, ok := decodeStrictString(obj["milestone"])
	if !ok || ref == "" {
		writeErr(w, http.StatusOK, "unknown-milestone")
		return
	}
	state, ok := decodeStrictString(obj["state"])
	if !ok || (state != string(core.MilestoneDone) && state != string(core.MilestoneInProgress)) {
		writeErr(w, http.StatusOK, "malformed state")
		return
	}
	webhookEnabled := s.webhookEnabled()
	mission, err := db.UpdateMissionMilestone(r.Context(), s.opts.DB.Writer(), ref, core.MilestoneState(state), webhookEnabled, s.opts.Now())
	if err != nil {
		switch {
		case errors.Is(err, db.ErrNoActiveMission):
			writeErr(w, http.StatusOK, "no-active-mission")
		case errors.Is(err, db.ErrUnknownMilestone):
			writeErr(w, http.StatusOK, "unknown-milestone")
		default:
			writeErr(w, http.StatusOK, "mission-write-failed")
		}
		return
	}
	writeOK(w, mission)
}

func (s *Server) handleMissionFinish(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, 256)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	obj, ok := parsePlainObject(raw)
	if !ok {
		writeErr(w, http.StatusOK, "malformed outcome")
		return
	}
	outcome, ok := decodeStrictString(obj["outcome"])
	if !ok || (outcome != string(core.MissionDone) && outcome != string(core.MissionCancelled)) {
		writeErr(w, http.StatusOK, "malformed outcome")
		return
	}
	webhookEnabled := s.webhookEnabled()
	mission, err := db.FinishMission(r.Context(), s.opts.DB.Writer(), outcome, webhookEnabled, s.opts.Now())
	if err != nil {
		if errors.Is(err, db.ErrNoActiveMission) {
			writeErr(w, http.StatusOK, "no-active-mission")
			return
		}
		writeErr(w, http.StatusOK, "mission-write-failed")
		return
	}
	writeOK(w, mission)
}
