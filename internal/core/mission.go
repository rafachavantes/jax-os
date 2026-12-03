package core

import (
	"errors"
	"regexp"
	"strconv"
	"strings"
	"time"
)

var ForwardableEventTypes = []string{
	"run-finished",
	"question",
	"attention-needed",
	"merge-approved",
	"mission-status-updated",
	"mission-finished",
	"pr-opened",
}

var DefaultForwardTypes = []string{"question", "attention-needed", "mission-finished"}

var HookTelemetryTypes = []string{"tool-used", "subagent-started", "subagent-stopped"}

const HookTelemetryRetention = 30 * 24 * time.Hour

type MilestoneState string

const (
	MilestonePending    MilestoneState = "pending"
	MilestoneInProgress MilestoneState = "in-progress"
	MilestoneDone       MilestoneState = "done"
)

type MissionMilestone struct {
	Title string         `json:"title"`
	State MilestoneState `json:"state"`
}

type UserMissionState string

const (
	MissionActive    UserMissionState = "active"
	MissionDone      UserMissionState = "done"
	MissionCancelled UserMissionState = "cancelled"
)

type UserMission struct {
	ID         int64              `json:"id"`
	Name       string             `json:"name"`
	Goal       string             `json:"goal"`
	StatusLine string             `json:"statusLine"`
	State      UserMissionState   `json:"state"`
	StartedAt  string             `json:"startedAt"`
	EndedAt    *string            `json:"endedAt"`
	Milestones []MissionMilestone `json:"milestones"`
	Autonomous bool               `json:"autonomous"`
}

var (
	ErrMalformedMilestone   = errors.New("malformed milestone")
	ErrTooManyMilestones    = errors.New("too-many-milestones")
	ErrUnknownForwardType   = errors.New("unknown forward type")
	ErrDuplicateForwardType = errors.New("duplicate forward type")
)

var milestoneNumericRe = regexp.MustCompile(`^[1-9][0-9]*$`)

func hasASCIIControl(s string) bool {
	for _, r := range s {
		if r <= 0x1f || r == 0x7f {
			return true
		}
	}
	return false
}

// ValidMissionText mirrors src/lib/workflow.ts validMissionText: non-empty,
// at most maxUTF16 UTF-16 units, already trimmed of ECMAScript whitespace,
// and free of ASCII control characters.
func ValidMissionText(s string, maxUTF16 int) bool {
	n := UTF16Len(s)
	if n < 1 || n > maxUTF16 {
		return false
	}
	if s != TrimJSWhitespace(s) {
		return false
	}
	return !hasASCIIControl(s)
}

func normalizeMilestoneKey(s string) string {
	fields := strings.FieldsFunc(strings.ToLower(s), IsJSWhitespace)
	return strings.Join(fields, " ")
}

// ValidateMilestones enforces 1..=12 non-numeric, uniquely named milestones.
func ValidateMilestones(milestones []string) error {
	if len(milestones) < 1 {
		return ErrMalformedMilestone
	}
	if len(milestones) > 12 {
		return ErrTooManyMilestones
	}
	seen := make(map[string]struct{}, len(milestones))
	for _, m := range milestones {
		if !ValidMissionText(m, 60) || milestoneNumericRe.MatchString(m) {
			return ErrMalformedMilestone
		}
		key := normalizeMilestoneKey(m)
		if _, dup := seen[key]; dup {
			return ErrMalformedMilestone
		}
		seen[key] = struct{}{}
	}
	return nil
}

// ResolveMilestoneIndex resolves a whole-string positive integer as a
// 1-based index, else an exact case-sensitive title; -1 when neither.
func ResolveMilestoneIndex(milestones []MissionMilestone, ref string) int {
	if milestoneNumericRe.MatchString(ref) {
		i, err := strconv.Atoi(ref)
		if err != nil {
			return -1
		}
		idx := i - 1
		if idx >= 0 && idx < len(milestones) {
			return idx
		}
		return -1
	}
	for i, m := range milestones {
		if m.Title == ref {
			return i
		}
	}
	return -1
}

// ValidateForwardTypes accepts only subsets of ForwardableEventTypes and
// rejects duplicates explicitly.
func ValidateForwardTypes(types []string) error {
	allowed := make(map[string]struct{}, len(ForwardableEventTypes))
	for _, t := range ForwardableEventTypes {
		allowed[t] = struct{}{}
	}
	seen := make(map[string]struct{}, len(types))
	for _, t := range types {
		if _, ok := allowed[t]; !ok {
			return ErrUnknownForwardType
		}
		if _, dup := seen[t]; dup {
			return ErrDuplicateForwardType
		}
		seen[t] = struct{}{}
	}
	return nil
}

// ValidBasename bounds a repo/project basename: 1..=255 UTF-8 bytes, no
// slash, no "..", no NUL.
func ValidBasename(s string) bool {
	return len(s) >= 1 && len(s) <= 255 &&
		!strings.Contains(s, "/") &&
		!strings.Contains(s, "..") &&
		!strings.ContainsRune(s, '\x00')
}
