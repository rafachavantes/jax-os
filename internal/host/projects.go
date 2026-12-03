package host

import (
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const statusCap = 256 * 1024

// ProjectStage is the status.md pipeline stage.
type ProjectStage string

// ProjectGate is an optional human commitment; nil is the normal case.
type ProjectGate string

const (
	StageSpec   ProjectStage = "spec"
	StageBuild  ProjectStage = "build"
	StageReview ProjectStage = "review"
	StageTest   ProjectStage = "test"
	StageShip   ProjectStage = "ship"

	GateAwaitingApproval ProjectGate = "awaiting-approval"
	GateBlocked          ProjectGate = "blocked"
)

// Project mirrors the projects.ts card. Path is set only for depth-2
// projects; tmux and flag are omitted only when empty at either depth.
type Project struct {
	Dir             string       `json:"dir"`
	Path            string       `json:"path,omitempty"`
	Name            string       `json:"name"`
	Stage           ProjectStage `json:"stage"`
	Gate            *ProjectGate `json:"gate"`
	LegacyGateField bool         `json:"legacyGateField"`
	Builder         string       `json:"builder"`
	Branch          string       `json:"branch"`
	Tmux            string       `json:"tmux,omitempty"`
	Flag            string       `json:"flag,omitempty"`
	Updated         string       `json:"updated"`
	Now             string       `json:"now"`
	Residuals       []string     `json:"residuals"`
	StatusMtime     string       `json:"statusMtime"`
	Archived        bool         `json:"archived"`
}

// ProjectScan is the /api/mission/projects payload.
type ProjectScan struct {
	Projects  []Project `json:"projects"`
	Skipped   int       `json:"skipped"`
	ReposRoot string    `json:"reposRoot"`
}

// StatusFields is the parsed, dir-independent part of status.md.
type StatusFields struct {
	Name            string
	Stage           ProjectStage
	Gate            *ProjectGate
	LegacyGateField bool
	Builder         string
	Branch          string
	Tmux            string
	Flag            string
	Updated         string
	Now             string
	Residuals       []string
	Archived        bool
}

var frontmatterRe = regexp.MustCompile(`(?s)^---\r?\n(.*?)\r?\n---`)

func validStage(stage ProjectStage) bool {
	switch stage {
	case StageSpec, StageBuild, StageReview, StageTest, StageShip:
		return true
	}
	return false
}

func parseGate(fields map[string]string) (*ProjectGate, bool) {
	if raw, ok := fields["gate"]; ok {
		if raw == string(GateAwaitingApproval) || raw == string(GateBlocked) {
			gate := ProjectGate(raw)
			return &gate, false
		}
		return nil, false
	}
	if raw, ok := fields["state"]; ok {
		if raw == string(GateAwaitingApproval) || raw == string(GateBlocked) {
			gate := ProjectGate(raw)
			return &gate, true
		}
		return nil, true
	}
	return nil, false
}

func splitAdjustedLines(s string) []string {
	lines := strings.Split(s, "\n")
	for i := range lines {
		lines[i] = strings.TrimSuffix(lines[i], "\r")
	}
	return lines
}

// ParseStatusMd hand-parses the flat frontmatter and the Now/Residuals
// sections. A dir fallback for Name is applied by the caller.
func ParseStatusMd(raw string) (StatusFields, bool) {
	m := frontmatterRe.FindStringSubmatch(raw)
	if m == nil {
		return StatusFields{}, false
	}
	fields := make(map[string]string)
	for _, line := range splitAdjustedLines(m[1]) {
		i := strings.Index(line, ": ")
		if i > 0 {
			fields[strings.TrimSpace(line[:i])] = strings.TrimSpace(line[i+2:])
		}
	}
	stage := ProjectStage(fields["stage"])
	if !validStage(stage) {
		return StatusFields{}, false
	}
	gate, legacy := parseGate(fields)
	body := raw[len(m[0]):]
	return StatusFields{
		Name:            fields["project"],
		Stage:           stage,
		Gate:            gate,
		LegacyGateField: legacy,
		Builder:         fields["builder"],
		Branch:          fields["branch"],
		Tmux:            fields["tmux"],
		Flag:            fields["flag"],
		Updated:         fields["updated"],
		Now:             extractNow(body),
		Residuals:       extractResiduals(body),
		Archived:        fields["archived"] == "true",
	}, true
}

var nowHeadingRe = regexp.MustCompile(`^##\s+Now\s*$`)
var residualsHeadingRe = regexp.MustCompile(`^##\s+Residuals\s*$`)

func sectionLines(markdown string, heading *regexp.Regexp) []string {
	lines := splitAdjustedLines(markdown)
	start := -1
	for i, line := range lines {
		if heading.MatchString(line) {
			start = i
			break
		}
	}
	if start == -1 {
		return nil
	}
	return lines[start+1:]
}

func extractNow(markdown string) string {
	para := make([]string, 0)
	for _, line := range sectionLines(markdown, nowHeadingRe) {
		line = core.TrimJSWhitespace(line)
		if line == "" && len(para) == 0 {
			continue
		}
		if line == "" || strings.HasPrefix(line, "#") {
			break
		}
		para = append(para, line)
	}
	return strings.Join(para, " ")
}

func stripBullet(line string) string {
	if len(line) > 1 && (line[0] == '-' || line[0] == '*') {
		rest := line[1:]
		trimmed := strings.TrimLeftFunc(rest, core.IsJSWhitespace)
		if len(trimmed) < len(rest) {
			return trimmed
		}
	}
	return line
}

func extractResiduals(markdown string) []string {
	items := make([]string, 0)
	for _, line := range sectionLines(markdown, residualsHeadingRe) {
		line = core.TrimJSWhitespace(line)
		if line == "" && len(items) == 0 {
			continue
		}
		if line == "" || strings.HasPrefix(line, "#") {
			break
		}
		items = append(items, stripBullet(line))
	}
	return items
}

func parseInstant(value string) (time.Time, bool) {
	if value == "" {
		return time.Time{}, false
	}
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339} {
		if t, err := time.Parse(layout, value); err == nil {
			return t, true
		}
	}
	return time.Time{}, false
}

func sortProjects(projects []Project) {
	sort.SliceStable(projects, func(i, j int) bool {
		ti, oki := parseInstant(projects[i].Updated)
		tj, okj := parseInstant(projects[j].Updated)
		if oki && okj {
			if !ti.Equal(tj) {
				return ti.After(tj)
			}
			return projects[i].Updated > projects[j].Updated
		}
		if oki != okj {
			return oki
		}
		return projects[i].Updated > projects[j].Updated
	})
}
