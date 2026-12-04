package workflow

import (
	"encoding/json"
	"regexp"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	SessionQueryCap     = 2048
	SessionNameCap      = 256
	HarnessSessionCap   = 512
	SessionAccessFormat = "#{pane_id}\t#{session_id}\t#{window_id}\t#{pid}\t#{start_time}\t#{pane_dead}\t#{window_active}\t#{pane_active}\t#{session_name}\t#{pane_current_command}\t#{pane_title}"
)

var (
	TargetRe      = regexp.MustCompile(`^\$[0-9]{1,10}:@[0-9]{1,10}\.%[0-9]{1,10}$`)
	sessionIDRe   = regexp.MustCompile(`^\$[0-9]{1,10}$`)
	windowIDRe    = regexp.MustCompile(`^@[0-9]{1,10}$`)
	sessionPIDRe  = regexp.MustCompile(`^[0-9]{1,10}$`)
	sessionTimeRe = regexp.MustCompile(`^[0-9]{1,20}$`)
	sessionNoSrv  = []*regexp.Regexp{
		regexp.MustCompile(`(?i)^no server running on [^\s]+$`),
		regexp.MustCompile(`(?i)^no server running at [^\s]+$`),
		regexp.MustCompile(`(?i)^no server running [^\s]+$`),
		regexp.MustCompile(`(?i)^error connecting to [^\s]+ \(No such file or directory\)$`),
	}
)

type SessionAccessCode string

const (
	SessionAccessInvalidSelector SessionAccessCode = "invalid-selector"
	SessionAccessUnconfigured    SessionAccessCode = "unconfigured"
	SessionAccessUnavailable     SessionAccessCode = "unavailable"
	SessionAccessLostTarget      SessionAccessCode = "lost-target"
	SessionAccessSourceFailure   SessionAccessCode = "source-failure"
)

var SessionAccessErrorText = map[SessionAccessCode]string{
	SessionAccessInvalidSelector: "invalid selector",
	SessionAccessUnconfigured:    "terminal access not configured",
	SessionAccessUnavailable:     "session target unavailable",
	SessionAccessLostTarget:      "session target lost",
	SessionAccessSourceFailure:   "session source unavailable",
}

// SessionAccessError is a bounded failure code; never raw command/path text.
type SessionAccessError struct {
	Code SessionAccessCode
}

func (e *SessionAccessError) Error() string { return SessionAccessErrorText[e.Code] }

func FailSessionAccess(code SessionAccessCode) error { return &SessionAccessError{Code: code} }

type SessionAccessSelector struct {
	Kind           string
	Project        string
	HarnessSession *string
	Pane           string
	Incarnation    string
	Session        string
}

func (s SessionAccessSelector) MarshalJSON() ([]byte, error) {
	if s.Kind == "tmux" {
		return json.Marshal(struct {
			Kind    string `json:"kind"`
			Session string `json:"session"`
		}{s.Kind, s.Session})
	}
	return json.Marshal(struct {
		Kind           string  `json:"kind"`
		Project        string  `json:"project"`
		HarnessSession *string `json:"harnessSession"`
		Pane           string  `json:"pane"`
		Incarnation    string  `json:"incarnation"`
	}{s.Kind, s.Project, s.HarnessSession, s.Pane, s.Incarnation})
}

type ExpectedSessionTarget struct {
	Target      string `json:"target"`
	Incarnation string `json:"incarnation"`
}

type ResolvedSessionAccess struct {
	Selector    SessionAccessSelector `json:"selector"`
	Expected    ExpectedSessionTarget `json:"expected"`
	SessionName string                `json:"sessionName"`
	Runtime     string                `json:"runtime"`
	ObservedAt  string                `json:"observedAt"`
	RoURL       string                `json:"roUrl"`
}

type TakenAccess struct {
	ResolvedSessionAccess
	RwURL string `json:"rwUrl"`
}

type SessionAccessConfig struct {
	Enabled bool
	RoURL   string
	RwURL   string
}

func boundedSessionText(value string, cap int) bool {
	return value != "" && len(value) <= cap && !hasControlByteRange(value, 0x1f)
}

func hasControlByteRange(value string, max byte) bool {
	for i := 0; i < len(value); i++ {
		if value[i] <= max {
			return true
		}
	}
	return false
}

func SessionAccessSelectorValue(raw any) (SessionAccessSelector, bool) {
	fields, ok := sessionEntriesOf(raw)
	if !ok {
		return SessionAccessSelector{}, false
	}
	kind := fields["kind"]
	if kind == "card" {
		project, projectOK := fields["project"]
		pane, paneOK := fields["pane"]
		incarnation, incOK := fields["incarnation"]
		if !projectOK || !projectOKString(project) || !boundedSessionText(project, SessionNameCap) {
			return SessionAccessSelector{}, false
		}
		if !paneOK || !core.PaneRe.MatchString(pane) || !incOK || !core.IncarnationRe.MatchString(incarnation) {
			return SessionAccessSelector{}, false
		}
		var harness *string
		if rawHarness, present := fields["harnessSession"]; present && rawHarness != "" {
			if !boundedSessionText(rawHarness, HarnessSessionCap) {
				return SessionAccessSelector{}, false
			}
			value := rawHarness
			harness = &value
		}
		return SessionAccessSelector{Kind: "card", Project: project, HarnessSession: harness, Pane: pane, Incarnation: incarnation}, true
	}
	if kind == "tmux" {
		session, ok := fields["session"]
		if !ok || !boundedSessionText(session, SessionNameCap) {
			return SessionAccessSelector{}, false
		}
		return SessionAccessSelector{Kind: "tmux", Session: session}, true
	}
	return SessionAccessSelector{}, false
}

func projectOKString(s string) bool { return s != "" }

// sessionEntriesOf accepts a decoded map of string values (a JSON null becomes "").
func sessionEntriesOf(raw any) (map[string]string, bool) {
	switch value := raw.(type) {
	case map[string]string:
		out := make(map[string]string, len(value))
		for key, entry := range value {
			out[key] = entry
		}
		return out, true
	case map[string]any:
		out := make(map[string]string, len(value))
		for key, entry := range value {
			if entry == nil {
				out[key] = ""
				continue
			}
			text, ok := entry.(string)
			if !ok {
				return nil, false
			}
			out[key] = text
		}
		return out, true
	case map[string]json.RawMessage:
		out := make(map[string]string, len(value))
		for key, entry := range value {
			trimmed := strings.TrimSpace(string(entry))
			if trimmed == "null" {
				out[key] = ""
				continue
			}
			var text string
			if err := json.Unmarshal(entry, &text); err != nil {
				return nil, false
			}
			out[key] = text
		}
		return out, true
	}
	return nil, false
}
