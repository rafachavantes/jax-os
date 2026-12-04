package db

import (
	"database/sql/driver"
	"encoding/base64"
	"encoding/json"
	"net/url"
	"regexp"
	"strconv"

	sqlite "modernc.org/sqlite"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	ExecutionPageSize  = 20
	ExecutionCursorMax = 1024
	executionTsMax     = 128
)

var (
	executionKinds   = []string{"all", "build", "review", "spec", "plan", "diff"}
	executionStates  = []string{"all", "open", "finished", "success", "failure", "blocked", "cancelled", "interrupted", "approve", "approve-with-changes", "reject", "unknown"}
	executionPeriods = []string{"7d", "30d", "all"}
	projectLabelRe   = regexp.MustCompile(`^[\x20-\x7e]{1,64}$`)
)

func init() {
	_ = sqlite.RegisterDeterministicScalarFunction("jaxos_ts_ms", 1, func(_ *sqlite.FunctionContext, args []driver.Value) (driver.Value, error) {
		if len(args) != 1 {
			return nil, nil
		}
		text, ok := args[0].(string)
		if !ok || len(text) > executionTsMax {
			return nil, nil
		}
		ms, parsed := ParseWorkflowTs(text)
		if !parsed {
			return nil, nil
		}
		return ms, nil
	})
}

type ExecutionFilters struct {
	Project string
	Kind    string
	State   string
	Period  string
	Run     *ExecutionRunContext
	Limit   int
}

type ExecutionRunContext struct {
	Project string
	RunID   string
}

func (f ExecutionFilters) identity() string {
	var project any
	if f.Project != "" {
		project = f.Project
	}
	var run any
	if f.Run != nil {
		run = f.Run.Project + "/" + f.Run.RunID
	}
	encoded, _ := json.Marshal(struct {
		Project any    `json:"project"`
		Kind    string `json:"kind"`
		State   string `json:"state"`
		Period  string `json:"period"`
		Run     any    `json:"run"`
	}{project, f.Kind, f.State, f.Period, run})
	return string(encoded)
}

func containsValue(values []string, want string) bool {
	for _, value := range values {
		if value == want {
			return true
		}
	}
	return false
}

// ParseExecutionSearch applies the strict execution query grammar.
func ParseExecutionSearch(values url.Values) (ExecutionFilters, string) {
	controlled := []string{"project", "kind", "state", "period", "run", "cursor", "limit"}
	for key := range values {
		if !containsValue(controlled, key) {
			return ExecutionFilters{}, "unknown parameter: " + key
		}
	}
	for _, key := range controlled {
		if len(values[key]) > 1 {
			return ExecutionFilters{}, "duplicate parameter: " + key
		}
	}
	filters := ExecutionFilters{Kind: "all", State: "all", Period: "30d", Limit: ExecutionPageSize}
	if raw, present := values["project"]; present {
		project := raw[0]
		if !projectLabelRe.MatchString(project) {
			return ExecutionFilters{}, "invalid project"
		}
		filters.Project = project
	}
	if raw, present := values["kind"]; present {
		if !containsValue(executionKinds, raw[0]) {
			return ExecutionFilters{}, "invalid kind"
		}
		filters.Kind = raw[0]
	}
	if raw, present := values["state"]; present {
		if !containsValue(executionStates, raw[0]) {
			return ExecutionFilters{}, "invalid state"
		}
		filters.State = raw[0]
	}
	var rawRun string
	runPresent := false
	if raw, present := values["run"]; present {
		if !core.RunIDRe.MatchString(raw[0]) {
			return ExecutionFilters{}, "invalid run"
		}
		rawRun = raw[0]
		runPresent = true
	}
	rawPeriod := "30d"
	periodPresent := false
	if raw, present := values["period"]; present {
		rawPeriod = raw[0]
		periodPresent = true
	}
	if !containsValue(executionPeriods, rawPeriod) {
		return ExecutionFilters{}, "invalid period"
	}
	filters.Period = rawPeriod
	if runPresent {
		if filters.Project == "" {
			return ExecutionFilters{}, "run requires a destination"
		}
		filters.Run = &ExecutionRunContext{Project: filters.Project, RunID: rawRun}
		if periodPresent && rawPeriod != "all" {
			return ExecutionFilters{}, "run context uses period all"
		}
		filters.Period = "all"
	}
	if raw, present := values["limit"]; present {
		limitFloat, err := strconv.ParseFloat(raw[0], 64)
		if err != nil || limitFloat != float64(int(limitFloat)) || limitFloat < 1 || limitFloat > ExecutionPageSize {
			return ExecutionFilters{}, "invalid limit"
		}
		filters.Limit = int(limitFloat)
	}
	return filters, ""
}

type ExecutionCursor struct {
	V        int     `json:"v"`
	Fence    int64   `json:"fence"`
	LastID   int64   `json:"lastId"`
	Project  string  `json:"project"`
	RunID    string  `json:"runId"`
	Cutoff   *string `json:"cutoff"`
	Identity string  `json:"identity"`
}

var executionCursorRe = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)

func EncodeExecutionCursor(cursor ExecutionCursor) string {
	encoded, _ := json.Marshal(cursor)
	return base64.RawURLEncoding.EncodeToString(encoded)
}

func safeCursorInt(value any) (int64, bool) {
	number, ok := value.(float64)
	if !ok || number < 0 || number != float64(int64(number)) || number > 9007199254740991 {
		return 0, false
	}
	return int64(number), true
}

func DecodeExecutionCursor(raw string) (*ExecutionCursor, bool) {
	if raw == "" || len(raw) > ExecutionCursorMax || !executionCursorRe.MatchString(raw) {
		return nil, false
	}
	decoded, err := base64.RawURLEncoding.DecodeString(raw)
	if err != nil {
		return nil, false
	}
	var parsed any
	if err := json.Unmarshal(decoded, &parsed); err != nil {
		return nil, false
	}
	obj, ok := parsed.(map[string]any)
	if !ok {
		return nil, false
	}
	if v, _ := obj["v"].(float64); v != 1 {
		return nil, false
	}
	fence, okFence := safeCursorInt(obj["fence"])
	lastID, okLast := safeCursorInt(obj["lastId"])
	if !okFence || !okLast {
		return nil, false
	}
	project, okProject := obj["project"].(string)
	runID, okRun := obj["runId"].(string)
	if !okProject || !projectLabelRe.MatchString(project) || !okRun || !core.RunIDRe.MatchString(runID) {
		return nil, false
	}
	rawCutoff, cutoffPresent := obj["cutoff"]
	if !cutoffPresent {
		return nil, false
	}
	var cutoff *string
	if rawCutoff != nil {
		text, ok := rawCutoff.(string)
		if !ok || len(text) > 128 {
			return nil, false
		}
		if _, parsed := ParseWorkflowTs(text); !parsed {
			return nil, false
		}
		cutoff = &text
	}
	identity, okIdentity := obj["identity"].(string)
	if !okIdentity || len(identity) > 512 {
		return nil, false
	}
	return &ExecutionCursor{V: 1, Fence: fence, LastID: lastID, Project: project, RunID: runID, Cutoff: cutoff, Identity: identity}, true
}
