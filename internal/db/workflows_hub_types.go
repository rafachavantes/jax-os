package db

import "github.com/rafachavantes/jax-os/internal/core"

const (
	HubWindowMs      = int64(30 * 24 * 60 * 60 * 1000)
	HistoricalCap    = 50
	SubagentOrphanMs = int64(30 * 60 * 1000)
	LastActionWindow = int64(24 * 60 * 60 * 1000)
	heartbeatBuckets = 60
	timelineLimit    = 20
	maxTimelineScan  = 5000
)

const hookTelemetrySQL = "'tool-used', 'subagent-started', 'subagent-stopped'"
const launchRecordType = "builder-launched"

// LiveSnapshot is the tmux/Codex liveness facts a hub pass was built from.
type LiveSnapshot struct {
	PaneIDs        map[string]struct{}
	Incarnation    *string
	PaneCommands   map[string]string
	PaneDead       map[string]bool
	CodexTerminals []core.CodexTerminalObservation
	AgyStatuses    map[string]core.AgyStatusObservation
}

type Capsule struct {
	Status      string   `json:"status"`
	Minutes     *int     `json:"minutes"`
	DeclaredAt  string   `json:"declaredAt"`
	EventID     int64    `json:"eventId"`
	MergeAsk    *float64 `json:"mergeAsk"`
	Question    *string  `json:"question"`
	Answerable  bool     `json:"answerable"`
	MergeBranch string   `json:"mergeBranch,omitempty"`
	MergeTarget string   `json:"mergeTarget,omitempty"`
}

type PendingQuestion struct {
	EventID         int64          `json:"eventId"`
	Pane            string         `json:"pane"`
	TmuxIncarnation string         `json:"tmuxIncarnation"`
	Payload         map[string]any `json:"payload"`
}

type PaneRef struct {
	Pane            string `json:"pane"`
	TmuxIncarnation string `json:"tmuxIncarnation"`
}

type HubPane struct {
	Pane               string           `json:"pane"`
	TmuxIncarnation    string           `json:"tmuxIncarnation"`
	Session            *string          `json:"session"`
	Role               *string          `json:"role"`
	Live               bool             `json:"live"`
	Working            bool             `json:"working"`
	Capsule            *Capsule         `json:"capsule"`
	PendingQuestion    *PendingQuestion `json:"pendingQuestion"`
	LastEventTs        string           `json:"lastEventTs"`
	SubagentCount      int              `json:"subagentCount"`
	Runtime            string           `json:"runtime"`
	HarnessSession     *string          `json:"harnessSession"`
	CapsuleSession     *string          `json:"capsuleSession"`
	QuestionSession    *string          `json:"questionSession"`
	QuestionAnswerable *bool            `json:"questionAnswerable,omitempty"`
}

type HubCodexSession struct {
	ThreadID         string              `json:"threadId"`
	Status           string              `json:"status"`
	ActiveFlags      []string            `json:"activeFlags"`
	SourceOk         bool                `json:"sourceOk"`
	Working          bool                `json:"working"`
	Attention        bool                `json:"attention"`
	PendingAttention bool                `json:"pendingAttention"`
	RunInFlight      bool                `json:"runInFlight"`
	Capsule          *Capsule            `json:"capsule"`
	LastEventTs      *string             `json:"lastEventTs"`
	SubagentCount    int                 `json:"subagentCount"`
	Terminal         *core.CodexTerminal `json:"terminal,omitempty"`
}

type HubTimelineEvent struct {
	ID      int64   `json:"id"`
	Ts      string  `json:"ts"`
	Type    string  `json:"type"`
	Pane    *string `json:"pane"`
	Role    *string `json:"role"`
	Emitter string  `json:"emitter"`
	Payload any     `json:"payload"`
}

type HubActiveRun struct {
	RunID              string  `json:"runId"`
	StartedAt          *string `json:"startedAt"`
	Kind               *string `json:"kind"`
	Runtime            *string `json:"runtime"`
	Target             *string `json:"target"`
	Count              int     `json:"count"`
	LastStep           *string `json:"lastStep"`
	DestinationProject string  `json:"destinationProject,omitempty"`
	OwnershipUnknown   bool    `json:"ownershipUnknown,omitempty"`
}

type HubActiveRunSummary struct {
	RunID              string  `json:"runId"`
	Role               string  `json:"role"`
	Kind               *string `json:"kind"`
	Runtime            *string `json:"runtime"`
	Target             *string `json:"target"`
	StartedAt          *string `json:"startedAt"`
	DestinationProject string  `json:"destinationProject,omitempty"`
	OwnershipUnknown   bool    `json:"ownershipUnknown,omitempty"`
}

type Findings struct {
	High   int `json:"high"`
	Medium int `json:"medium"`
	Low    int `json:"low"`
}

type HubLastRun struct {
	RunID              string    `json:"runId"`
	Role               string    `json:"role"`
	Kind               *string   `json:"kind"`
	Runtime            *string   `json:"runtime"`
	Target             *string   `json:"target"`
	FinishedAt         *string   `json:"finishedAt"`
	Outcome            *string   `json:"outcome"`
	ContractStatus     string    `json:"contractStatus"`
	Stage              *string   `json:"stage"`
	Diagnostic         *string   `json:"diagnostic"`
	HeadSha            *string   `json:"headSha"`
	Findings           *Findings `json:"findings"`
	RuntimeModel       *string   `json:"runtimeModel"`
	ProfileName        *string   `json:"profileName"`
	ReportRel          *string   `json:"reportRel"`
	TargetRel          *string   `json:"targetRel"`
	VerifyCommand      *string   `json:"verifyCommand"`
	BuildCommand       *string   `json:"buildCommand"`
	DestinationProject string    `json:"destinationProject,omitempty"`
	OwnershipUnknown   bool      `json:"ownershipUnknown,omitempty"`
}

type LoopSummary struct {
	SpecCount  int      `json:"specCount"`
	PlanCount  int      `json:"planCount"`
	BuildCount int      `json:"buildCount"`
	DiffCount  int      `json:"diffCount"`
	Rounds     int      `json:"rounds"`
	Approved   bool     `json:"approved"`
	WallDays   *float64 `json:"wallDays"`
}

type HubSessionStatus struct {
	LatestKind   *string `json:"latestKind"`
	LatestTarget *string `json:"latestTarget"`
	LastSummary  *string `json:"lastSummary"`
}

type HubScopedActivity struct {
	Timeline      []HubTimelineEvent    `json:"timeline"`
	ActiveRun     *HubActiveRun         `json:"activeRun"`
	ActiveRuns    []HubActiveRunSummary `json:"activeRuns"`
	LastRun       *HubLastRun           `json:"lastRun"`
	Heartbeat     []int                 `json:"heartbeat"`
	LastAction    *LastAction           `json:"lastAction"`
	NewestEventTs *string               `json:"newestEventTs"`
	Status        *HubSessionStatus     `json:"status"`
}

type LastAction struct {
	Tool string `json:"tool"`
	Ts   string `json:"ts"`
}

type HubSessionSeat struct {
	SessionID *string           `json:"sessionId"`
	Transport string            `json:"transport"`
	Panes     []PaneRef         `json:"panes"`
	Name      *string           `json:"name"`
	Activity  HubScopedActivity `json:"activity"`
}

type HubSessionSplit struct {
	Seats                    []HubSessionSeat  `json:"seats"`
	Unlinked                 HubScopedActivity `json:"unlinked"`
	UnownedLastRun           *HubLastRun       `json:"unownedLastRun"`
	UnlinkedOwnershipUnknown bool              `json:"unlinkedOwnershipUnknown,omitempty"`
}

type HubProject struct {
	Panes           []HubPane             `json:"panes"`
	CodexSessions   []HubCodexSession     `json:"codexSessions"`
	CodexUntracked  bool                  `json:"codexUntracked"`
	PendingQuestion *PendingQuestion      `json:"pendingQuestion"`
	FreshnessCount  int                   `json:"freshnessCount"`
	NewestEventTs   *string               `json:"newestEventTs"`
	Timeline        []HubTimelineEvent    `json:"timeline"`
	ActiveRun       *HubActiveRun         `json:"activeRun"`
	ActiveRuns      []HubActiveRunSummary `json:"activeRuns"`
	LastRun         *HubLastRun           `json:"lastRun"`
	LoopSummary     *LoopSummary          `json:"loopSummary"`
	Heartbeat       []int                 `json:"heartbeat"`
	LastAction      *LastAction           `json:"lastAction"`
	Split           *HubSessionSplit      `json:"split,omitempty"`
}

type HubSettings struct {
	ArchiveAfterDays int `json:"archiveAfterDays"`
}

type HubEnvelopeData struct {
	ByProject           map[string]HubProject   `json:"byProject"`
	HistoricalTruncated bool                    `json:"historicalTruncated"`
	CodexSource         string                  `json:"codexSource"`
	TmuxSource          string                  `json:"tmuxSource"`
	Prefs               map[string]ProjectPrefs `json:"prefs"`
	Settings            HubSettings             `json:"settings"`
}

// ChildLogTailFn enriches an active build with its redacted last stream line.
type ChildLogTailFn func(repo, runID string) *string

// RelToRepos resolves a project artifact to a project-root relative href.
type RelToRepos func(project, target string) *string

type CodexSessionsResult struct {
	Sessions  []HubCodexSession
	SourceOk  bool
	Untracked bool
}
