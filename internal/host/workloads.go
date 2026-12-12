package host

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// ProcRow is one `ps` row.
type ProcRow struct {
	PID        int
	PPID       int
	UID        int
	Stat       string
	AgeSeconds int
	RSSKB      *int64
	Comm       string
}

// ProcSnapshot is the parsed ps output.
type ProcSnapshot struct {
	Processes []ProcRow
	Total     int
	Truncated bool
	Partial   bool
}

const maxPSProcesses = 10_000

var (
	psWorkloadsRe = regexp.MustCompile(`^\s*(\d{1,10})\s+(\d{1,10})\s+(\d{1,10})\s+(\S+)\s+(\d{1,10})\s+(\S+)\s+(.+)$`)
	psHeaderRe    = regexp.MustCompile(`^\s*PID\b`)
)

// ParsePsWorkloads parses `ps -eo pid=,ppid=,uid=,stat=,etimes=,rss=,comm=`.
func ParsePsWorkloads(raw string) ProcSnapshot {
	processes := make([]ProcRow, 0)
	malformed := 0
	for _, line := range splitAdjustedLines(raw) {
		if strings.TrimSpace(line) == "" {
			continue
		}
		if psHeaderRe.MatchString(line) {
			continue
		}
		m := psWorkloadsRe.FindStringSubmatch(line)
		if m == nil {
			malformed++
			continue
		}
		pid, err1 := strconv.Atoi(m[1])
		ppid, err2 := strconv.Atoi(m[2])
		uid, err3 := strconv.Atoi(m[3])
		age, err4 := strconv.Atoi(m[5])
		if err1 != nil || err2 != nil || err3 != nil || err4 != nil {
			malformed++
			continue
		}
		var rss *int64
		if parsed, err := strconv.ParseInt(m[6], 10, 64); err == nil {
			rss = &parsed
		}
		processes = append(processes, ProcRow{
			PID: pid, PPID: ppid, UID: uid, Stat: m[4], AgeSeconds: age, RSSKB: rss, Comm: strings.TrimSpace(m[7]),
		})
	}
	total := len(processes)
	truncated := total > maxPSProcesses
	if truncated {
		processes = processes[:maxPSProcesses]
	}
	return ProcSnapshot{Processes: processes, Total: total, Truncated: truncated, Partial: malformed > 0 || truncated}
}

// ProcStat is the identity-relevant part of /proc/<pid>/stat.
type ProcStat struct {
	PID       int
	Comm      string
	State     string
	PPID      int
	StartTime int64
}

// ParseProcStat handles spaces and parentheses in comm via the last ')'.
func ParseProcStat(raw string) *ProcStat {
	open := strings.IndexByte(raw, '(')
	closeIdx := strings.LastIndexByte(raw, ')')
	if open < 0 || closeIdx <= open {
		return nil
	}
	pid, err := strconv.Atoi(strings.TrimSpace(raw[:open]))
	if err != nil || pid <= 0 {
		return nil
	}
	rest := strings.Fields(strings.TrimSpace(raw[closeIdx+1:]))
	if len(rest) < 20 {
		return nil
	}
	ppid, err := strconv.Atoi(rest[1])
	if err != nil {
		return nil
	}
	startTime, err := strconv.ParseInt(rest[19], 10, 64)
	if err != nil {
		return nil
	}
	return &ProcStat{PID: pid, Comm: raw[open+1 : closeIdx], State: rest[0], PPID: ppid, StartTime: startTime}
}

// ReadProcStat reads one /proc/<pid>/stat. A missing process keeps
// errors.Is(err, fs.ErrNotExist); a malformed stat or PID mismatch errors.
func ReadProcStat(pid int) (*ProcStat, error) {
	raw, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return nil, err
	}
	stat := ParseProcStat(string(raw))
	if stat == nil || stat.PID != pid {
		return nil, fmt.Errorf("malformed /proc/%d/stat", pid)
	}
	return stat, nil
}

// IsLiveAgyStat reports a live process whose comm is the agy CLI.
func IsLiveAgyStat(stat *ProcStat) bool {
	if stat == nil || stat.State == "Z" || stat.State == "X" || stat.State == "x" {
		return false
	}
	return filepath.Base(strings.TrimSpace(stat.Comm)) == "agy"
}

var browserHelpers = []struct {
	re     *regexp.Regexp
	family string
}{
	{regexp.MustCompile(`(?i)^(google chrome|chrome|chromium)`), "chrome"},
	{regexp.MustCompile(`(?i)^firefox`), "firefox"},
}

// NormalizeFamily maps a comm to a bounded executable family.
func NormalizeFamily(comm string) string {
	whole := strings.TrimSpace(comm)
	for _, helper := range browserHelpers {
		if helper.re.MatchString(whole) {
			return helper.family
		}
	}
	fields := strings.Fields(whole)
	first := ""
	if len(fields) > 0 {
		first = fields[0]
	}
	parts := strings.Split(first, "/")
	base := parts[len(parts)-1]
	if len(base) > 64 {
		base = base[:64]
	}
	if base == "" {
		return "unknown"
	}
	return base
}

// OwnerReason explains why a process has no proven pane owner.
type OwnerReason string

const (
	ReasonNoPane   OwnerReason = "no-pane"
	ReasonMissing  OwnerReason = "missing"
	ReasonCycle    OwnerReason = "cycle"
	ReasonCrossUID OwnerReason = "cross-uid"
	ReasonRace     OwnerReason = "race"
	ReasonBudget   OwnerReason = "budget"
	ReasonDepth    OwnerReason = "depth"
	ReasonTmux     OwnerReason = "tmux"
)

// Attribution is the two-pass ownership proof.
type Attribution struct {
	OwnerByPID  map[int]string
	RootByPID   map[int]int
	ReasonByPID map[int]OwnerReason
	Partial     bool
}

// IdentityPhase is one before/after identity map.
type IdentityPhase struct {
	Stats       map[int]*ProcStat
	Attempted   map[int]bool
	DeadlineHit bool
}

// LivePaneSnapshot is the ownership-relevant pane set.
type LivePaneSnapshot struct {
	PaneIDs     map[string]bool
	Incarnation string
	PanePIDs    map[string]int64
	PaneDead    map[string]bool
}

// SnapshotFromLivePanes projects parsed panes into the ownership snapshot.
func SnapshotFromLivePanes(panes []LivePane) LivePaneSnapshot {
	snapshot := LivePaneSnapshot{
		PaneIDs:  make(map[string]bool, len(panes)),
		PanePIDs: make(map[string]int64, len(panes)),
		PaneDead: make(map[string]bool, len(panes)),
	}
	for i, pane := range panes {
		snapshot.PaneIDs[pane.Pane] = true
		snapshot.PanePIDs[pane.Pane] = pane.PanePID
		snapshot.PaneDead[pane.Pane] = pane.PaneDead
		if i == 0 {
			snapshot.Incarnation = pane.Incarnation
		}
	}
	return snapshot
}

type WorkloadPid struct {
	PID           int      `json:"pid"`
	PPID          int      `json:"ppid"`
	State         string   `json:"state"`
	AgeSeconds    int      `json:"ageSeconds"`
	RSSMb         *float64 `json:"rssMb"`
	ParentCommand *string  `json:"parentCommand"`
}

// WorkloadOwner is a validated pane or an unknown reason.
type WorkloadOwner struct {
	Kind   string `json:"kind"`
	Pane   string `json:"pane,omitempty"`
	Reason string `json:"reason,omitempty"`
}

// WorkloadGroup is one deterministic workload bucket.
type WorkloadGroup struct {
	Key               string        `json:"key"`
	Family            string        `json:"family"`
	Count             int           `json:"count"`
	Running           int           `json:"running"`
	Zombies           int           `json:"zombies"`
	RSSMb             *float64      `json:"rssMb"`
	MaxAgeSeconds     *int          `json:"maxAgeSeconds"`
	Owner             WorkloadOwner `json:"owner"`
	Project           *string       `json:"project"`
	Session           *string       `json:"session"`
	ContextObservedAt *string       `json:"contextObservedAt"`
	Purpose           *string       `json:"purpose"`
	Pids              []WorkloadPid `json:"pids"`
	DetailsTruncated  bool          `json:"detailsTruncated"`
}

// WorkloadCoverage reports ownership completeness.
type WorkloadCoverage struct {
	OwnershipKnown   int            `json:"ownershipKnown"`
	OwnershipUnknown int            `json:"ownershipUnknown"`
	Partial          bool           `json:"partial"`
	Reasons          map[string]int `json:"reasons"`
}

// WorkloadsSection is the /api/environment?section=workloads payload.
type WorkloadsSection struct {
	ObservedAt     string           `json:"observedAt"`
	State          string           `json:"state"`
	Groups         []WorkloadGroup  `json:"groups"`
	TotalProcesses int              `json:"totalProcesses"`
	Truncated      bool             `json:"truncated"`
	Coverage       WorkloadCoverage `json:"coverage"`
	Warning        *string          `json:"warning"`
}

// PaneContext is the last-known logical pane context.
type PaneContext struct {
	Project    *string
	Session    *string
	ObservedAt string
}

const (
	maxGroups       = 200
	maxGroupDetails = 10
)

// BuildWorkloadGroups buckets processes and applies the deterministic caps.
