package host

import (
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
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

const (
	maxAncestors            = 64
	maxPhaseReads           = 1024
	readConcurrency         = 8
	identityReadTimeout     = 2 * time.Second
	identityDeadline        = 5 * time.Second
	maxOriginalIdentityRead = 8
)

type pendingRead struct {
	done chan struct{}
	stat *ProcStat
}

// IdentityReader owns raw /proc identity reads with a bounded concurrency and
// joins callers asking for the same still-pending PID.
type IdentityReader struct {
	read        func(int) (string, error)
	now         func() time.Duration
	concurrency int
	perRead     time.Duration
	sem         chan struct{}
	mu          sync.Mutex
	pending     map[int]*pendingRead
}

// NewIdentityReader builds a reader; concurrency is clamped to [0,8].
func NewIdentityReader(read func(int) (string, error), now func() time.Duration, concurrency int) *IdentityReader {
	if concurrency < 0 {
		concurrency = 0
	}
	if concurrency > maxOriginalIdentityRead {
		concurrency = maxOriginalIdentityRead
	}
	return &IdentityReader{
		read: read, now: now, concurrency: concurrency, perRead: identityReadTimeout,
		sem: make(chan struct{}, concurrency), pending: make(map[int]*pendingRead),
	}
}

// ReadPID returns a stat, or budget when the read could not be admitted or
// completed inside the allowance.
func (r *IdentityReader) ReadPID(pid int, deadline time.Duration) (*ProcStat, bool) {
	if r.concurrency == 0 || r.now() >= deadline {
		return nil, true
	}
	r.mu.Lock()
	if entry := r.pending[pid]; entry != nil {
		r.mu.Unlock()
		return waitPending(entry, deadline, r.now)
	}
	r.mu.Unlock()
	if !r.acquire(deadline) {
		return nil, true
	}
	entry := &pendingRead{done: make(chan struct{})}
	r.mu.Lock()
	if existing := r.pending[pid]; existing != nil {
		// Another goroutine won the race; join it instead of starting a second read.
		r.mu.Unlock()
		<-r.sem
		return waitPending(existing, deadline, r.now)
	}
	r.pending[pid] = entry
	r.mu.Unlock()
	go func() {
		stat, err := r.read(pid)
		if err == nil {
			parsed := ParseProcStat(stat)
			if parsed != nil && parsed.PID == pid {
				entry.stat = parsed
			}
		}
		r.mu.Lock()
		delete(r.pending, pid)
		r.mu.Unlock()
		<-r.sem
		close(entry.done)
	}()
	return waitPending(entry, deadline, r.now)
}

func waitPending(entry *pendingRead, deadline time.Duration, now func() time.Duration) (*ProcStat, bool) {
	remaining := deadline - now()
	if remaining <= 0 {
		return nil, true
	}
	timer := time.NewTimer(remaining)
	defer timer.Stop()
	select {
	case <-entry.done:
		return entry.stat, false
	case <-timer.C:
		return nil, true
	}
}

func (r *IdentityReader) acquire(deadline time.Duration) bool {
	select {
	case r.sem <- struct{}{}:
		return true
	default:
	}
	remaining := deadline - r.now()
	if remaining <= 0 {
		return false
	}
	timer := time.NewTimer(remaining)
	defer timer.Stop()
	select {
	case r.sem <- struct{}{}:
		return true
	case <-timer.C:
		return false
	}
}

// OrderIdentityPids prioritizes pane PIDs, then completed ps chains to a
// pane, then the remainder, capped before scheduling.
func OrderIdentityPids(snapshot ProcSnapshot, panePIDs map[string]int64) []int {
	byPID := make(map[int]ProcRow, len(snapshot.Processes))
	for _, process := range snapshot.Processes {
		byPID[process.PID] = process
	}
	paneSet := make(map[int]bool)
	for _, pid := range panePIDs {
		if pid > 0 {
			paneSet[int(pid)] = true
		}
	}
	required := make(map[int]bool)
	for _, process := range snapshot.Processes {
		seen := make(map[int]bool)
		current := process
		found := false
		for depth := 0; depth < maxAncestors; depth++ {
			if current.PID == 0 || seen[current.PID] {
				break
			}
			seen[current.PID] = true
			if paneSet[current.PID] {
				found = true
				break
			}
			next, ok := byPID[current.PPID]
			if !ok || current.PPID == current.PID {
				break
			}
			current = next
		}
		if found {
			for pid := range seen {
				required[pid] = true
			}
		}
		if paneSet[process.PID] {
			required[process.PID] = true
		}
	}
	paneOrder := make([]int, 0, len(paneSet))
	for pid := range paneSet {
		paneOrder = append(paneOrder, pid)
	}
	sort.Ints(paneOrder)
	requiredOrder := make([]int, 0)
	for pid := range required {
		if !paneSet[pid] {
			requiredOrder = append(requiredOrder, pid)
		}
	}
	sort.Ints(requiredOrder)
	rest := make([]int, 0)
	for _, process := range snapshot.Processes {
		if !paneSet[process.PID] && !required[process.PID] {
			rest = append(rest, process.PID)
		}
	}
	sort.Ints(rest)
	ordered := append(append(paneOrder, requiredOrder...), rest...)
	if len(ordered) > maxPhaseReads {
		ordered = ordered[:maxPhaseReads]
	}
	return ordered
}

// ReadIdentityPhase reads every ordered PID through the shared reader.
func ReadIdentityPhase(pids []int, reader *IdentityReader, deadline time.Duration, now func() time.Duration) IdentityPhase {
	phase := IdentityPhase{Stats: make(map[int]*ProcStat), Attempted: make(map[int]bool)}
	var mu sync.Mutex
	sem := make(chan struct{}, readConcurrency)
	var wg sync.WaitGroup
	for _, pid := range pids {
		wg.Add(1)
		go func(pid int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			if now() >= deadline {
				mu.Lock()
				phase.DeadlineHit = true
				mu.Unlock()
				return
			}
			stat, budget := reader.ReadPID(pid, deadline)
			mu.Lock()
			defer mu.Unlock()
			if budget {
				return
			}
			phase.Attempted[pid] = true
			if stat != nil && stat.PID == pid {
				phase.Stats[pid] = stat
			}
		}(pid)
	}
	wg.Wait()
	return phase
}

func consistent(pid int, before, after map[int]*ProcStat, psPPID int, hasPSPPID bool) string {
	first := before[pid]
	second := after[pid]
	if first == nil || second == nil || first.PID != pid || second.PID != pid {
		return "missing"
	}
	if first.StartTime != second.StartTime || first.PPID != second.PPID {
		return "race"
	}
	if hasPSPPID && psPPID != first.PPID {
		return "race"
	}
	return "ok"
}

// AttributeInput is the complete two-pass proof input.
type AttributeInput struct {
	Snapshot          ProcSnapshot
	PanePIDs          map[string]int64
	PaneIncarnation   string
	Before            IdentityPhase
	After             IdentityPhase
	Live              *LivePaneSnapshot
	PaneDead          map[string]bool
	PaneSnapshotKnown bool
	Partial           bool
}

// AttributeOwners proves ownership leaf-to-pane in both passes; anything less
// is an explicit unknown reason.
func AttributeOwners(input AttributeInput) Attribution {
	paneByPID := make(map[int]string)
	for pane, pid := range input.PanePIDs {
		if pid > 0 {
			paneByPID[int(pid)] = pane
		}
	}
	byPID := make(map[int]ProcRow, len(input.Snapshot.Processes))
	for _, process := range input.Snapshot.Processes {
		byPID[process.PID] = process
	}
	owner := make(map[int]string)
	root := make(map[int]int)
	reasons := make(map[int]OwnerReason)
	partial := input.Partial || input.Before.DeadlineHit || input.After.DeadlineHit
	attemptedBoth := func(pid int) bool { return input.Before.Attempted[pid] && input.After.Attempted[pid] }
	noPaneRoot := func(process ProcRow) (int, bool) {
		seen := make(map[int]bool)
		current := process
		for depth := 0; depth < maxAncestors; depth++ {
			if seen[current.PID] {
				return 0, false
			}
			seen[current.PID] = true
			if _, isPane := paneByPID[current.PID]; isPane {
				return 0, false
			}
			if current.UID == 0 && current.PID == 1 {
				return current.PID, true
			}
			if current.PPID <= 0 || current.PPID == current.PID {
				return 0, false
			}
			next, ok := byPID[current.PPID]
			if !ok {
				return 0, false
			}
			current = next
		}
		return 0, false
	}
	for _, process := range input.Snapshot.Processes {
		unknown := func(reason OwnerReason, rootPID int) {
			reasons[process.PID] = reason
			root[process.PID] = rootPID
			if reason != ReasonNoPane {
				partial = true
			}
		}
		if !input.Before.Attempted[process.PID] && !input.After.Attempted[process.PID] {
			unknown(ReasonBudget, process.PID)
			continue
		}
		psRow, hasPSRow := byPID[process.PID]
		leaf := consistent(process.PID, input.Before.Stats, input.After.Stats, psRow.PPID, hasPSRow)
		if leaf == "missing" {
			if attemptedBoth(process.PID) {
				unknown(ReasonMissing, process.PID)
			} else {
				unknown(ReasonBudget, process.PID)
			}
			continue
		}
		if leaf == "race" {
			unknown(ReasonRace, process.PID)
			continue
		}
		if rootPID, ok := noPaneRoot(process); ok {
			reason := ReasonTmux
			if input.PaneSnapshotKnown {
				reason = ReasonNoPane
			}
			unknown(reason, rootPID)
			continue
		}

		seen := make(map[int]bool)
		currentPID := process.PID
		rootPID := process.PID
		var failed OwnerReason
		failedSet := false
		pane := ""
		panePID := 0
		for depth := 0; depth < maxAncestors; depth++ {
			if seen[currentPID] {
				failed, failedSet = ReasonCycle, true
				break
			}
			seen[currentPID] = true
			rootPID = currentPID
			if name, ok := paneByPID[currentPID]; ok {
				pane = name
				panePID = currentPID
				break
			}
			if _, ok := byPID[currentPID]; !ok {
				failed, failedSet = ReasonMissing, true
				break
			}
			stat := input.Before.Stats[currentPID]
			if stat == nil {
				if attemptedBoth(currentPID) {
					failed = ReasonMissing
				} else {
					failed = ReasonBudget
				}
				failedSet = true
				break
			}
			if stat.PPID <= 0 || stat.PPID == currentPID {
				failed, failedSet = ReasonNoPane, true
				break
			}
			parentRow, ok := byPID[stat.PPID]
			if !ok {
				if stat.PPID <= 1 {
					failed = ReasonNoPane
				} else {
					failed = ReasonMissing
				}
				failedSet = true
				break
			}
			if parentRow.UID != process.UID {
				failed, failedSet = ReasonCrossUID, true
				break
			}
			relation := consistent(stat.PPID, input.Before.Stats, input.After.Stats, parentRow.PPID, true)
			if relation == "missing" {
				if attemptedBoth(stat.PPID) {
					failed = ReasonMissing
				} else {
					failed = ReasonBudget
				}
				failedSet = true
				break
			}
			if relation == "race" {
				failed, failedSet = ReasonRace, true
				break
			}
			currentPID = stat.PPID
		}
		if pane == "" {
			reason := failed
			if !failedSet {
				reason = ReasonDepth
			}
			unknown(reason, rootPID)
			continue
		}
		paneRow, paneHasPSRow := byPID[panePID]
		paneStat := consistent(panePID, input.Before.Stats, input.After.Stats, paneRow.PPID, paneHasPSRow)
		if paneStat != "ok" {
			if paneStat == "missing" {
				if attemptedBoth(panePID) {
					unknown(ReasonMissing, panePID)
				} else {
					unknown(ReasonBudget, panePID)
				}
			} else {
				unknown(ReasonRace, panePID)
			}
			continue
		}
		live := input.Live
		if live == nil || !live.PaneIDs[pane] ||
			input.PaneDead[pane] != false || live.PaneDead[pane] != false ||
			live.Incarnation != input.PaneIncarnation || live.PanePIDs[pane] != int64(panePID) {
			unknown(ReasonRace, panePID)
			continue
		}
		owner[process.PID] = pane
		root[process.PID] = panePID
	}
	return Attribution{OwnerByPID: owner, RootByPID: root, ReasonByPID: reasons, Partial: partial}
}

// WorkloadPid is a bounded process detail row.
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
func BuildWorkloadGroups(now time.Time, snapshot ProcSnapshot, attribution Attribution, contexts map[string]PaneContext, warning *string) WorkloadsSection {
	byPID := make(map[int]ProcRow, len(snapshot.Processes))
	for _, process := range snapshot.Processes {
		byPID[process.PID] = process
	}
	type bucket struct {
		owner WorkloadOwner
		rows  []ProcRow
	}
	buckets := make(map[string]*bucket)
	for _, process := range snapshot.Processes {
		family := NormalizeFamily(process.Comm)
		pane, owned := attribution.OwnerByPID[process.PID]
		var owner WorkloadOwner
		if owned {
			owner = WorkloadOwner{Kind: "pane", Pane: pane}
		} else {
			reason := attribution.ReasonByPID[process.PID]
			if reason == "" {
				reason = ReasonNoPane
			}
			owner = WorkloadOwner{Kind: "unknown", Reason: string(reason)}
		}
		root := attribution.RootByPID[process.PID]
		if root == 0 {
			root = process.PID
		}
		key := "unknown:" + strconv.Itoa(process.UID) + ":" + family + ":" + strconv.Itoa(root)
		if owned {
			key = "pane:" + pane + ":" + family
		}
		entry := buckets[key]
		if entry == nil {
			entry = &bucket{owner: owner}
			buckets[key] = entry
		}
		entry.rows = append(entry.rows, process)
	}

	groups := make([]WorkloadGroup, 0, len(buckets))
	for key, entry := range buckets {
		rows := entry.rows
		running := 0
		for _, row := range rows {
			if !strings.HasPrefix(row.Stat, "Z") {
				running++
			}
		}
		var rssSum float64
		rssKnown := false
		maxAge := -1
		for _, row := range rows {
			if row.RSSKB != nil && *row.RSSKB >= 0 {
				rssSum += float64(*row.RSSKB) / 1024
				rssKnown = true
			}
			if row.AgeSeconds > maxAge {
				maxAge = row.AgeSeconds
			}
		}
		var rssMb *float64
		if rssKnown {
			value := rssSum
			rssMb = &value
		}
		var maxAgePtr *int
		if maxAge >= 0 {
			value := maxAge
			maxAgePtr = &value
		}
		details := rows
		truncatedDetails := false
		if len(details) > maxGroupDetails {
			details = details[:maxGroupDetails]
			truncatedDetails = true
		}
		pids := make([]WorkloadPid, 0, len(details))
		for _, row := range details {
			var rss *float64
			if row.RSSKB != nil && *row.RSSKB >= 0 {
				value := float64(*row.RSSKB) / 1024
				rss = &value
			}
			var parentCommand *string
			if strings.HasPrefix(row.Stat, "Z") {
				if parentRow, ok := byPID[row.PPID]; ok {
					value := parentRow.Comm
					parentCommand = &value
				}
			}
			pids = append(pids, WorkloadPid{
				PID: row.PID, PPID: row.PPID, State: row.Stat, AgeSeconds: row.AgeSeconds,
				RSSMb: rss, ParentCommand: parentCommand,
			})
		}
		group := WorkloadGroup{
			Key: key, Family: NormalizeFamily(rows[0].Comm), Count: len(rows), Running: running,
			Zombies: len(rows) - running, RSSMb: rssMb, MaxAgeSeconds: maxAgePtr, Owner: entry.owner,
			Pids: pids, DetailsTruncated: truncatedDetails,
		}
		if entry.owner.Kind == "pane" {
			if context, ok := contexts[entry.owner.Pane]; ok {
				group.Project = context.Project
				group.Session = context.Session
				value := context.ObservedAt
				group.ContextObservedAt = &value
			}
			purpose := "tmux-pane"
			group.Purpose = &purpose
		}
		groups = append(groups, group)
	}
	sort.SliceStable(groups, func(i, j int) bool {
		left, right := -1.0, -1.0
		if groups[i].RSSMb != nil {
			left = *groups[i].RSSMb
		}
		if groups[j].RSSMb != nil {
			right = *groups[j].RSSMb
		}
		if left != right {
			return left > right
		}
		return strings.Compare(groups[i].Key, groups[j].Key) < 0
	})
	truncated := len(groups) > maxGroups
	if truncated {
		groups = groups[:maxGroups]
	}
	known := 0
	for _, process := range snapshot.Processes {
		if _, ok := attribution.OwnerByPID[process.PID]; ok {
			known++
		}
	}
	reasons := make(map[string]int)
	for _, reason := range attribution.ReasonByPID {
		reasons[string(reason)]++
	}
	return WorkloadsSection{
		ObservedAt: core.FormatTS(now),
		State:      stateForWorkloads(snapshot, attribution, truncated),
		Groups:     groups, TotalProcesses: snapshot.Total, Truncated: truncated,
		Coverage: WorkloadCoverage{
			OwnershipKnown: known, OwnershipUnknown: len(snapshot.Processes) - known,
			Partial: snapshot.Partial || attribution.Partial, Reasons: reasons,
		},
		Warning: warning,
	}
}

func stateForWorkloads(snapshot ProcSnapshot, attribution Attribution, truncated bool) string {
	if snapshot.Partial || attribution.Partial || truncated {
		return "partial"
	}
	return "ok"
}

// CollectWorkloadsInput carries every injectable dependency.
type CollectWorkloadsInput struct {
	Now            time.Time
	PSOutput       string
	PanePIDs       map[string]int64
	PaneDead       map[string]bool
	ReadProc       func(int) (string, error)
	PaneContext    func(pane, incarnation string) *PaneContext
	Incarnation    string
	TmuxWarning    *string
	VerifyPanes    func() (LivePaneSnapshot, error)
	Monotonic      func() time.Duration
	IdentityReader *IdentityReader
}

// CollectWorkloads runs the snapshot, both identity passes, fresh pane
// verification and grouping.
func CollectWorkloads(input CollectWorkloadsInput) WorkloadsSection {
	snapshot := ParsePsWorkloads(input.PSOutput)
	monotonic := input.Monotonic
	if monotonic == nil {
		monotonic = func() time.Duration { return time.Duration(time.Now().UnixNano()) }
	}
	deadline := monotonic() + identityDeadline
	pids := OrderIdentityPids(snapshot, input.PanePIDs)
	reader := input.IdentityReader
	if reader == nil {
		reader = NewIdentityReader(input.ReadProc, monotonic, 2)
	}
	before := ReadIdentityPhase(pids, reader, deadline, monotonic)
	after := ReadIdentityPhase(pids, reader, deadline, monotonic)

	var live *LivePaneSnapshot
	warning := input.TmuxWarning
	if input.VerifyPanes != nil {
		snapshotLive, err := input.VerifyPanes()
		if err != nil {
			warning = strPtrValue("tmux-unavailable")
		} else {
			live = &snapshotLive
		}
	} else {
		live = &LivePaneSnapshot{
			PaneIDs: paneIDSet(input.PanePIDs), Incarnation: input.Incarnation,
			PanePIDs: input.PanePIDs, PaneDead: input.PaneDead,
		}
	}
	attribution := AttributeOwners(AttributeInput{
		Snapshot: snapshot, PanePIDs: input.PanePIDs, PaneIncarnation: input.Incarnation,
		Before: before, After: after, Live: live, PaneDead: input.PaneDead,
		PaneSnapshotKnown: warning == nil,
		Partial:           snapshot.Partial || warning != nil,
	})
	contexts := make(map[string]PaneContext)
	seenPanes := make(map[string]bool)
	for _, pane := range attribution.OwnerByPID {
		if seenPanes[pane] {
			continue
		}
		seenPanes[pane] = true
		if input.PaneContext == nil {
			continue
		}
		if context := input.PaneContext(pane, input.Incarnation); context != nil {
			contexts[pane] = *context
		}
	}
	return BuildWorkloadGroups(input.Now, snapshot, attribution, contexts, warning)
}

func paneIDSet(panePIDs map[string]int64) map[string]bool {
	out := make(map[string]bool, len(panePIDs))
	for pane := range panePIDs {
		out[pane] = true
	}
	return out
}

func strPtrValue(value string) *string { return &value }
