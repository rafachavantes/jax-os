package host

import (
	"sort"
	"sync"
	"time"
)

const (
	maxAncestors            = 64
	maxPhaseReads           = 1024
	readConcurrency         = 8
	identityReadTimeout     = 2 * time.Second
	identityDeadline        = 5 * time.Second
	maxOriginalIdentityRead = 8
)

type pendingRead struct {
	done      chan struct{}
	startedAt time.Duration
	stat      *ProcStat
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
	entry, budget := r.admit(pid, deadline)
	if budget {
		return nil, true
	}
	return waitPending(entry, r.deadlineFor(entry, deadline), r.now)
}

func (r *IdentityReader) admit(pid int, deadline time.Duration) (*pendingRead, bool) {
	if r.concurrency == 0 || r.now() >= deadline {
		return nil, true
	}
	r.mu.Lock()
	if entry := r.pending[pid]; entry != nil {
		r.mu.Unlock()
		return entry, false
	}
	r.mu.Unlock()
	if !r.acquire(deadline) {
		return nil, true
	}
	entry := &pendingRead{done: make(chan struct{}), startedAt: r.now()}
	r.mu.Lock()
	if existing := r.pending[pid]; existing != nil {
		// Another goroutine won the race; join it instead of starting a second read.
		r.mu.Unlock()
		<-r.sem
		return existing, false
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
	return entry, false
}

func (r *IdentityReader) deadlineFor(entry *pendingRead, deadline time.Duration) time.Duration {
	perReadDeadline := entry.startedAt + r.perRead
	if perReadDeadline < deadline {
		return perReadDeadline
	}
	return deadline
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
	return acquireSlot(r.sem, deadline, r.now)
}

func acquireSlot(sem chan struct{}, deadline time.Duration, now func() time.Duration) bool {
	select {
	case sem <- struct{}{}:
		return true
	default:
	}
	remaining := deadline - now()
	if remaining <= 0 {
		return false
	}
	timer := time.NewTimer(remaining)
	defer timer.Stop()
	select {
	case sem <- struct{}{}:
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

// ReadIdentityPhase reads every ordered PID through the shared reader while
// preserving slice priority during both phase and reader slot admission.
func ReadIdentityPhase(pids []int, reader *IdentityReader, deadline time.Duration, now func() time.Duration) IdentityPhase {
	phase := IdentityPhase{Stats: make(map[int]*ProcStat), Attempted: make(map[int]bool)}
	if reader == nil || len(pids) == 0 {
		return phase
	}
	concurrency := readConcurrency
	if reader.concurrency > 0 && reader.concurrency < concurrency {
		concurrency = reader.concurrency
	}
	var mu sync.Mutex
	sem := make(chan struct{}, concurrency)
	var wg sync.WaitGroup
	for _, pid := range pids {
		if now() >= deadline {
			mu.Lock()
			phase.DeadlineHit = true
			mu.Unlock()
			break
		}
		if !acquireSlot(sem, deadline, now) {
			mu.Lock()
			phase.DeadlineHit = true
			mu.Unlock()
			break
		}
		entry, budget := reader.admit(pid, deadline)
		if budget {
			<-sem
			if now() >= deadline {
				mu.Lock()
				phase.DeadlineHit = true
				mu.Unlock()
				break
			}
			continue
		}
		wg.Add(1)
		go func(pid int, entry *pendingRead) {
			defer wg.Done()
			defer func() { <-sem }()
			stat, waitBudget := waitPending(entry, reader.deadlineFor(entry, deadline), reader.now)
			mu.Lock()
			defer mu.Unlock()
			if waitBudget {
				return
			}
			phase.Attempted[pid] = true
			if stat != nil && stat.PID == pid {
				phase.Stats[pid] = stat
			}
		}(pid, entry)
	}
	wg.Wait()
	return phase
}
