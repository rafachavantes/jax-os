package executions

import (
	"context"
	"sync"
	"time"
)

var WorkerWarnings = []string{
	"tmux-unavailable", "session-unknown", "manifest-unverified", "launcher-unverified",
	"observation-timeout", "observation-ambiguous", "timestamp-unknown",
}

type WorkerObservation struct {
	Status     string  `json:"status"`
	Warning    string  `json:"warning,omitempty"`
	LastGoodAt *string `json:"lastGoodAt,omitempty"`
	ObservedAt *string `json:"observedAt,omitempty"`
	Pid        *int    `json:"pid,omitempty"`
}

func InspectWorkers(ctx context.Context, targets []WorkerTarget, deps WorkerDeps) map[string]WorkerObservation {
	now := deps.Now
	if now == nil {
		now = time.Now
	}
	deps.Now = now
	shared := deps.Budget
	if shared == nil {
		shared = NewInspectionBudget(4, workerDeadlineMs*time.Millisecond, now)
	}
	workerTimeout := deps.WorkerTimeout
	if workerTimeout <= 0 {
		workerTimeout = workerDeadlineMs * time.Millisecond
	}
	if deps.PerReadTimeout <= 0 {
		deps.PerReadTimeout = 100 * time.Millisecond
	}
	budget := shared.Scope(workerTimeout)
	proc := deps.Proc
	if proc == nil {
		proc = defaultProcReader{}
	}
	deps.Proc = proc
	if deps.Realpath == nil {
		deps.Realpath = defaultRealpath
	}
	tmux := deps.Tmux
	if tmux == nil {
		tmux = DefaultTmuxSnapshot
	}
	maxRuns := deps.MaxRuns
	if maxRuns <= 0 {
		maxRuns = maxWorkerRuns
	}
	if deps.Cache == nil {
		deps.Cache = defaultLastGood
	}
	checked := targets
	if len(checked) > maxRuns {
		checked = checked[:maxRuns]
	}
	result := make(map[string]WorkerObservation, len(targets))
	if maxRuns < len(targets) {
		for _, target := range targets[maxRuns:] {
			result[WorkerKey(target)] = WorkerObservation{Status: "not-checked"}
		}
	}
	if len(checked) == 0 {
		return result
	}
	type tmuxSnapshot struct {
		raw string
		err error
	}
	snap, budgetErr := runBudgeted(budget, 500*time.Millisecond, func() (tmuxSnapshot, error) {
		raw, err := tmux(ctx)
		return tmuxSnapshot{raw: raw, err: err}, nil
	})
	panes := []PaneInfo{}
	if budgetErr != nil {
		for _, target := range checked {
			result[WorkerKey(target)] = WorkerObservation{Status: "unknown", Warning: "tmux-unavailable"}
		}
		return result
	}
	if snap.err != nil {
		message := snap.err.Error() + " " + snap.raw
		if !noServerWorkerRe.MatchString(message) && !noSocketWorkerRe.MatchString(message) {
			for _, target := range checked {
				result[WorkerKey(target)] = WorkerObservation{Status: "unknown", Warning: "tmux-unavailable"}
			}
			return result
		}
	} else {
		panes = ParsePaneSnapshot(snap.raw)
	}
	var wg sync.WaitGroup
	observations := make([]WorkerObservation, len(checked))
	for i := range checked {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()
			observations[index] = observeWorkerTarget(checked[index], panes, deps, budget)
		}(i)
	}
	wg.Wait()
	for i, target := range checked {
		result[WorkerKey(target)] = observations[i]
	}
	return result
}

func parseTimestamp(ts string) (int64, bool) {
	if ts == "" || len(ts) > 128 {
		return 0, false
	}
	for _, layout := range []string{time.RFC3339Nano, "2006-01-02T15:04:05", "2006-01-02"} {
		if parsed, err := time.Parse(layout, ts); err == nil {
			return parsed.UnixMilli(), true
		}
	}
	return 0, false
}
