package executions

import (
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

type procIdentity struct {
	Pid        int
	StartTicks string
}

func readStable(proc ProcReader, pid int) *procIdentity {
	text, ok := proc.Stat(pid)
	if !ok {
		return nil
	}
	parsed := ParseProcStat(text)
	if parsed == nil || parsed.Pid != pid {
		return nil
	}
	return &procIdentity{Pid: pid, StartTicks: parsed.StartTicks}
}

func readStableBudgeted(proc ProcReader, pid int, budget BudgetLike, timeout time.Duration) (*procIdentity, error) {
	return runBudgeted(budget, timeout, func() (*procIdentity, error) {
		return readStable(proc, pid), nil
	})
}

func readCmdlineBudgeted(proc ProcReader, pid int, budget BudgetLike, timeout time.Duration) ([]string, bool, error) {
	type res struct {
		argv []string
		ok   bool
	}
	out, err := runBudgeted(budget, timeout, func() (res, error) {
		argv, ok := proc.Cmdline(pid)
		return res{argv: argv, ok: ok}, nil
	})
	return out.argv, out.ok, err
}

func readChildrenBudgeted(proc ProcReader, pid int, budget BudgetLike, timeout time.Duration) ([]int, bool, error) {
	type res struct {
		children []int
		ok       bool
	}
	out, err := runBudgeted(budget, timeout, func() (res, error) {
		children, ok := proc.Children(pid)
		return res{children: children, ok: ok}, nil
	})
	return out.children, out.ok, err
}

func readStringOpBudgeted(op func(int) (string, bool), pid int, budget BudgetLike, timeout time.Duration) (string, bool, error) {
	type res struct {
		value string
		ok    bool
	}
	out, err := runBudgeted(budget, timeout, func() (res, error) {
		value, ok := op(pid)
		return res{value: value, ok: ok}, nil
	})
	return out.value, out.ok, err
}

var shellNames = map[string]bool{
	"sh": true, "bash": true, "dash": true, "zsh": true, "fish": true,
	"ksh": true, "ash": true, "busybox": true,
}

func collectCandidates(proc ProcReader, rootPid int, budget BudgetLike, timeout time.Duration) ([]int, bool, error) {
	rootStat, err := readStableBudgeted(proc, rootPid, budget, timeout)
	if err != nil {
		return nil, false, err
	}
	if rootStat == nil {
		return nil, true, nil
	}
	rootArgv, ok, err := readCmdlineBudgeted(proc, rootPid, budget, timeout)
	if err != nil {
		return nil, false, err
	}
	rootIsShell := ok && len(rootArgv) > 0 && shellNames[strings.ToLower(filepath.Base(rootArgv[0]))]
	if !rootIsShell {
		return []int{rootPid}, true, nil
	}
	out := []int{rootPid}
	level := []int{rootPid}
	for depth := 1; depth <= maxDepth && len(out) < maxCandidates; depth++ {
		next := make([]int, 0)
		for _, pid := range level {
			children, ok, err := readChildrenBudgeted(proc, pid, budget, timeout)
			if err != nil {
				return nil, false, err
			}
			if !ok {
				continue
			}
			for _, child := range children {
				if len(out) >= maxCandidates {
					break
				}
				out = append(out, child)
				childArgv, ok, err := readCmdlineBudgeted(proc, child, budget, timeout)
				if err != nil {
					return nil, false, err
				}
				if ok && len(childArgv) > 0 && shellNames[strings.ToLower(filepath.Base(childArgv[0]))] {
					next = append(next, child)
				}
			}
		}
		level = next
	}
	return out, true, nil
}

func canonicalOrNullBudgeted(canonicalize func(string) (string, error), path string, budget BudgetLike, timeout time.Duration) (string, bool, error) {
	if path == "" {
		return "", false, nil
	}
	type res struct {
		value string
		ok    bool
	}
	out, err := runBudgeted(budget, timeout, func() (res, error) {
		value, err := canonicalize(path)
		if err != nil {
			return res{}, nil
		}
		return res{value: value, ok: true}, nil
	})
	return out.value, out.ok, err
}

var pythonRe = regexp.MustCompile(`^python[0-9]*(?:\.[0-9]+)?$`)

func isPythonInterpreter(path string) bool {
	return pythonRe.MatchString(filepath.Base(path))
}

type wrapperIdentity struct {
	manifestCanonical string
	repoCanonical     string
	launcherCanonical string
}

func matchWrapper(
	pid int,
	identity wrapperIdentity,
	proc ProcReader,
	canonicalize func(string) (string, error),
	budget BudgetLike,
	timeout time.Duration,
) (*procIdentity, error) {
	before, err := readStableBudgeted(proc, pid, budget, timeout)
	if err != nil || before == nil {
		return nil, err
	}
	argv, ok, err := readCmdlineBudgeted(proc, pid, budget, timeout)
	if err != nil || !ok || len(argv) != 4 || argv[2] != "--run-worker" {
		return nil, err
	}
	if filepath.Base(argv[1]) != "jaxflow.py" || filepath.Base(filepath.Dir(argv[1])) != "scripts" {
		return nil, nil
	}
	if !isPythonInterpreter(argv[0]) {
		return nil, nil
	}
	scriptCanonical, ok, err := canonicalOrNullBudgeted(canonicalize, argv[1], budget, timeout)
	if err != nil || !ok || scriptCanonical != identity.launcherCanonical {
		return nil, err
	}
	manifestCanonical, ok, err := canonicalOrNullBudgeted(canonicalize, argv[3], budget, timeout)
	if err != nil || !ok || manifestCanonical != identity.manifestCanonical {
		return nil, err
	}
	exe, ok, err := readStringOpBudgeted(proc.Exe, pid, budget, timeout)
	if err != nil || !ok {
		return nil, err
	}
	exeCanonical, ok, err := canonicalOrNullBudgeted(canonicalize, exe, budget, timeout)
	if err != nil || !ok {
		return nil, err
	}
	interpreterCanonical, ok, err := canonicalOrNullBudgeted(canonicalize, argv[0], budget, timeout)
	if err != nil || !ok || exeCanonical != interpreterCanonical {
		return nil, err
	}
	cwd, ok, err := readStringOpBudgeted(proc.Cwd, pid, budget, timeout)
	if err != nil || !ok {
		return nil, err
	}
	cwdCanonical, ok, err := canonicalOrNullBudgeted(canonicalize, cwd, budget, timeout)
	if err != nil || !ok || cwdCanonical != identity.repoCanonical {
		return nil, err
	}
	after, err := readStableBudgeted(proc, pid, budget, timeout)
	if err != nil || after == nil || after.StartTicks != before.StartTicks {
		return nil, err
	}
	return before, nil
}

func timeoutObservation(store map[string]lastGoodEntry, key string, nowMs int64) WorkerObservation {
	if previous := priorObservation(store, key, nowMs); previous != nil {
		value := previous.ObservedAt
		return WorkerObservation{Status: "unknown", Warning: "observation-timeout", LastGoodAt: &value}
	}
	return WorkerObservation{Status: "unknown", Warning: "observation-timeout"}
}

func observeWorkerTarget(target WorkerTarget, panes []PaneInfo, deps WorkerDeps, budget BudgetLike) WorkerObservation {
	nowMs := deps.Now().UnixMilli()
	store := deps.Cache
	if store == nil {
		store = defaultLastGood
	}
	perReadTimeout := deps.PerReadTimeout
	if perReadTimeout <= 0 {
		perReadTimeout = 100 * time.Millisecond
	}
	key := WorkerKey(target)
	if target.Session == nil {
		return WorkerObservation{Status: "unknown", Warning: "session-unknown"}
	}
	if target.ManifestPath == nil || target.Repo == nil {
		return WorkerObservation{Status: "unknown", Warning: "manifest-unverified"}
	}
	canonicalize := deps.Realpath
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	manifestCanonical, manifestOK, err := canonicalOrNullBudgeted(canonicalize, *target.ManifestPath, budget, perReadTimeout)
	if err != nil {
		return timeoutObservation(store, key, nowMs)
	}
	repoCanonical, repoOK, err := canonicalOrNullBudgeted(canonicalize, *target.Repo, budget, perReadTimeout)
	if err != nil {
		return timeoutObservation(store, key, nowMs)
	}
	launcherCanonical, launcherOK, err := canonicalOrNullBudgeted(canonicalize, deps.LauncherPath, budget, perReadTimeout)
	if err != nil {
		return timeoutObservation(store, key, nowMs)
	}
	if !launcherOK {
		return WorkerObservation{Status: "unknown", Warning: "launcher-unverified"}
	}
	if !manifestOK || !repoOK {
		return WorkerObservation{Status: "unknown", Warning: "manifest-unverified"}
	}
	sessionPanes := make([]PaneInfo, 0)
	for _, pane := range panes {
		if pane.Session == *target.Session {
			sessionPanes = append(sessionPanes, pane)
		}
	}
	if len(sessionPanes) == 0 {
		if previous := priorObservation(store, key, nowMs); previous != nil {
			value := previous.ObservedAt
			return WorkerObservation{Status: "no-worker-observed", LastGoodAt: &value}
		}
		if target.StartTs == nil {
			return WorkerObservation{Status: "unknown", Warning: "timestamp-unknown"}
		}
		started, ok := parseTimestamp(*target.StartTs)
		if !ok {
			return WorkerObservation{Status: "unknown", Warning: "timestamp-unknown"}
		}
		if started >= nowMs-60_000 {
			return WorkerObservation{Status: "awaiting-confirmation"}
		}
		return WorkerObservation{Status: "no-worker-observed"}
	}
	if len(sessionPanes) > 1 {
		return WorkerObservation{Status: "unknown", Warning: "observation-ambiguous"}
	}
	pids, ok, err := collectCandidates(deps.Proc, sessionPanes[0].PanePID, budget, perReadTimeout)
	if err != nil || !ok || len(pids) == 0 {
		return timeoutObservation(store, key, nowMs)
	}
	identity := wrapperIdentity{manifestCanonical: manifestCanonical, repoCanonical: repoCanonical, launcherCanonical: launcherCanonical}
	matches := make([]*procIdentity, 0)
	for _, pid := range pids {
		if budget.Expired() {
			return timeoutObservation(store, key, nowMs)
		}
		result, err := matchWrapper(pid, identity, deps.Proc, canonicalize, budget, perReadTimeout)
		if err != nil {
			return timeoutObservation(store, key, nowMs)
		}
		if result != nil {
			matches = append(matches, result)
		}
	}
	if len(matches) > 1 {
		return WorkerObservation{Status: "unknown", Warning: "observation-ambiguous"}
	}
	if len(matches) == 1 {
		observedAt := time.UnixMilli(nowMs).UTC().Format("2006-01-02T15:04:05.000Z")
		rememberObservation(store, key, nowMs, observedAt)
		pid := matches[0].Pid
		return WorkerObservation{Status: "observed", Pid: &pid, ObservedAt: &observedAt}
	}
	if previous := priorObservation(store, key, nowMs); previous != nil {
		value := previous.ObservedAt
		return WorkerObservation{Status: "no-worker-observed", LastGoodAt: &value}
	}
	if target.StartTs == nil {
		return WorkerObservation{Status: "unknown", Warning: "timestamp-unknown"}
	}
	started, ok := parseTimestamp(*target.StartTs)
	if !ok {
		return WorkerObservation{Status: "unknown", Warning: "timestamp-unknown"}
	}
	if started >= nowMs-60_000 {
		return WorkerObservation{Status: "awaiting-confirmation"}
	}
	return WorkerObservation{Status: "no-worker-observed"}
}

// InspectWorkers observes the fixed jaxflow worker launcher for at most 12 open
// displayed runs.
