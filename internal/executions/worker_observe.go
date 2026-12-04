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

var shellNames = map[string]bool{
	"sh": true, "bash": true, "dash": true, "zsh": true, "fish": true,
	"ksh": true, "ash": true, "busybox": true,
}

func collectCandidates(proc ProcReader, rootPid int) ([]int, bool) {
	rootStat := readStable(proc, rootPid)
	if rootStat == nil {
		return nil, true
	}
	rootArgv, ok := proc.Cmdline(rootPid)
	rootIsShell := ok && len(rootArgv) > 0 && shellNames[strings.ToLower(filepath.Base(rootArgv[0]))]
	if !rootIsShell {
		return []int{rootPid}, true
	}
	out := []int{rootPid}
	level := []int{rootPid}
	for depth := 1; depth <= maxDepth && len(out) < maxCandidates; depth++ {
		next := make([]int, 0)
		for _, pid := range level {
			children, ok := proc.Children(pid)
			if !ok {
				continue
			}
			for _, child := range children {
				if len(out) >= maxCandidates {
					break
				}
				out = append(out, child)
				childArgv, ok := proc.Cmdline(child)
				if ok && len(childArgv) > 0 && shellNames[strings.ToLower(filepath.Base(childArgv[0]))] {
					next = append(next, child)
				}
			}
		}
		level = next
	}
	return out, true
}

func canonicalOrNull(canonicalize func(string) (string, error), path string) (string, bool) {
	if path == "" {
		return "", false
	}
	value, err := canonicalize(path)
	if err != nil {
		return "", false
	}
	return value, true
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
) *procIdentity {
	before := readStable(proc, pid)
	if before == nil {
		return nil
	}
	argv, ok := proc.Cmdline(pid)
	if !ok || len(argv) != 4 || argv[2] != "--run-worker" {
		return nil
	}
	if filepath.Base(argv[1]) != "jaxflow.py" || filepath.Base(filepath.Dir(argv[1])) != "scripts" {
		return nil
	}
	if !isPythonInterpreter(argv[0]) {
		return nil
	}
	scriptCanonical, ok := canonicalOrNull(canonicalize, argv[1])
	if !ok || scriptCanonical != identity.launcherCanonical {
		return nil
	}
	manifestCanonical, ok := canonicalOrNull(canonicalize, argv[3])
	if !ok || manifestCanonical != identity.manifestCanonical {
		return nil
	}
	exe, ok := proc.Exe(pid)
	if !ok {
		return nil
	}
	exeCanonical, ok := canonicalOrNull(canonicalize, exe)
	if !ok {
		return nil
	}
	interpreterCanonical, ok := canonicalOrNull(canonicalize, argv[0])
	if !ok || exeCanonical != interpreterCanonical {
		return nil
	}
	cwd, ok := proc.Cwd(pid)
	if !ok {
		return nil
	}
	cwdCanonical, ok := canonicalOrNull(canonicalize, cwd)
	if !ok || cwdCanonical != identity.repoCanonical {
		return nil
	}
	after := readStable(proc, pid)
	if after == nil || after.StartTicks != before.StartTicks {
		return nil
	}
	return before
}

func observeWorkerTarget(target WorkerTarget, panes []PaneInfo, deps WorkerDeps, budget BudgetLike) WorkerObservation {
	nowMs := deps.Now().UnixMilli()
	store := deps.Cache
	if store == nil {
		store = defaultLastGood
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
	manifestCanonical, manifestOK := canonicalOrNull(canonicalize, *target.ManifestPath)
	repoCanonical, repoOK := canonicalOrNull(canonicalize, *target.Repo)
	launcherCanonical, launcherOK := canonicalOrNull(canonicalize, deps.LauncherPath)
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
	pids, ok := collectCandidates(deps.Proc, sessionPanes[0].PanePID)
	if !ok || len(pids) == 0 {
		return WorkerObservation{Status: "unknown", Warning: "observation-timeout"}
	}
	identity := wrapperIdentity{manifestCanonical: manifestCanonical, repoCanonical: repoCanonical, launcherCanonical: launcherCanonical}
	matches := make([]*procIdentity, 0)
	for _, pid := range pids {
		if budget.Expired() {
			if previous := priorObservation(store, key, nowMs); previous != nil {
				value := previous.ObservedAt
				return WorkerObservation{Status: "unknown", Warning: "observation-timeout", LastGoodAt: &value}
			}
			return WorkerObservation{Status: "unknown", Warning: "observation-timeout"}
		}
		result := matchWrapper(pid, identity, deps.Proc, canonicalize)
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
