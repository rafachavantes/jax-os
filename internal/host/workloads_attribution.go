package host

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
			input.PaneDead[pane] || live.PaneDead[pane] ||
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
