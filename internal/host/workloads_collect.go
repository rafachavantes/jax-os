package host

import (
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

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
