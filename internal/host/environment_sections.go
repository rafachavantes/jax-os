package host

import (
	"context"
	"errors"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func (r *EnvironmentRuntime) GetResources(ctx context.Context) ResourcesSection {
	now := r.deps.Now()
	stage := "mount-facts"
	fail := func() ResourcesSection {
		r.obsMu.Lock()
		r.observedSections.resources = boolPtr(false)
		lastTmp := r.lastTmp
		lastTmpAt := r.lastTmpAt
		r.obsMu.Unlock()
		return ResourcesSection{
			ObservedAt: core.FormatTS(now), LastGoodAt: formatTimePtr(lastTmpAt),
			State: "unavailable", Stale: lastTmp != nil, Tmp: lastTmp, Warning: detail(stage),
		}
	}
	if r.deps.Realpath == nil || r.deps.ReadMountInfo == nil || r.deps.Statfs == nil {
		return fail()
	}
	path, err := r.deps.Realpath("/tmp")
	if err != nil {
		return fail()
	}
	mountsObs := r.mount.Observe(ctx, "mountinfo", 5*time.Second, 2*time.Second, func(ctx context.Context) (string, error) {
		return r.deps.ReadMountInfo()
	})
	if !mountsObs.OK {
		return fail()
	}
	mounts := ParseMountInfo(mountsObs.Value)
	if len(mounts) == 0 {
		return fail()
	}
	mount := SelectMount(mounts, path)
	if mount == nil {
		return fail()
	}
	stage = "statfs-failed"
	statsObs := r.statfs.Observe(ctx, "statfs", 5*time.Second, time.Second, func(ctx context.Context) (StatfsFacts, error) {
		return r.deps.Statfs(path)
	})
	if !statsObs.OK {
		return fail()
	}
	used, total, available, ok := CapacityFromStatfs(statsObs.Value)
	if !ok {
		return fail()
	}
	root := SelectMount(mounts, "/")
	tmp := &TmpCapacity{
		Path: path, MountPath: mount.MountPoint, FSType: mount.FSType, Tmpfs: mount.FSType == "tmpfs",
		SharedRoot: root != nil && root.MajorMinor == mount.MajorMinor,
		UsedGB:     used, TotalGB: total, AvailableGB: available,
	}
	observedTime := mountsObs.ObservedAt
	if statsObs.ObservedAt.After(observedTime) {
		observedTime = statsObs.ObservedAt
	}
	r.obsMu.Lock()
	r.lastTmp = tmp
	r.lastTmpAt = &observedTime
	r.observedSections.resources = boolPtr(true)
	r.obsMu.Unlock()
	return ResourcesSection{
		ObservedAt: core.FormatTS(observedTime), LastGoodAt: formatTimePtr(&observedTime),
		State: "ok", Stale: false, Tmp: tmp, Warning: nil,
	}
}

// GetPackages returns the shared package section.
func (r *EnvironmentRuntime) GetPackages(ctx context.Context) PackagesSection {
	if r.packages == nil {
		r.obsMu.Lock()
		r.observedSections.packages = boolPtr(false)
		r.obsMu.Unlock()
		return PackagesSection{
			ObservedAt: core.FormatTS(r.deps.Now()), LastGoodAt: nil, State: "unavailable",
			Candidates: []NormalizedPackageCandidate{}, Counts: nil, Truncated: false,
			Warnings: []PackageWarning{WarningPackageQueryFailed},
		}
	}
	observation := r.packages.Read(ctx)
	var section PackagesSection
	if r.packages.DebianToolsMissing() || observation == nil {
		section = r.packages.ToPackagesSection(r.deps.Now())
	} else {
		section = BuildPackageSection(observation)
	}
	r.obsMu.Lock()
	r.observedSections.packages = boolPtr(section.State != "unavailable")
	r.obsMu.Unlock()
	return section
}

// GetWorkloads observes panes, ps and both identity passes.
func (r *EnvironmentRuntime) GetWorkloads(ctx context.Context) WorkloadsSection {
	now := r.deps.Now()
	unavailable := func() WorkloadsSection {
		return WorkloadsSection{
			ObservedAt: core.FormatTS(now), State: "unavailable", Groups: []WorkloadGroup{},
			TotalProcesses: 0, Truncated: false,
			Coverage: WorkloadCoverage{Reasons: map[string]int{}, Partial: true},
		}
	}
	if r.deps.PS == nil || r.deps.ReadProc == nil {
		return unavailable()
	}
	panes := r.panes.Observe(ctx, "tmux", 5*time.Second, 5*time.Second, r.deps.ListPanes)
	var warning *string
	if !panes.OK {
		if panes.Cause == "rejected" {
			warning = detail("tmux-unavailable")
		} else {
			warning = detail("tmux-unverified")
		}
	}
	psObs := r.ps.Observe(ctx, "ps", 5*time.Second, 5*time.Second, r.deps.PS)
	if !psObs.OK {
		r.obsMu.Lock()
		r.observedSections.workloads = boolPtr(false)
		r.obsMu.Unlock()
		return unavailable()
	}
	panePIDs := make(map[string]int64)
	paneDead := make(map[string]bool)
	incarnation := ""
	if panes.OK {
		for index, pane := range panes.Value {
			panePIDs[pane.Pane] = pane.PanePID
			paneDead[pane.Pane] = pane.PaneDead
			if index == 0 {
				incarnation = pane.Incarnation
			}
		}
	}
	section := CollectWorkloads(CollectWorkloadsInput{
		Now: now, PSOutput: psObs.Value, PanePIDs: panePIDs, PaneDead: paneDead,
		ReadProc: r.deps.ReadProc, PaneContext: r.paneContext, Incarnation: incarnation,
		TmuxWarning: warning,
		VerifyPanes: func() (LivePaneSnapshot, error) {
			if r.deps.ListPanes == nil {
				return LivePaneSnapshot{}, errors.New("tmux unavailable")
			}
			panes, err := r.deps.ListPanes(context.Background())
			if err != nil {
				return LivePaneSnapshot{}, err
			}
			return SnapshotFromLivePanes(panes), nil
		},
		Monotonic: r.deps.Monotonic, IdentityReader: r.identity,
	})
	r.obsMu.Lock()
	r.observedSections.workloads = boolPtr(section.State != "unavailable")
	r.obsMu.Unlock()
	return section
}

func (r *EnvironmentRuntime) paneContext(pane, incarnation string) *PaneContext {
	if r.deps.PaneContextDB == nil || incarnation == "" {
		return nil
	}
	key := pane + ":" + incarnation
	observed := r.paneCtx.Observe(context.Background(), "pane-context:"+key, 5*time.Second, 200*time.Millisecond,
		func(ctx context.Context) (*LastKnownPaneContext, error) {
			return r.deps.PaneContextDB(ctx, key)
		})
	if !observed.OK || observed.Value == nil {
		return nil
	}
	return &PaneContext{Project: observed.Value.Project, Session: observed.Value.Session, ObservedAt: observed.Value.ObservedAt}
}
