package httpapi

import (
	"context"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sync/atomic"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/files"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

type hubLiveSources struct {
	panes            []host.LivePane
	tmuxOK           bool
	codex            *core.CodexSnapshot
	codexAbsent      bool
	observations     []core.CodexTerminalObservation
	terminalBindings map[string]core.CodexTerminalBinding
	departedCodex    map[string]bool
}

func (s *Server) codexEnabled() bool {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	return err == nil && settings.Integrations.Agents.Codex
}

func (s *Server) codexCliPresent() bool {
	pathEnv := os.Getenv("PATH")
	return core.IsCliPresent("codex", pathEnv, s.opts.UserHome)
}

func (s *Server) collectHubLive(ctx context.Context) (hubLiveSources, error) {
	panes := []host.LivePane{}
	tmuxOK := true
	if s.opts.WorkflowTmuxPanes != nil {
		result, err := s.opts.WorkflowTmuxPanes(ctx)
		if err != nil {
			tmuxOK = false
		} else {
			panes = result
		}
	} else {
		result, err := host.ListLivePanes(ctx, s.hostRunner)
		if err != nil {
			tmuxOK = false
		} else {
			panes = result
		}
	}
	enabled := s.codexEnabled()
	if s.opts.WorkflowCodexEnabled != nil {
		enabled = s.opts.WorkflowCodexEnabled()
	}
	present := s.codexCliPresent()
	if s.opts.WorkflowCodexPresent != nil {
		present = s.opts.WorkflowCodexPresent()
	}
	codexAbsent := !enabled || !present
	var codex *core.CodexSnapshot
	if !codexAbsent {
		if s.opts.WorkflowCodexSnapshot != nil {
			snapshot, err := s.opts.WorkflowCodexSnapshot(ctx)
			if err == nil {
				codex = snapshot
			}
		} else {
			snapshot, err := workflow.CollectCodexSnapshot(ctx, workflow.CodexSnapshotOptions{
				CodexHome: s.opts.CodexHome, OwnerCache: s.codexOwnerCache, Runner: s.hostRunner, Now: s.opts.Now,
			})
			if err == nil {
				codex = snapshot
			}
		}
	}
	// A caller that went away makes the probes above fail; that is not a
	// degraded source and must not be cached or shared as one.
	if err := ctx.Err(); err != nil {
		return hubLiveSources{}, err
	}
	observations := codexTerminalObservations(panes)
	bindings := workflow.CodexTerminalBindings(codex, observations)
	departed := s.codexPresence.Observe(codex, observations, tmuxOK, bindings)
	return hubLiveSources{
		panes: panes, tmuxOK: tmuxOK, codex: codex, codexAbsent: codexAbsent,
		observations: observations, terminalBindings: bindings, departedCodex: departed,
	}, nil
}

func codexTerminalObservations(panes []host.LivePane) []core.CodexTerminalObservation {
	observations := make([]core.CodexTerminalObservation, 0, len(panes))
	for _, pane := range panes {
		eligible := pane.SessionName != "" && len(pane.SessionName) <= 256 &&
			!hasControlRunes(pane.SessionName) && pane.PaneTitle != "" &&
			!hasControlRunes(pane.PaneTitle) && len(pane.PaneTitle) <= 1024 &&
			core.PaneRe.MatchString(pane.Pane)
		observations = append(observations, core.CodexTerminalObservation{
			Pane: pane.Pane, TmuxIncarnation: pane.Incarnation, Session: pane.SessionName,
			Command: pane.CurrentCommand, Title: pane.PaneTitle, Dead: pane.PaneDead, Eligible: eligible,
		})
	}
	return observations
}

func hasControlRunes(value string) bool {
	for _, r := range value {
		if r <= 0x1f || r == 0x7f {
			return true
		}
	}
	return false
}

func (s *Server) hubRelToRepos(scan host.ProjectScan) db.RelToRepos {
	counts := make(map[string]int)
	for _, project := range scan.Projects {
		counts[project.Dir]++
	}
	byDir := make(map[string]host.Project)
	for _, project := range scan.Projects {
		byDir[project.Dir] = project
	}
	return func(project, target string) *string {
		if scan.ReposRoot == "" || counts[project] != 1 {
			return nil
		}
		found, ok := byDir[project]
		if !ok {
			return nil
		}
		dir := found.Dir
		if found.Path != "" {
			dir = found.Path
		}
		root := filepath.Join(scan.ReposRoot, dir)
		absolute := target
		if !filepath.IsAbs(absolute) {
			absolute = filepath.Join(root, target)
		}
		rel, ok := files.RelativeWithin(root, absolute)
		if !ok {
			return nil
		}
		value := filepath.ToSlash(rel)
		return &value
	}
}

func (s *Server) childLogTail(reposRoot string) db.ChildLogTailFn {
	return func(repo, runID string) *string {
		path := workflow.ChildLogPath(reposRoot, repo, runID)
		if path == nil {
			return nil
		}
		tail := workflow.ReadChildLogTail(*path)
		if tail == nil {
			return nil
		}
		return workflow.LastStreamTextLine(core.RedactSecrets(*tail))
	}
}

// All polling clients share one hub projection for 2 s and overlapping
// requests join the running compute; each cold compute reads maintained state
// and batched evidence from one SQLite snapshot.
func (s *Server) handleMissionHubGet(w http.ResponseWriter, r *http.Request) {
	data, err := s.hubDataCache.GetOrCompute(r.Context(), "hub", s.computeHubData)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, data)
}

func (s *Server) hubClock() time.Time {
	if s.hubNow != nil {
		return s.hubNow()
	}
	return time.Now()
}

func (s *Server) logSlowHub(format string, args ...any) {
	if s.hubLogf != nil {
		s.hubLogf(format, args...)
		return
	}
	log.Printf(format, args...)
}

func (s *Server) computeHubData(ctx context.Context) (db.HubEnvelopeData, error) {
	started := s.hubClock()
	var queries atomic.Int64
	defer func() {
		elapsed := s.hubClock().Sub(started)
		if elapsed > time.Second {
			s.logSlowHub("slow_hub duration_ms=%d queries=%d", elapsed.Milliseconds(), queries.Load())
		}
	}()
	scan, root, err := s.scanProjects(ctx)
	if err != nil {
		return db.HubEnvelopeData{}, err
	}
	live, err := s.hubLiveCache.GetOrCompute(ctx, "hub", s.collectHubLive)
	if err != nil {
		return db.HubEnvelopeData{}, err
	}
	statusMtimes := make(map[string]string, len(scan.Projects))
	for _, project := range scan.Projects {
		statusMtimes[project.Dir] = project.StatusMtime
	}
	liveSnapshot := db.LiveSnapshot{
		PaneIDs:        make(map[string]struct{}, len(live.panes)),
		PaneCommands:   make(map[string]string, len(live.panes)),
		PaneDead:       make(map[string]bool, len(live.panes)),
		CodexTerminals: live.observations,
		DepartedCodex:  live.departedCodex,
		AgyStatuses:    s.liveAgyStatuses(live.tmuxOK, live.panes),
	}
	var incarnation *string
	for _, pane := range live.panes {
		liveSnapshot.PaneIDs[pane.Pane] = struct{}{}
		if pane.CurrentCommand != "" {
			liveSnapshot.PaneCommands[pane.Pane] = pane.CurrentCommand
		}
		liveSnapshot.PaneDead[pane.Pane] = pane.PaneDead
		if incarnation == nil {
			value := pane.Incarnation
			incarnation = &value
		}
	}
	liveSnapshot.Incarnation = incarnation
	reader := s.opts.DB.Reader().WithQueryObserver(func() { queries.Add(1) })
	return db.GetHubData(
		ctx, reader, liveSnapshot, statusMtimes, live.codex,
		s.opts.Now().UnixMilli(), live.tmuxOK, s.childLogTail(root), s.hubRelToRepos(scan),
		live.codexAbsent, s.sessionNames(ctx), live.terminalBindings,
		func(session string, eventID int64) bool {
			return workflow.IsAnswerWatcherAlive(s.opts.JaxosHome, session, eventID, s.opts.Now())
		},
	)
}
