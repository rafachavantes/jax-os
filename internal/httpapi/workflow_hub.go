package httpapi

import (
	"context"
	"net/http"
	"os"
	"path/filepath"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/files"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

type hubLiveSources struct {
	panes       []host.LivePane
	tmuxOK      bool
	codex       *core.CodexSnapshot
	codexAbsent bool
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
	return hubLiveSources{panes: panes, tmuxOK: tmuxOK, codex: codex, codexAbsent: codexAbsent}, nil
}

func codexTerminalObservations(panes []host.LivePane) []core.CodexTerminalObservation {
	observations := make([]core.CodexTerminalObservation, 0, len(panes))
	for _, pane := range panes {
		eligible := pane.SessionName != "" && len(pane.SessionName) <= 256 &&
			!hasControlRunes(pane.SessionName, 0x1f) && pane.PaneTitle != "" &&
			!hasControlRunes(pane.PaneTitle, 0x7f) && len(pane.PaneTitle) <= 1024 &&
			core.PaneRe.MatchString(pane.Pane)
		observations = append(observations, core.CodexTerminalObservation{
			Pane: pane.Pane, TmuxIncarnation: pane.Incarnation, Session: pane.SessionName,
			Command: pane.CurrentCommand, Title: pane.PaneTitle, Dead: pane.PaneDead, Eligible: eligible,
		})
	}
	return observations
}

func hasControlRunes(value string, max rune) bool {
	for _, r := range value {
		if r <= max {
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

func (s *Server) handleMissionHubGet(w http.ResponseWriter, r *http.Request) {
	scan, root, err := s.scanProjects(r.Context())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	live, err := s.hubLiveCache.GetOrCompute(r.Context(), "hub", s.collectHubLive)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	statusMtimes := make(map[string]string, len(scan.Projects))
	for _, project := range scan.Projects {
		statusMtimes[project.Dir] = project.StatusMtime
	}
	terminals := workflow.CodexTerminalBindings(live.codex, codexTerminalObservations(live.panes))
	liveSnapshot := db.LiveSnapshot{
		PaneIDs:        make(map[string]struct{}, len(live.panes)),
		PaneCommands:   make(map[string]string, len(live.panes)),
		PaneDead:       make(map[string]bool, len(live.panes)),
		CodexTerminals: codexTerminalObservations(live.panes),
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
	data, err := db.GetHubData(
		r.Context(), s.opts.DB.Reader(), liveSnapshot, statusMtimes, live.codex,
		s.opts.Now().UnixMilli(), live.tmuxOK, s.childLogTail(root), s.hubRelToRepos(scan),
		live.codexAbsent, s.sessionNames(r.Context()), terminals,
		func(session string, eventID int64) bool {
			return workflow.IsAnswerWatcherAlive(s.opts.JaxosHome, session, eventID, s.opts.Now())
		},
	)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, data)
}
