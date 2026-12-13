package httpapi

import (
	"context"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

// reposRoot reads settings fresh per request and falls back to
// <userHome>/repos when settings are unreadable or malformed.
func (s *Server) reposRoot() string {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	if err != nil {
		return filepath.Join(s.opts.UserHome, "repos")
	}
	return settings.ReposRoot
}

func (s *Server) scanProjects(ctx context.Context) (host.ProjectScan, string, error) {
	root := s.reposRoot()
	scan, err := s.projectsCache.GetOrCompute(ctx, root, func(context.Context) (host.ProjectScan, error) {
		return host.ScanProjects(root)
	})
	return scan, root, err
}

func (s *Server) handleMissionProjects(w http.ResponseWriter, r *http.Request) {
	scan, _, err := s.scanProjects(r.Context())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, scan)
}

func (s *Server) handleMissionAgents(w http.ResponseWriter, r *http.Request) {
	scan, _, err := s.scanProjects(r.Context())
	projects := scan.Projects
	if err != nil {
		projects = []host.Project{}
	}
	agents, err := host.GetAgents(r.Context(), s.hostRunner, projects)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, agents)
}

func (s *Server) handleMissionActivity(w http.ResponseWriter, r *http.Request) {
	scan, root, err := s.scanProjects(r.Context())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	commits, err := host.GetActivity(r.Context(), s.hostRunner, root, scan.Projects)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, commits)
}

func (s *Server) handleMissionAlerts(w http.ResponseWriter, r *http.Request) {
	readLoadAvg := func() (string, error) {
		raw, err := os.ReadFile("/proc/loadavg")
		if err != nil {
			return "", err
		}
		return string(raw), nil
	}
	alerts := host.GetAlerts(r.Context(), s.hostRunner, s.pkgObserver, s.opts.Cores(), readLoadAvg)
	writeOK(w, alerts)
}

// projectSetFingerprint is a deterministic key for the scanned project set, so
// caches keyed by reposRoot also miss immediately when a project is added,
// removed, or moved under an unchanged root.
func projectSetFingerprint(projects []host.Project) string {
	if len(projects) == 0 {
		return ""
	}
	pairs := make([]string, len(projects))
	for i, p := range projects {
		pairs[i] = p.Dir + "\x00" + p.Path
	}
	sort.Strings(pairs)
	return strings.Join(pairs, "\x00")
}

func (s *Server) handleMissionWorktrees(w http.ResponseWriter, r *http.Request) {
	scan, root, err := s.scanProjects(r.Context())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	cacheKey := root + "\x00" + projectSetFingerprint(scan.Projects)
	results, err := s.worktreesCache.GetOrCompute(r.Context(), cacheKey, func(ctx context.Context) (map[string]host.WorktreeResult, error) {
		ledgerFn := func(project string) ([]host.WorktreeLedgerRow, error) {
			rows, err := db.QueryWorktreeLedgerRows(ctx, s.opts.DB.Reader(), project)
			if err != nil {
				return nil, err
			}
			out := make([]host.WorktreeLedgerRow, 0, len(rows))
			for _, row := range rows {
				out = append(out, host.WorktreeLedgerRow{
					ID: row.ID, RunID: row.RunID, StartedPayload: row.StartedPayload,
					StartedAt: row.StartedAt, FinishedPayload: row.FinishedPayload, FinishedAt: row.FinishedAt,
				})
			}
			return out, nil
		}
		sessionsFn := func(project string) (map[string]*string, error) {
			return db.QueryBuildRunSessions(ctx, s.opts.DB.Reader(), project)
		}
		res, err := host.CollectWorktrees(ctx, s.hostRunner, root, scan.Projects, ledgerFn, sessionsFn, s.opts.Now())
		if err != nil {
			return nil, err
		}
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return res, nil
	})
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, results)
}
