package httpapi

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

const (
	mountInfoCap         = 256 * 1024
	environmentDBTimeout = 200 * time.Millisecond
)

func fetchBounded(path string, cap int64) (string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() {
		return "", errors.New("not a regular file")
	}
	if info.Size() > cap {
		return "", errors.New("file too large")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	if int64(len(data)) > cap {
		return "", errors.New("file too large")
	}
	return string(data), nil
}

// probeLoopbackHTTP is the default ttyd GET probe: loopback-only, no
// redirects, a 16 KiB body cap and a 2s timeout.
func probeLoopbackHTTP(ctx context.Context, rawURL string) bool {
	base, ok := host.LoopbackBase(rawURL)
	if !ok {
		return false
	}
	client := &http.Client{
		Timeout: 2 * time.Second,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base, nil)
	if err != nil {
		return false
	}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	defer func() { _ = resp.Body.Close() }()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 16*1024))
	return resp.StatusCode >= 200 && resp.StatusCode < 300
}

func (s *Server) environmentDBCallbacks(
	checkHealth func(context.Context, *db.DbReader) (int, error),
	latestMetric func(context.Context, *db.DbReader) (*string, error),
	queryPane func(context.Context, *db.DbReader, string) (*db.PaneContextRow, error),
) (func(context.Context) (host.OwnDBSnapshot, error), func(context.Context, string) (*host.LastKnownPaneContext, error)) {
	ownDB := func(ctx context.Context) (host.OwnDBSnapshot, error) {
		dbCtx, cancel := context.WithTimeout(ctx, environmentDBTimeout)
		defer cancel()
		version, err := checkHealth(dbCtx, s.opts.DB.Reader())
		if err != nil {
			return host.OwnDBSnapshot{}, err
		}
		var latest *string
		if version >= 3 {
			latest, err = latestMetric(dbCtx, s.opts.DB.Reader())
			if err != nil {
				return host.OwnDBSnapshot{}, err
			}
		}
		return host.OwnDBSnapshot{SchemaVersion: version, LatestMetricTS: latest}, nil
	}
	paneCtxDB := func(ctx context.Context, paneKey string) (*host.LastKnownPaneContext, error) {
		dbCtx, cancel := context.WithTimeout(ctx, environmentDBTimeout)
		defer cancel()
		row, err := queryPane(dbCtx, s.opts.DB.Reader(), paneKey)
		if err != nil || row == nil || row.Project == nil {
			return nil, err
		}
		return &host.LastKnownPaneContext{Project: row.Project, Session: row.HarnessSession, ObservedAt: row.Ts}, nil
	}
	return ownDB, paneCtxDB
}

func (s *Server) defaultEnvironmentDeps() host.EnvironmentDeps {
	runner := s.hostRunner
	pathEnv, _ := s.opts.LookupEnv("PATH")
	ownDB, paneContextDB := s.environmentDBCallbacks(db.CheckDatabaseHealth, db.LatestMetricTimestamp, db.QueryPaneContext)
	return host.EnvironmentDeps{
		Now: s.opts.Now,
		Settings: func() (core.GeneralSettings, error) {
			return core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
		},
		Presence: func() host.KeyPresence {
			return host.ReadPresence(filepath.Join(s.opts.JaxosHome, "settings.json"))
		},
		OwnDB:         ownDB,
		PaneContextDB: paneContextDB,
		CheckProjects: func(_ context.Context, root string) error {
			info, err := os.Stat(root)
			if err != nil {
				return err
			}
			if !info.IsDir() {
				return errors.New("not a directory")
			}
			f, err := os.Open(root)
			if err != nil {
				return err
			}
			defer func() { _ = f.Close() }()
			if _, err := f.Readdirnames(1); err != nil && !errors.Is(err, io.EOF) {
				return err
			}
			return nil
		},
		ListPanes: func(ctx context.Context) ([]host.LivePane, error) {
			return host.ListLivePanes(ctx, runner)
		},
		TtydTransport: func() (string, string) {
			return s.opts.Env.Get("TTYD_RO_URL"), s.opts.Env.Get("TTYD_RW_URL")
		},
		HTTPOK: probeLoopbackHTTP,
		CLI: func(name string) host.ComponentState {
			if core.IsCliPresent(name, pathEnv, s.opts.UserHome) {
				return host.StateHealthy
			}
			return host.StateNeedsConfiguration
		},
		LinearCredential: func() bool { return s.opts.Env.Get("LINEAR_API_KEY") != "" },
		EnvFile:          func() core.EnvFileState { return core.EnvFileStatus(s.opts.JaxosHome) },
		ReadMountInfo: func() (string, error) {
			return fetchBounded("/proc/self/mountinfo", mountInfoCap)
		},
		Statfs: func(path string) (host.StatfsFacts, error) {
			var stats unix.Statfs_t
			if err := unix.Statfs(path, &stats); err != nil {
				return host.StatfsFacts{}, err
			}
			return host.StatfsFacts{
				Bsize: int64(stats.Bsize), Blocks: int64(stats.Blocks),
				Bfree: int64(stats.Bfree), Bavail: int64(stats.Bavail),
			}, nil
		},
		Realpath: func(path string) (string, error) { return filepath.EvalSymlinks(path) },
		PS: func(ctx context.Context) (string, error) {
			result, err := runner.Run(ctx, host.Command{
				Name: "ps", Args: []string{"-eo", "pid=,ppid=,uid=,stat=,etimes=,rss=,comm="},
				Timeout: 5 * time.Second, MaxBytes: 2 << 20, LocaleC: true,
			})
			if err != nil {
				return "", err
			}
			return result.Stdout, nil
		},
		ReadProc: func(pid int) (string, error) {
			return fetchBounded(fmt.Sprintf("/proc/%d/stat", pid), 4*1024)
		},
	}
}

func parseEnvironmentSection(raw string) (string, bool) {
	switch raw {
	case "", "components":
		return "components", true
	case "resources", "workloads", "packages":
		return raw, true
	}
	return "", false
}

func (s *Server) handleEnvironment(w http.ResponseWriter, r *http.Request) {
	section, ok := parseEnvironmentSection(r.URL.Query().Get("section"))
	if !ok {
		writeErr(w, http.StatusOK, "invalid section")
		return
	}
	switch section {
	case "components":
		writeOK(w, s.envRuntime.GetComponents(r.Context()))
	case "resources":
		writeOK(w, s.envRuntime.GetResources(r.Context()))
	case "workloads":
		writeOK(w, s.envRuntime.GetWorkloads(r.Context()))
	case "packages":
		writeOK(w, s.envRuntime.GetPackages(r.Context()))
	}
}
