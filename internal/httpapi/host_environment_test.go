package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

func environmentRuntimeForTest(respond func(host.Command) (host.CommandResult, error), packages *host.PackageObserver, ttyd string, probe func(context.Context, string) bool) *host.EnvironmentRuntime {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	deps := host.EnvironmentDeps{
		Now: func() time.Time { return now },
		Settings: func() (core.GeneralSettings, error) {
			settings := core.DefaultSettings("/home/test")
			settings.Integrations.Ttyd = ttyd != ""
			return settings, nil
		},
		Presence: func() host.KeyPresence { return host.KeyPresence{Ttyd: ttyd != ""} },
		OwnDB: func(context.Context) (host.OwnDBSnapshot, error) {
			latest := "2026-12-03T09:59:00.000Z"
			return host.OwnDBSnapshot{SchemaVersion: 19, LatestMetricTS: &latest}, nil
		},
		PaneContextDB:    func(context.Context, string) (*host.LastKnownPaneContext, error) { return nil, nil },
		CheckProjects:    func(context.Context, string) error { return nil },
		ListPanes:        func(context.Context) ([]host.LivePane, error) { return []host.LivePane{}, nil },
		TtydTransport:    func() (string, string) { return ttyd, ttyd },
		HTTPOK:           probe,
		CLI:              func(string) host.ComponentState { return host.StateUnknown },
		LinearCredential: func() bool { return false },
		EnvFile:          func() core.EnvFileState { return core.EnvFileOK },
		ReadMountInfo: func() (string, error) {
			return "100 1 8:1 / / rw - ext4 /dev/sda1 rw\n101 100 8:1 / /tmp rw - ext4 /dev/sda1 rw\n", nil
		},
		Statfs: func(string) (host.StatfsFacts, error) {
			return host.StatfsFacts{Bsize: 4096, Blocks: 1000, Bfree: 250, Bavail: 200}, nil
		},
		Realpath: func(string) (string, error) { return "/tmp", nil },
		PS:       func(context.Context) (string, error) { return "  1     0     0 S 10 100 init\n", nil },
		ReadProc: func(pid int) (string, error) {
			return procStatLine(pid, 0, 1), nil
		},
	}
	return host.NewEnvironmentRuntime(deps, packages)
}

func procStatLine(pid, ppid int, start int64) string {
	fields := []string{"S", fmt.Sprint(ppid)}
	for len(fields) < 19 {
		fields = append(fields, "0")
	}
	fields = append(fields, fmt.Sprint(start))
	return fmt.Sprintf("%d (init) %s", pid, strings.Join(fields, " "))
}

func debianPackageObserver(now time.Time) *host.PackageObserver {
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		switch cmd.Name {
		case "apt":
			return host.CommandResult{Stdout: ""}, nil
		case "apt-mark":
			return host.CommandResult{Stdout: ""}, nil
		case "apt-get":
			return host.CommandResult{Stdout: "0 upgraded, 0 newly installed, 0 to remove and 0 not upgraded.\n"}, nil
		case "dpkg":
			return host.CommandResult{Stdout: "amd64\n"}, nil
		}
		return host.CommandResult{}, errors.New("unexpected")
	}}
	return host.NewPackageObserver(runner, func(string) (string, error) { return "/usr/bin/tool", nil }, func() time.Time { return now })
}

func TestEnvironmentInvalidSection(t *testing.T) {
	env := newTestEnv(t, nil)
	body := decodeBody(t, env.do(t, "GET", "/api/environment?section=nope", "", nil))
	if body["ok"] != false || body["error"] != "invalid section" {
		t.Fatalf("body = %v", body)
	}
}

func TestEnvironmentSectionsAndHostProbes(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	packages := debianPackageObserver(now)
	runtime := environmentRuntimeForTest(func(cmd host.Command) (host.CommandResult, error) {
		return host.CommandResult{}, errors.New("unexpected")
	}, packages, "", func(context.Context, string) bool { return false })
	env := newTestEnv(t, func(opts *Options) { opts.EnvRuntime = runtime })

	components := decodeBody(t, env.do(t, "GET", "/api/environment", "", nil))
	if components["ok"] != true {
		t.Fatalf("components = %v", components)
	}
	list := components["data"].(map[string]any)["components"].([]any)
	if len(list) != 13 {
		t.Fatalf("components = %v", list)
	}
	order := make([]string, len(list))
	for i, item := range list {
		order[i] = item.(map[string]any)["id"].(string)
	}
	if strings.Join(order, ",") != "database,projects,tmux,ttyd,github,linear,claude,codex,opencode,agy,metrics,host-probes,env-file" {
		t.Fatalf("order = %v", order)
	}
	if list[11].(map[string]any)["detail"] != "not-checked" {
		t.Fatalf("host-probes = %v", list[11])
	}

	resources := decodeBody(t, env.do(t, "GET", "/api/environment?section=resources", "", nil))
	if resources["ok"] != true || resources["data"].(map[string]any)["state"] != "ok" {
		t.Fatalf("resources = %v", resources)
	}
	partial := decodeBody(t, env.do(t, "GET", "/api/environment", "", nil))
	probes := partial["data"].(map[string]any)["components"].([]any)[11].(map[string]any)
	if probes["state"] != "unknown" || probes["detail"] != "sections-partial" {
		t.Fatalf("partial = %v", probes)
	}

	workloads := decodeBody(t, env.do(t, "GET", "/api/environment?section=workloads", "", nil))
	if workloads["ok"] != true || workloads["data"].(map[string]any)["state"] != "ok" {
		t.Fatalf("workloads = %v", workloads)
	}
	packagesBody := decodeBody(t, env.do(t, "GET", "/api/environment?section=packages", "", nil))
	if packagesBody["ok"] != true || packagesBody["data"].(map[string]any)["state"] != "ok" {
		t.Fatalf("packages = %v", packagesBody)
	}
	observed := decodeBody(t, env.do(t, "GET", "/api/environment", "", nil))
	probes = observed["data"].(map[string]any)["components"].([]any)[11].(map[string]any)
	if probes["state"] != "healthy" || probes["detail"] != "sections-observed" {
		t.Fatalf("observed = %v", probes)
	}
}

func TestEnvironmentNonDebianPackagesShape(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	runner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		return host.CommandResult{}, errors.New("must not spawn")
	}}
	packages := host.NewPackageObserver(runner, func(string) (string, error) { return "", errors.New("missing") }, func() time.Time { return now })
	runtime := environmentRuntimeForTest(func(cmd host.Command) (host.CommandResult, error) {
		return host.CommandResult{}, errors.New("unexpected")
	}, packages, "", func(context.Context, string) bool { return false })
	env := newTestEnv(t, func(opts *Options) { opts.EnvRuntime = runtime })

	body := decodeBody(t, env.do(t, "GET", "/api/environment?section=packages", "", nil))
	if body["ok"] != true {
		t.Fatalf("packages = %v", body)
	}
	data := body["data"].(map[string]any)
	if data["observedAt"] != "2026-12-03T10:00:00.000Z" || data["lastGoodAt"] != nil ||
		data["state"] != "unavailable" || data["counts"] != nil || data["truncated"] != false {
		t.Fatalf("data = %v", data)
	}
	if candidates, ok := data["candidates"].([]any); !ok || len(candidates) != 0 {
		t.Fatalf("candidates = %v", data["candidates"])
	}
	warnings := data["warnings"].([]any)
	if len(warnings) != 1 || warnings[0] != "package-query-failed" {
		t.Fatalf("warnings = %v", warnings)
	}
}

func TestEnvironmentTtydLoopbackGate(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	packages := debianPackageObserver(now)
	probeCalls := 0
	probe := func(context.Context, string) bool {
		probeCalls++
		return true
	}
	runtime := environmentRuntimeForTest(func(cmd host.Command) (host.CommandResult, error) {
		return host.CommandResult{}, errors.New("unexpected")
	}, packages, "http://203.0.113.9:7681", probe)
	env := newTestEnv(t, func(opts *Options) { opts.EnvRuntime = runtime })
	body := decodeBody(t, env.do(t, "GET", "/api/environment", "", nil))
	ttyd := body["data"].(map[string]any)["components"].([]any)[3].(map[string]any)
	if ttyd["state"] != "unknown" || ttyd["detail"] != "external-unverified-ro-rw" || probeCalls != 0 {
		t.Fatalf("external ttyd = %v, calls = %d", ttyd, probeCalls)
	}

	runtime = environmentRuntimeForTest(func(cmd host.Command) (host.CommandResult, error) {
		return host.CommandResult{}, errors.New("unexpected")
	}, packages, "http://127.0.0.1:7681", probe)
	env = newTestEnv(t, func(opts *Options) { opts.EnvRuntime = runtime })
	body = decodeBody(t, env.do(t, "GET", "/api/environment", "", nil))
	ttyd = body["data"].(map[string]any)["components"].([]any)[3].(map[string]any)
	if ttyd["state"] != "healthy" || ttyd["detail"] != "http-ok-both" || probeCalls != 2 {
		t.Fatalf("loopback ttyd = %v, calls = %d", ttyd, probeCalls)
	}
}

func TestProbeLoopbackHTTP(t *testing.T) {
	redirect := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/ok", http.StatusFound)
	}))
	defer redirect.Close()
	ok := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("ok"))
	}))
	defer ok.Close()
	big := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(strings.Repeat("x", 32*1024)))
	}))
	defer big.Close()
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(2100 * time.Millisecond)
		_, _ = w.Write([]byte("late"))
	}))
	defer slow.Close()

	ctx := context.Background()
	if probeLoopbackHTTP(ctx, redirect.URL) {
		t.Fatal("redirects must not be followed")
	}
	if !probeLoopbackHTTP(ctx, ok.URL) {
		t.Fatal("200 must be reachable")
	}
	if !probeLoopbackHTTP(ctx, big.URL) {
		t.Fatal("large body must still succeed inside the cap")
	}
	start := time.Now()
	if probeLoopbackHTTP(ctx, slow.URL) {
		t.Fatal("slow probe must time out")
	}
	if elapsed := time.Since(start); elapsed > 3500*time.Millisecond {
		t.Fatalf("slow probe took %s", elapsed)
	}
	if probeLoopbackHTTP(ctx, "http://203.0.113.5:7681/") {
		t.Fatal("external host must be refused")
	}
}

func TestEnvironmentDBCallbacksDeadlineAndSharedFlight(t *testing.T) {
	env := newTestEnv(t, nil)
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)

	started := make(chan struct{})
	release := make(chan struct{})
	var ownCalls atomic.Int32
	var ownDeadlineOK atomic.Bool
	var latestDeadlineOK atomic.Bool
	var cancelledByCaller atomic.Bool
	var paneDeadlineOK atomic.Bool

	ownDB, paneCtxDB := env.srv.environmentDBCallbacks(
		func(ctx context.Context, _ *db.DbReader) (int, error) {
			if deadline, ok := ctx.Deadline(); ok {
				remaining := time.Until(deadline)
				if remaining > 0 && remaining <= 250*time.Millisecond {
					ownDeadlineOK.Store(true)
				}
			}
			if ownCalls.Add(1) == 1 {
				close(started)
				select {
				case <-release:
				case <-ctx.Done():
					cancelledByCaller.Store(true)
					return 0, ctx.Err()
				}
			}
			return 19, nil
		},
		func(ctx context.Context, _ *db.DbReader) (*string, error) {
			if deadline, ok := ctx.Deadline(); ok {
				remaining := time.Until(deadline)
				if remaining > 0 && remaining <= 250*time.Millisecond {
					latestDeadlineOK.Store(true)
				}
			}
			ts := "2026-12-03T09:59:00.000Z"
			return &ts, nil
		},
		func(ctx context.Context, _ *db.DbReader, _ string) (*db.PaneContextRow, error) {
			if deadline, ok := ctx.Deadline(); ok {
				remaining := time.Until(deadline)
				if remaining > 0 && remaining <= 250*time.Millisecond {
					paneDeadlineOK.Store(true)
				}
			}
			proj := "demo"
			return &db.PaneContextRow{Project: &proj, Ts: "2026-12-03T09:59:00.000Z"}, nil
		},
	)

	deps := env.srv.defaultEnvironmentDeps()
	deps.Now = func() time.Time { return now }
	deps.OwnDB = ownDB
	deps.PaneContextDB = paneCtxDB
	deps.ListPanes = func(context.Context) ([]host.LivePane, error) {
		return []host.LivePane{{Pane: "%1", PanePID: 200, Incarnation: "1:2"}}, nil
	}
	deps.PS = func(context.Context) (string, error) {
		return "  PID  PPID   UID STAT ELAPSED   RSS COMMAND\n  200     1  1000 Ss     120   512 bash\n", nil
	}
	deps.ReadProc = func(pid int) (string, error) { return procStatLine(pid, 1, 10), nil }
	deps.CheckProjects = func(context.Context, string) error { return nil }
	runtime := host.NewEnvironmentRuntime(deps, debianPackageObserver(now))

	callerCtx, cancelCaller := context.WithCancel(context.Background())
	done := make(chan host.ComponentsSection, 1)
	go func() {
		done <- runtime.GetComponents(callerCtx)
	}()

	<-started
	cancelCaller()
	time.Sleep(20 * time.Millisecond)
	close(release)

	section := <-done
	if cancelledByCaller.Load() {
		t.Fatal("cancelling individual caller must not cancel shared OwnDB flight")
	}
	if !ownDeadlineOK.Load() || !latestDeadlineOK.Load() {
		t.Fatalf("OwnDB deadlines not propagated: check=%v latest=%v", ownDeadlineOK.Load(), latestDeadlineOK.Load())
	}
	if section.Components[0].ID != host.ComponentDatabase || section.Components[0].State != host.StateHealthy {
		t.Fatalf("database component = %+v", section.Components[0])
	}

	workloads := runtime.GetWorkloads(context.Background())
	if workloads.State != "ok" || !paneDeadlineOK.Load() {
		t.Fatalf("workloads state=%s paneDeadlineOK=%v", workloads.State, paneDeadlineOK.Load())
	}

	// Verify slow query actually expires at the 200ms deadline.
	slowOwnDB, _ := env.srv.environmentDBCallbacks(
		func(ctx context.Context, _ *db.DbReader) (int, error) {
			<-ctx.Done()
			return 0, ctx.Err()
		},
		db.LatestMetricTimestamp,
		db.QueryPaneContext,
	)
	start := time.Now()
	_, err := slowOwnDB(context.Background())
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("slow OwnDB err = %v, want DeadlineExceeded", err)
	}
	if elapsed := time.Since(start); elapsed < 150*time.Millisecond || elapsed > 600*time.Millisecond {
		t.Fatalf("slow OwnDB elapsed = %s, want ~200ms", elapsed)
	}
}

func TestEnvironmentProjectsUnreadableRootFails(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root bypasses directory permission checks")
	}

	fakeRunner := &hostFakeRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		return host.CommandResult{}, nil
	}}
	env := newTestEnv(t, func(opts *Options) { opts.Runner = fakeRunner })
	reposDir := filepath.Join(env.userHome, "repos")
	if err := os.MkdirAll(reposDir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(reposDir, 0o755) })
	if err := os.Chmod(reposDir, 0o111); err != nil {
		t.Fatal(err)
	}

	body := decodeBody(t, env.do(t, "GET", "/api/environment", "", nil))
	if body["ok"] != true {
		t.Fatalf("body = %v", body)
	}
	projects := body["data"].(map[string]any)["components"].([]any)[1].(map[string]any)
	if projects["id"] != "projects" || projects["state"] != "failed" || projects["detail"] != "root-unreadable" {
		t.Fatalf("projects component = %v, want failed/root-unreadable", projects)
	}

	// Verify a readable empty directory passes.
	readableEnv := newTestEnv(t, func(opts *Options) { opts.Runner = fakeRunner })
	if err := os.MkdirAll(filepath.Join(readableEnv.userHome, "repos"), 0o755); err != nil {
		t.Fatal(err)
	}
	readableBody := decodeBody(t, readableEnv.do(t, "GET", "/api/environment", "", nil))
	readableProjects := readableBody["data"].(map[string]any)["components"].([]any)[1].(map[string]any)
	if readableProjects["id"] != "projects" || readableProjects["state"] != "healthy" {
		t.Fatalf("readable projects component = %v, want healthy", readableProjects)
	}
}
