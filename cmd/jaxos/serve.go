package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"net"
	"net/http"
	"net/netip"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/httpapi"
	"github.com/rafachavantes/jax-os/internal/setup"
	usagepkg "github.com/rafachavantes/jax-os/internal/usage"
	"github.com/rafachavantes/jax-os/internal/webassets"
	"github.com/rafachavantes/jax-os/internal/workers"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

const defaultPort = 3101

type serveConfig struct {
	Host             string
	Port             int
	Home             string
	TemplatesDir     string
	Workers          bool
	WorkersImmediate bool
	WebDir           string
}

// parseServeConfig validates the loopback bind and resolves port precedence
// (explicit --port > $PORT > 3101) before any filesystem or database work.
func parseServeConfig(args []string, lookupEnv func(string) (string, bool)) (serveConfig, error) {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	host := fs.String("host", "127.0.0.1", "loopback IP to bind")
	port := fs.Int("port", -1, "TCP port")
	home := fs.String("home", "", "Jax OS state directory")
	templatesDir := fs.String("templates-dir", "", "override for bundled global-rules starter templates")
	workersFlag := fs.Bool("workers", false, "run the in-process background workers")
	workersImmediate := fs.Bool("workers-immediate", false, "skip the 2m worker boot delay")
	webDir := fs.String("web-dir", "", "directory with the built SPA (default: embedded assets when built with -tags embedweb)")
	if err := fs.Parse(args); err != nil {
		return serveConfig{}, err
	}
	addr, err := netip.ParseAddr(*host)
	if err != nil || !addr.IsLoopback() {
		return serveConfig{}, fmt.Errorf("refusing to bind non-loopback host %q", *host)
	}
	resolvedPort := defaultPort
	if *port != -1 {
		resolvedPort = *port
	} else if value, ok := lookupEnv("PORT"); ok && value != "" {
		parsed, err := strconv.Atoi(value)
		if err != nil || parsed < 0 || parsed > 65535 {
			return serveConfig{}, fmt.Errorf("invalid PORT %q", value)
		}
		resolvedPort = parsed
	}
	resolvedWebDir := *webDir
	if resolvedWebDir == "" {
		resolvedWebDir = envValue(lookupEnv, "JAXOS_WEB_DIR")
	}
	return serveConfig{
		Host: addr.String(), Port: resolvedPort, Home: *home, TemplatesDir: *templatesDir,
		Workers: *workersFlag, WorkersImmediate: *workersImmediate, WebDir: resolvedWebDir,
	}, nil
}

func envValue(lookupEnv func(string) (string, bool), key string) string {
	value, _ := lookupEnv(key)
	return value
}

// runServeArgs parses flags and runs the server; exported to tests via the
// package boundary only.
func runServeArgs(ctx context.Context, args []string, lookupEnv func(string) (string, bool), userHome string, ready func(net.Addr)) error {
	cfg, err := parseServeConfig(args, lookupEnv)
	if err != nil {
		return err
	}
	return runServe(ctx, cfg, lookupEnv, userHome, ready)
}

func runServeCLI(ctx context.Context, args []string) error {
	userHome, err := os.UserHomeDir()
	if err != nil {
		return err
	}
	return runServeArgs(ctx, args, os.LookupEnv, userHome, nil)
}

// resolveWebFS validates the SPA directory before TCP bind: missing dirs, a missing
// index.html and an escaping index.html symlink all fail fast.
func resolveWebFS(webDir string) (fs.FS, func(), error) {
	if webDir == "" {
		return webassets.EmbeddedFS(), nil, nil
	}
	root, err := os.OpenRoot(webDir)
	if err != nil {
		return nil, nil, fmt.Errorf("open web dir %q: %w", webDir, err)
	}
	info, err := root.Stat("index.html")
	if err != nil {
		_ = root.Close()
		return nil, nil, fmt.Errorf("web dir %q is missing index.html: %w", webDir, err)
	}
	if !info.Mode().IsRegular() {
		_ = root.Close()
		return nil, nil, fmt.Errorf("web dir %q index.html is not a regular file", webDir)
	}
	file, err := root.Open("index.html")
	if err != nil {
		_ = root.Close()
		return nil, nil, fmt.Errorf("web dir %q index.html cannot be opened: %w", webDir, err)
	}
	_ = file.Close()
	return root.FS(), func() { _ = root.Close() }, nil
}

type serveHooks struct {
	wrapHandler     func(http.Handler) http.Handler
	extraWorkers    []workers.WorkerSpec
	shutdownTimeout time.Duration
}

func runServe(ctx context.Context, cfg serveConfig, lookupEnv func(string) (string, bool), userHome string, ready func(net.Addr)) error {
	return runServeWithHooks(ctx, cfg, lookupEnv, userHome, ready, serveHooks{})
}

func runServeWithHooks(ctx context.Context, cfg serveConfig, lookupEnv func(string) (string, bool), userHome string, ready func(net.Addr), hooks serveHooks) error {
	start := time.Now()
	shutdownTimeout := hooks.shutdownTimeout
	if shutdownTimeout <= 0 {
		shutdownTimeout = 10 * time.Second
	}
	jaxosHome := core.JaxosHome(cfg.Home, envValue(lookupEnv, "JAXOS_HOME"), userHome)
	envSnap := core.PreloadEnv(jaxosHome, lookupEnv)
	handle, err := db.OpenHome(ctx, jaxosHome, userHome, cfg.TemplatesDir)
	if err != nil {
		return err
	}
	defer func() { _ = handle.Close() }()
	if err := handle.RecoverInterruptedAnswers(ctx); err != nil {
		slog.Warn("answer recovery skipped, database may be in use")
	}

	pathEnv := envValue(lookupEnv, "PATH")
	cliProbe := func(name string) bool {
		return core.IsCliPresent(name, pathEnv, userHome)
	}
	if _, err := db.SeedAgentsIfFirstRun(ctx, handle.Writer(), jaxosHome, userHome, cliProbe, time.Now()); err != nil {
		// Never crash boot on a seeding failure; never log secret values.
		slog.Warn("agent seed failed, defaults apply", "error", err)
	}

	webFS, closeWebFS, err := resolveWebFS(cfg.WebDir)
	if err != nil {
		return err
	}
	if closeWebFS != nil {
		defer closeWebFS()
	}

	ln, err := net.Listen("tcp", net.JoinHostPort(cfg.Host, strconv.Itoa(cfg.Port)))
	if err != nil {
		return err
	}

	agyRegistry := workflow.NewAgyEndpointRegistry(workflow.AgyEndpointRegistryOptions{
		Runner: host.ExecRunner{},
		ResolveAgy: func() string {
			return setup.ResolveTool("agy", pathEnv, userHome)
		},
		UserHome: userHome,
		PathEnv:  pathEnv,
		Now:      time.Now,
		Logger:   slog.Default(),
	})
	var agyEndpoints *workflow.AgyEndpointRegistry
	agySock, sockErr := workflow.StartAgySocketServer(jaxosHome, agyRegistry)
	if sockErr != nil {
		slog.Warn("agy direct callback socket unavailable, .line fallback active", "error", sockErr)
		agySock = nil
	} else {
		agyEndpoints = agyRegistry
	}

	collector := usagepkg.NewCollector(usagepkg.CollectorOptions{
		DB:          handle,
		JaxosHome:   jaxosHome,
		UserHome:    userHome,
		XDGDataHome: envValue(lookupEnv, "XDG_DATA_HOME"),
		Now:         time.Now,
	})
	handler := httpapi.New(httpapi.Options{
		DB:              handle,
		JaxosHome:       jaxosHome,
		UserHome:        userHome,
		Env:             envSnap,
		LookupEnv:       lookupEnv,
		Now:             time.Now,
		Cores:           runtime.NumCPU,
		Hostname:        os.Hostname,
		ClaudeConfigDir: envValue(lookupEnv, "CLAUDE_CONFIG_DIR"),
		CodexHome:       envValue(lookupEnv, "CODEX_HOME"),
		UsageCollector:  collector,
		WebFS:           webFS,
		Version:         version,
	}).Handler()
	if hooks.wrapHandler != nil {
		handler = hooks.wrapHandler(handler)
	}
	server := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}
	workerCtx, cancelWorkers := context.WithCancel(ctx)
	var supervisor *workers.Supervisor
	if cfg.Workers || len(hooks.extraWorkers) > 0 {
		specs := make([]workers.WorkerSpec, 0, 3+len(hooks.extraWorkers))
		if cfg.Workers {
			specs = append(specs,
				workers.MetricsWorker(workers.MetricsWorkerOptions{
					DB:        handle,
					DBPath:    filepath.Join(jaxosHome, "jaxos.db"),
					JaxosHome: jaxosHome,
					UserHome:  userHome,
					Probes:    workers.DefaultMetricsProbes(host.ExecRunner{}),
					Now:       time.Now,
				}),
				workers.WorkflowPollWorker(workers.WorkflowPollOptions{
					DB:           handle,
					JaxosHome:    jaxosHome,
					UserHome:     userHome,
					CodexHome:    envValue(lookupEnv, "CODEX_HOME"),
					Runner:       host.ExecRunner{},
					Now:          time.Now,
					LookupEnv:    lookupEnv,
					AgyEndpoints: agyEndpoints,
				}),
				workers.UsageWorker(collector),
			)
		}
		specs = append(specs, hooks.extraWorkers...)
		supervisor = workers.NewSupervisor(slog.Default(), cfg.WorkersImmediate, specs...)
		supervisor.Start(workerCtx)
	}

	var bgOnce sync.Once
	stopBackground := func(sCtx context.Context) {
		bgOnce.Do(func() {
			cancelWorkers()
			if agySock != nil {
				_ = agySock.Close(sCtx)
			}
			if supervisor != nil {
				waitDone := make(chan struct{})
				go func() {
					supervisor.Wait()
					close(waitDone)
				}()
				select {
				case <-waitDone:
				case <-sCtx.Done():
				}
			}
			if agyEndpoints != nil {
				_ = agyEndpoints.Shutdown(sCtx)
			}
		})
	}
	defer func() {
		sCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
		defer cancel()
		stopBackground(sCtx)
	}()

	slog.Info("jaxos serve ready",
		"addr", ln.Addr().String(),
		"home", jaxosHome,
		"version", version,
		"schema_version", db.SchemaVersion,
		"startup_ms", time.Since(start).Milliseconds())
	if ready != nil {
		ready(ln.Addr())
	}

	serveErr := make(chan error, 1)
	go func() { serveErr <- server.Serve(ln) }()
	select {
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
		defer cancel()
		bgDone := make(chan struct{})
		go func() {
			defer close(bgDone)
			stopBackground(shutdownCtx)
		}()
		shutdownErr := server.Shutdown(shutdownCtx)
		<-bgDone
		if shutdownErr != nil {
			return shutdownErr
		}
		if err := <-serveErr; err != nil && !errors.Is(err, http.ErrServerClosed) {
			return err
		}
		return nil
	case err := <-serveErr:
		shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
		defer cancel()
		stopBackground(shutdownCtx)
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	}
}
