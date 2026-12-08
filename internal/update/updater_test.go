package update

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

type updaterFixture struct {
	t          *testing.T
	dir        string
	targetPath string
	jaxosHome  string
	server     *httptest.Server
	binary     []byte
	tag        string
	checksum   string // empty means the correct digest
	omitAssets bool

	mu              sync.Mutex
	downloads       int
	releaseHits     int
	systemdCalls    []string
	syncCalls       [][2]string
	syncErr         error
	isActiveOut     string
	isActiveErr     error
	execStartOut    string
	execStartErr    error
	execStartPath   string
	restartErr      error
	probeVersion    string
	probeErr        error
	statRunningPath string
	metaClient      *http.Client
	downloadClient  *http.Client
	downloadHandler http.HandlerFunc
}

func newUpdaterFixture(t *testing.T, tag string) *updaterFixture {
	t.Helper()
	dir := t.TempDir()
	target := filepath.Join(dir, "jaxos")
	if err := os.WriteFile(target, []byte("OLD-BINARY"), 0o755); err != nil {
		t.Fatal(err)
	}
	binary := []byte("NEW-BINARY-CONTENT")
	sum := sha256.Sum256(binary)
	f := &updaterFixture{
		t:             t,
		dir:           dir,
		targetPath:    target,
		jaxosHome:     filepath.Join(t.TempDir(), "jaxos-home"),
		binary:        binary,
		tag:           tag,
		checksum:      hex.EncodeToString(sum[:]),
		isActiveOut:   "active\n",
		execStartPath: target,
		probeVersion:  "v0.1.0",
	}
	f.server = httptest.NewServer(http.HandlerFunc(f.serve))
	t.Cleanup(f.server.Close)
	f.metaClient = NewSafeHTTPClient(5*time.Second, policyWith(false, "127.0.0.1"), nil)
	f.downloadClient = NewSafeHTTPClient(5*time.Second, policyWith(false, "127.0.0.1"), nil)
	return f
}

func (f *updaterFixture) serve(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/releases/latest":
		f.mu.Lock()
		f.releaseHits++
		f.mu.Unlock()
		assets := []map[string]string{
			{"name": "jaxos-linux-amd64", "browser_download_url": f.server.URL + "/download/jaxos-linux-amd64"},
			{"name": "checksums.txt", "browser_download_url": f.server.URL + "/checksums.txt"},
		}
		f.mu.Lock()
		omit := f.omitAssets
		f.mu.Unlock()
		if omit {
			assets = nil
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"tag_name": f.tag, "assets": assets})
	case "/checksums.txt":
		_, _ = w.Write([]byte(f.checksum + "  jaxos-linux-amd64\n"))
	case "/download/jaxos-linux-amd64":
		f.mu.Lock()
		f.downloads++
		custom := f.downloadHandler
		f.mu.Unlock()
		if custom != nil {
			custom(w, r)
			return
		}
		_, _ = w.Write(f.binary)
	default:
		http.NotFound(w, r)
	}
}

func (f *updaterFixture) updater(mutate func(*UpdaterOptions)) *Updater {
	opts := UpdaterOptions{
		GOOS:           "linux",
		GOARCH:         "amd64",
		Argv0:          f.targetPath,
		CurrentVersion: "v0.1.0",
		JaxosHome:      f.jaxosHome,
		LookPath:       exec.LookPath,
		Getwd:          os.Getwd,
		StatRunningExe: func() (os.FileInfo, error) {
			path := f.statRunningPath
			if path == "" {
				path = f.targetPath
			}
			return os.Stat(path)
		},
		MetaClient:     f.metaClient,
		DownloadClient: f.downloadClient,
		ReleaseAPIURL:  f.server.URL + "/releases/latest",
		ProbeVersion: func(context.Context, string) (string, error) {
			return f.probeVersion, f.probeErr
		},
		SyncSkillsCmd: func(_ context.Context, targetPath, home string) error {
			f.mu.Lock()
			f.syncCalls = append(f.syncCalls, [2]string{targetPath, home})
			err := f.syncErr
			f.mu.Unlock()
			return err
		},
		RunCmd: f.runCmd,
	}
	if mutate != nil {
		mutate(&opts)
	}
	return NewUpdater(opts)
}

func (f *updaterFixture) runCmd(_ context.Context, _ time.Duration, name string, args ...string) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.systemdCalls = append(f.systemdCalls, strings.Join(append([]string{name}, args...), " "))
	if name != "systemctl" {
		return "", &exec.Error{Name: name, Err: exec.ErrNotFound}
	}
	joined := strings.Join(args, " ")
	switch {
	case strings.Contains(joined, "is-active"):
		return f.isActiveOut, f.isActiveErr
	case strings.Contains(joined, "show"):
		if f.execStartErr != nil {
			return "", f.execStartErr
		}
		if f.execStartOut != "" {
			return f.execStartOut, nil
		}
		return "{ path=" + f.execStartPath + " ; argv[]=" + f.execStartPath + " serve ; }", nil
	case strings.Contains(joined, "restart"):
		return "", f.restartErr
	}
	return "", nil
}

func (f *updaterFixture) callCount(prefix string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	count := 0
	for _, call := range f.systemdCalls {
		if strings.HasPrefix(call, prefix) {
			count++
		}
	}
	return count
}

func (f *updaterFixture) targetBytes(t *testing.T) string {
	t.Helper()
	data, err := os.ReadFile(f.targetPath)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func TestUpdaterHappyPath(t *testing.T) {
	f := newUpdaterFixture(t, "v0.2.0")
	result := f.updater(nil).Run(context.Background(), RunOptions{})
	if result.ExitCode != 0 || result.Status != ResultUpdated {
		t.Fatalf("result = %+v", result)
	}
	if result.ServiceRestart != ServiceRestarted || result.SkillsSync != "synced" {
		t.Fatalf("result = %+v", result)
	}
	if len(result.SHA256) != 12 || result.PreviousVersion != "0.1.0" || result.TargetVersion != "0.2.0" {
		t.Fatalf("result = %+v", result)
	}
	if got := f.targetBytes(t); got != string(f.binary) {
		t.Fatalf("binary = %q", got)
	}
	info, err := os.Stat(f.targetPath)
	if err != nil || info.Mode().Perm() != 0o755 {
		t.Fatalf("mode = %v, err = %v", info.Mode(), err)
	}
	if len(f.syncCalls) != 1 || f.syncCalls[0][0] != f.targetPath || f.syncCalls[0][1] != f.jaxosHome {
		t.Fatalf("sync calls = %v", f.syncCalls)
	}
	if f.callCount("systemctl --user restart") != 1 {
		t.Fatalf("systemd calls = %v", f.systemdCalls)
	}
}

func assertNoUpdateTempFiles(t *testing.T, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), ".jaxos-update-") {
			t.Fatalf("temp file left behind: %s", entry.Name())
		}
	}
}

func exitErrorForCode(t *testing.T, code int) error {
	t.Helper()
	err := exec.Command("sh", "-c", "exit "+strconv.Itoa(code)).Run()
	if err == nil {
		t.Fatalf("expected non-zero exit %d", code)
	}
	return err
}

func TestUpdaterDownloadStreamGuards(t *testing.T) {
	t.Run("non-200 download with matching checksum refuses swap", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.downloadHandler = func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write(f.binary)
		}
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.Code != "http-status" {
			t.Fatalf("result = %+v", result)
		}
		if got := f.targetBytes(t); got != "OLD-BINARY" {
			t.Fatalf("binary swapped despite non-200: %q", got)
		}
		assertNoUpdateTempFiles(t, f.dir)
	})
	t.Run("exact-cap non-EOF boundary error with matching checksum refuses swap", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.downloadHandler = func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Length", strconv.Itoa(len(f.binary)+10))
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(f.binary)
			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
			conn, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				_ = conn.Close()
			}
		}
		u := f.updater(nil)
		u.maxDownloadBytes = int64(len(f.binary))
		result := u.Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.Code != "request-failed" {
			t.Fatalf("result = %+v", result)
		}
		if got := f.targetBytes(t); got != "OLD-BINARY" {
			t.Fatalf("binary swapped despite boundary error: %q", got)
		}
		assertNoUpdateTempFiles(t, f.dir)
	})
}

func TestUpdaterChecksumMismatch(t *testing.T) {
	f := newUpdaterFixture(t, "v0.2.0")
	f.checksum = strings.Repeat("0", 64)
	result := f.updater(nil).Run(context.Background(), RunOptions{})
	if result.ExitCode != 1 || result.Code != "checksum-mismatch" {
		t.Fatalf("result = %+v", result)
	}
	if got := f.targetBytes(t); got != "OLD-BINARY" {
		t.Fatalf("binary touched: %q", got)
	}
	assertNoUpdateTempFiles(t, f.dir)
}

func TestUpdaterDevBuild(t *testing.T) {
	f := newUpdaterFixture(t, "v0.2.0")
	f.probeVersion = "dev"
	dev := f.updater(func(o *UpdaterOptions) { o.CurrentVersion = "dev" })
	result := dev.Run(context.Background(), RunOptions{})
	if result.ExitCode != 1 || result.Code != "dev-build" {
		t.Fatalf("result = %+v", result)
	}
	if got := f.targetBytes(t); got != "OLD-BINARY" {
		t.Fatalf("dev build was overwritten: %q", got)
	}
	forced := f.updater(func(o *UpdaterOptions) { o.CurrentVersion = "dev" }).Run(context.Background(), RunOptions{Force: true})
	if forced.ExitCode != 0 || forced.Status != ResultUpdated {
		t.Fatalf("forced result = %+v", forced)
	}
	if got := f.targetBytes(t); got != string(f.binary) {
		t.Fatalf("forced binary = %q", got)
	}
}

func TestUpdaterAheadAndDowngradeRefused(t *testing.T) {
	f := newUpdaterFixture(t, "v0.2.0")
	f.probeVersion = "v0.3.0"
	result := f.updater(nil).Run(context.Background(), RunOptions{})
	if result.ExitCode != 0 || result.Status != ResultAhead {
		t.Fatalf("result = %+v", result)
	}
	if f.downloads != 0 {
		t.Fatalf("ahead downloaded %d binaries", f.downloads)
	}
	refused := f.updater(nil).Run(context.Background(), RunOptions{Force: true})
	if refused.ExitCode != 1 || refused.Code != "downgrade-refused" {
		t.Fatalf("refused = %+v", refused)
	}
	if f.downloads != 0 || f.targetBytes(t) != "OLD-BINARY" {
		t.Fatalf("downgrade mutated target")
	}
}

func TestUpdaterSameVersion(t *testing.T) {
	f := newUpdaterFixture(t, "v0.2.0")
	f.probeVersion = "v0.2.0"
	result := f.updater(nil).Run(context.Background(), RunOptions{})
	if result.ExitCode != 0 || result.Status != ResultUpToDate {
		t.Fatalf("result = %+v", result)
	}
	if f.downloads != 0 {
		t.Fatalf("up_to_date downloaded %d binaries", f.downloads)
	}
	forced := f.updater(nil).Run(context.Background(), RunOptions{Force: true})
	if forced.ExitCode != 0 || forced.Status != ResultReinstalled {
		t.Fatalf("forced = %+v", forced)
	}
	if f.targetBytes(t) != string(f.binary) {
		t.Fatalf("reinstall did not replace the binary")
	}
}

func TestUpdaterCheckOnly(t *testing.T) {
	cases := []struct {
		current string
		status  string
	}{
		{"v0.1.0", ResultUpdateAvailable},
		{"v0.2.0", ResultUpToDate},
		{"v0.3.0", ResultAhead},
		{"dev", ResultDev},
	}
	for _, tc := range cases {
		f := newUpdaterFixture(t, "v0.2.0")
		f.omitAssets = true
		result := f.updater(func(o *UpdaterOptions) { o.CurrentVersion = tc.current }).
			Run(context.Background(), RunOptions{Check: true, Force: true, NoRestart: true})
		if result.ExitCode != 0 || result.Status != tc.status {
			t.Fatalf("current %s => %+v", tc.current, result)
		}
		if _, err := os.Lstat(filepath.Join(f.dir, ".jaxos-update.lock")); !os.IsNotExist(err) {
			t.Fatalf("--check created a lockfile")
		}
		if len(f.syncCalls) != 0 || len(f.systemdCalls) != 0 || f.targetBytes(t) != "OLD-BINARY" {
			t.Fatalf("--check wrote state")
		}
	}
}

func TestUpdaterResolveTargetRejections(t *testing.T) {
	f := newUpdaterFixture(t, "v0.2.0")
	cases := []struct {
		name   string
		mutate func(*UpdaterOptions)
		code   string
	}{
		{"empty argv0", func(o *UpdaterOptions) { o.Argv0 = "" }, "invalid-target"},
		{"trailing slash", func(o *UpdaterOptions) { o.Argv0 = "/bin/jaxos/" }, "invalid-target"},
		{"dot leaf", func(o *UpdaterOptions) { o.Argv0 = "/bin/." }, "invalid-target"},
		{"dotdot", func(o *UpdaterOptions) { o.Argv0 = "/bin/../bin/jaxos" }, "invalid-target"},
		{"lookpath error", func(o *UpdaterOptions) {
			o.Argv0 = "jaxos"
			o.LookPath = func(string) (string, error) { return "", exec.ErrNotFound }
		}, "invalid-target"},
		{"lookpath relative", func(o *UpdaterOptions) {
			o.Argv0 = "jaxos"
			o.LookPath = func(string) (string, error) { return "bin/jaxos", nil }
		}, "invalid-target"},
		{"lookpath dotdot", func(o *UpdaterOptions) {
			o.Argv0 = "jaxos"
			o.LookPath = func(string) (string, error) { return "/bin/../bin/jaxos", nil }
		}, "invalid-target"},
		{"getwd error", func(o *UpdaterOptions) {
			o.Argv0 = "./jaxos"
			o.Getwd = func() (string, error) { return "", errors.New("boom") }
		}, "invalid-target"},
	}
	for _, tc := range cases {
		result := f.updater(tc.mutate).Run(context.Background(), RunOptions{})
		if result.Code != tc.code {
			t.Fatalf("%s: result = %+v", tc.name, result)
		}
	}
}

func TestUpdaterSymlinkAncestor(t *testing.T) {
	f := newUpdaterFixture(t, "v0.2.0")
	real := filepath.Join(f.dir, "real")
	if err := os.MkdirAll(filepath.Join(real, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(real, "bin", "jaxos")
	if err := os.Rename(f.targetPath, target); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(f.dir, "link")
	if err := os.Symlink(real, link); err != nil {
		t.Fatal(err)
	}
	f.targetPath = filepath.Join(link, "bin", "jaxos")
	f.execStartPath = target
	result := f.updater(nil).Run(context.Background(), RunOptions{})
	if result.Code != "symlink-escape-refused" {
		t.Fatalf("result = %+v", result)
	}
}

func TestUpdaterLeafSymlinks(t *testing.T) {
	t.Run("same directory authorized", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		versioned := filepath.Join(f.dir, "jaxos-v0.1.0")
		if err := os.Rename(f.targetPath, versioned); err != nil {
			t.Fatal(err)
		}
		entry := filepath.Join(f.dir, "jaxos")
		if err := os.Symlink(versioned, entry); err != nil {
			t.Fatal(err)
		}
		f.targetPath = entry
		f.statRunningPath = versioned
		f.execStartPath = versioned
		f.probeVersion = "v0.1.0"
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 0 || result.Status != ResultUpdated {
			t.Fatalf("result = %+v", result)
		}
		info, err := os.Lstat(entry)
		if err != nil || info.Mode()&os.ModeSymlink == 0 {
			t.Fatalf("symlink no longer intact: %v", err)
		}
		data, err := os.ReadFile(versioned)
		if err != nil || string(data) != string(f.binary) {
			t.Fatalf("resolved target not replaced: %q, %v", data, err)
		}
	})
	t.Run("cross directory refused", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		otherDir := t.TempDir()
		versioned := filepath.Join(otherDir, "jaxos-v0.1.0")
		if err := os.Rename(f.targetPath, versioned); err != nil {
			t.Fatal(err)
		}
		entry := filepath.Join(f.dir, "jaxos")
		if err := os.Symlink(versioned, entry); err != nil {
			t.Fatal(err)
		}
		f.targetPath = entry
		f.statRunningPath = versioned
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.Code != "symlink-escape-refused" {
			t.Fatalf("result = %+v", result)
		}
		if data, _ := os.ReadFile(versioned); string(data) != "OLD-BINARY" {
			t.Fatalf("cross-dir target mutated")
		}
	})
	t.Run("chain over eight hops refused", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		versioned := filepath.Join(f.dir, "jaxos-real")
		if err := os.Rename(f.targetPath, versioned); err != nil {
			t.Fatal(err)
		}
		previous := versioned
		for i := 0; i < 9; i++ {
			next := filepath.Join(f.dir, "hop-"+string(rune('a'+i)))
			if err := os.Symlink(previous, next); err != nil {
				t.Fatal(err)
			}
			previous = next
		}
		f.targetPath = previous
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.Code != "symlink-escape-refused" {
			t.Fatalf("result = %+v", result)
		}
	})
}

func TestUpdaterTargetChangedConcurrently(t *testing.T) {
	f := newUpdaterFixture(t, "v0.2.0")
	other := filepath.Join(f.dir, "other")
	if err := os.WriteFile(other, []byte("other"), 0o755); err != nil {
		t.Fatal(err)
	}
	f.statRunningPath = other
	result := f.updater(nil).Run(context.Background(), RunOptions{})
	if result.ExitCode != 1 || result.Code != "target-changed-concurrently" {
		t.Fatalf("result = %+v", result)
	}
}

func TestUpdaterLocking(t *testing.T) {
	t.Run("held lock refuses", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		lockPath := filepath.Join(f.dir, ".jaxos-update.lock")
		fd, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = fd.Close() }()
		if err := unix.Flock(int(fd.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
			t.Fatal(err)
		}
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.Code != "update-in-progress" {
			t.Fatalf("result = %+v", result)
		}
	})
	t.Run("symlinked lockfile refuses", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		real := filepath.Join(f.dir, "real.lock")
		if err := os.WriteFile(real, nil, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(real, filepath.Join(f.dir, ".jaxos-update.lock")); err != nil {
			t.Fatal(err)
		}
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.Code != "symlink-escape-refused" {
			t.Fatalf("result = %+v", result)
		}
	})
	t.Run("post-lock probe newer prevents overwrite", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.probeVersion = "v0.9.0"
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 0 || result.Status != ResultAhead || f.downloads != 0 {
			t.Fatalf("result = %+v", result)
		}
	})
	t.Run("post-lock probe failure", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.probeErr = errors.New("boom")
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.Code != "version-probe-failed" {
			t.Fatalf("result = %+v", result)
		}
	})
}

func TestUpdaterSafeHTTP(t *testing.T) {
	f := newUpdaterFixture(t, "v0.2.0")
	f.mu.Lock()
	f.metaClient = NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	f.mu.Unlock()
	redirector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, strings.Replace(f.server.URL, "127.0.0.1", "localhost", 1)+"/releases/latest?sig=TOPSECRET", http.StatusFound)
	}))
	defer redirector.Close()
	result := f.updater(func(o *UpdaterOptions) { o.ReleaseAPIURL = redirector.URL }).Run(context.Background(), RunOptions{})
	if result.Code != "redirect-blocked" || strings.Contains(result.Code, "TOPSECRET") {
		t.Fatalf("result = %+v", result)
	}
	if f.targetBytes(t) != "OLD-BINARY" {
		t.Fatalf("target mutated")
	}
}

func TestUpdaterServiceStates(t *testing.T) {
	t.Run("no restart", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		result := f.updater(nil).Run(context.Background(), RunOptions{NoRestart: true})
		if result.ExitCode != 0 || result.ServiceRestart != ServiceSkipped || len(f.systemdCalls) != 0 {
			t.Fatalf("result = %+v calls = %v", result, f.systemdCalls)
		}
	})
	inactive := []string{"inactive", "failed", "dead", "unknown"}
	for _, state := range inactive {
		t.Run("inactive "+state, func(t *testing.T) {
			f := newUpdaterFixture(t, "v0.2.0")
			f.isActiveOut = state + "\n"
			f.isActiveErr = exitErrorForCode(t, 3)
			result := f.updater(nil).Run(context.Background(), RunOptions{})
			if result.ExitCode != 0 || result.ServiceRestart != ServiceSkipped {
				t.Fatalf("result = %+v", result)
			}
		})
	}
	t.Run("is-active timeout with inactive stdout is unverified", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		script := filepath.Join(t.TempDir(), "slow-systemctl.sh")
		if err := os.WriteFile(script, []byte("#!/bin/sh\nprintf 'inactive\\n'\nexec sleep 10\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		result := f.updater(func(o *UpdaterOptions) {
			o.RunCmd = func(ctx context.Context, _ time.Duration, name string, args ...string) (string, error) {
				if name == "systemctl" && strings.Contains(strings.Join(args, " "), "is-active") {
					return defaultRunCmd(ctx, 100*time.Millisecond, script)
				}
				return f.runCmd(ctx, 5*time.Second, name, args...)
			}
		}).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.ServiceRestart != ServiceUnverified {
			t.Fatalf("result = %+v", result)
		}
		if f.callCount("systemctl --user restart") != 0 {
			t.Fatalf("restarted after timed-out is-active")
		}
	})
	t.Run("is-active killed by signal with inactive stdout is unverified", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		script := filepath.Join(t.TempDir(), "signaled-systemctl.sh")
		if err := os.WriteFile(script, []byte("#!/bin/sh\nprintf 'inactive\\n'\nkill -TERM $$\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		result := f.updater(func(o *UpdaterOptions) {
			o.RunCmd = func(ctx context.Context, _ time.Duration, name string, args ...string) (string, error) {
				if name == "systemctl" && strings.Contains(strings.Join(args, " "), "is-active") {
					return defaultRunCmd(ctx, 2*time.Second, script)
				}
				return f.runCmd(ctx, 5*time.Second, name, args...)
			}
		}).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.ServiceRestart != ServiceUnverified {
			t.Fatalf("result = %+v", result)
		}
		if f.callCount("systemctl --user restart") != 0 {
			t.Fatalf("restarted after signaled is-active")
		}
	})
	t.Run("is-active deadline wrapping exit error with inactive stdout is unverified", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.isActiveOut = "inactive\n"
		f.isActiveErr = fmt.Errorf("%w: %w", context.DeadlineExceeded, exitErrorForCode(t, 3))
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.ServiceRestart != ServiceUnverified {
			t.Fatalf("result = %+v", result)
		}
	})
	t.Run("systemctl missing", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		result := f.updater(func(o *UpdaterOptions) {
			o.RunCmd = func(context.Context, time.Duration, string, ...string) (string, error) {
				return "", &exec.Error{Name: "systemctl", Err: exec.ErrNotFound}
			}
		}).Run(context.Background(), RunOptions{})
		if result.ExitCode != 0 || result.ServiceRestart != ServiceSkipped {
			t.Fatalf("result = %+v", result)
		}
	})
	t.Run("transitional unverified", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.isActiveOut = "activating\n"
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.ServiceRestart != ServiceUnverified {
			t.Fatalf("result = %+v", result)
		}
		if f.callCount("systemctl --user restart") != 0 {
			t.Fatalf("restarted anyway")
		}
		if !hintContains(result.Hints, "inspect and confirm the loaded executable path first") ||
			hintContains(result.Hints, "--force") {
			t.Fatalf("hints = %v", result.Hints)
		}
	})
	t.Run("is-active error empty output", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.isActiveOut = ""
		f.isActiveErr = errors.New("boom")
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ServiceRestart != ServiceUnverified {
			t.Fatalf("result = %+v", result)
		}
	})
	t.Run("exec start mismatch", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		other := filepath.Join(f.dir, "other-jaxos")
		if err := os.WriteFile(other, []byte("other"), 0o755); err != nil {
			t.Fatal(err)
		}
		f.execStartPath = other
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.ServiceRestart != ServiceMismatch || result.ServiceExecPath != other {
			t.Fatalf("result = %+v", result)
		}
		if f.callCount("systemctl --user restart") != 0 {
			t.Fatalf("restarted despite mismatch")
		}
		if hintContains(result.Hints, "jaxos update") || hintContains(result.Hints, "--force") {
			t.Fatalf("mismatch hint must not recommend rerunning jaxos update or --force: %v", result.Hints)
		}
		if !hintContains(result.Hints, "jaxos setup") ||
			!hintContains(result.Hints, "systemctl --user show -p ExecStart --value jaxos.service") {
			t.Fatalf("mismatch hint missing setup/ExecStart guidance: %v", result.Hints)
		}
	})
	t.Run("unparseable exec start", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.execStartOut = "{ path=relative/path ; }"
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.ServiceRestart != ServiceUnverified {
			t.Fatalf("result = %+v", result)
		}
		if f.callCount("systemctl --user restart") != 0 {
			t.Fatalf("restarted despite unparseable ExecStart")
		}
	})
	t.Run("restart failure", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.restartErr = errors.New("restart failed")
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.ServiceRestart != ServiceFailed {
			t.Fatalf("result = %+v", result)
		}
		if !hintContains(result.Hints, "systemctl --user restart jaxos.service && systemctl --user status jaxos.service") {
			t.Fatalf("hints = %v", result.Hints)
		}
		if hintContains(result.Hints, "--force") {
			t.Fatalf("restart failure hint prescribed --force: %v", result.Hints)
		}
	})
}

func hintContains(hints []string, needle string) bool {
	for _, hint := range hints {
		if strings.Contains(hint, needle) {
			return true
		}
	}
	return false
}

func TestUpdaterPostSwapRecovery(t *testing.T) {
	t.Run("skill sync failure", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.syncErr = errors.New("sync failed")
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.SkillsSync != "failed" || result.Status != ResultUpdated {
			t.Fatalf("result = %+v", result)
		}
		if !hintContains(result.Hints, "jaxos setup --sync-skills") ||
			!hintContains(result.Hints, "jaxos update --force") {
			t.Fatalf("hints = %v", result.Hints)
		}
		if f.targetBytes(t) != string(f.binary) {
			t.Fatalf("binary not installed before skill sync")
		}
		f.syncErr = nil
		recovered := f.updater(nil).Run(context.Background(), RunOptions{Force: true})
		if recovered.ExitCode != 0 || recovered.SkillsSync != "synced" {
			t.Fatalf("recovery = %+v", recovered)
		}
	})
	t.Run("skill sync failure with --no-restart omits --force", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.syncErr = errors.New("sync failed")
		result := f.updater(nil).Run(context.Background(), RunOptions{NoRestart: true})
		if result.ExitCode != 1 || result.SkillsSync != "failed" || result.ServiceRestart != ServiceSkipped {
			t.Fatalf("result = %+v", result)
		}
		if !hintContains(result.Hints, "jaxos setup --sync-skills") {
			t.Fatalf("missing sync-skills hint: %v", result.Hints)
		}
		if hintContains(result.Hints, "--force") {
			t.Fatalf("must not recommend --force when restart was skipped: %v", result.Hints)
		}
	})
	t.Run("skill sync failure with unverified service omits --force", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.syncErr = errors.New("sync failed")
		f.isActiveOut = "activating\n"
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.SkillsSync != "failed" || result.ServiceRestart != ServiceUnverified {
			t.Fatalf("result = %+v", result)
		}
		if !hintContains(result.Hints, "jaxos setup --sync-skills") {
			t.Fatalf("missing sync-skills hint: %v", result.Hints)
		}
		if hintContains(result.Hints, "--force") {
			t.Fatalf("must not recommend --force when service is unverified: %v", result.Hints)
		}
	})
	t.Run("skill sync failure with mismatch omits --force and rerun update", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.syncErr = errors.New("sync failed")
		other := filepath.Join(f.dir, "other-jaxos")
		if err := os.WriteFile(other, []byte("other"), 0o755); err != nil {
			t.Fatal(err)
		}
		f.execStartPath = other
		result := f.updater(nil).Run(context.Background(), RunOptions{})
		if result.ExitCode != 1 || result.SkillsSync != "failed" || result.ServiceRestart != ServiceMismatch {
			t.Fatalf("result = %+v", result)
		}
		if !hintContains(result.Hints, "jaxos setup --sync-skills") ||
			!hintContains(result.Hints, "systemctl --user show -p ExecStart --value jaxos.service") {
			t.Fatalf("hints = %v", result.Hints)
		}
		if hintContains(result.Hints, "--force") || hintContains(result.Hints, "jaxos update") {
			t.Fatalf("must not recommend --force or jaxos update on mismatch: %v", result.Hints)
		}
	})
	t.Run("restart failure then force skips restart", func(t *testing.T) {
		f := newUpdaterFixture(t, "v0.2.0")
		f.restartErr = errors.New("restart failed")
		failed := f.updater(nil).Run(context.Background(), RunOptions{})
		if failed.ExitCode != 1 || failed.ServiceRestart != ServiceFailed {
			t.Fatalf("first = %+v", failed)
		}
		f.restartErr = nil
		f.isActiveOut = "failed\n"
		f.isActiveErr = exitErrorForCode(t, 3)
		f.probeVersion = "v0.2.0"
		recovered := f.updater(nil).Run(context.Background(), RunOptions{Force: true})
		if recovered.ExitCode != 0 || recovered.ServiceRestart != ServiceSkipped {
			t.Fatalf("second = %+v", recovered)
		}
	})
}

func TestUpdateHelperProcess(t *testing.T) {
	if os.Getenv("JAXOS_TEST_SYMLINK_HELPER") != "1" {
		return
	}
	updater := NewUpdater(UpdaterOptions{
		GOOS:           "linux",
		GOARCH:         "amd64",
		Argv0:          os.Args[0],
		CurrentVersion: "v0.1.0",
		JaxosHome:      os.Getenv("JAXOS_TEST_JAXOS_HOME"),
		MetaClient:     NewSafeHTTPClient(5*time.Second, policyWith(false, "127.0.0.1"), nil),
		DownloadClient: NewSafeHTTPClient(5*time.Second, policyWith(false, "127.0.0.1"), nil),
		ReleaseAPIURL:  os.Getenv("JAXOS_TEST_RELEASE_URL"),
		ProbeVersion:   func(context.Context, string) (string, error) { return "v0.1.0", nil },
		SyncSkillsCmd:  func(context.Context, string, string) error { return nil },
		RunCmd: func(context.Context, time.Duration, string, ...string) (string, error) {
			return "", &exec.Error{Name: "systemctl", Err: exec.ErrNotFound}
		},
	})
	result := updater.Run(context.Background(), RunOptions{NoRestart: true})
	os.Exit(result.ExitCode)
}

func TestUpdateSameDirectorySymlinkEndToEnd(t *testing.T) {
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	original, err := os.ReadFile(executable)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	versioned := filepath.Join(dir, "jaxos-v0.1.0")
	if err := os.WriteFile(versioned, original, 0o755); err != nil {
		t.Fatal(err)
	}
	entry := filepath.Join(dir, "jaxos")
	if err := os.Symlink(versioned, entry); err != nil {
		t.Fatal(err)
	}

	release := []byte("RELEASE-BINARY-BYTES")
	sum := sha256.Sum256(release)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/releases/latest":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"tag_name": "v0.2.0",
				"assets": []map[string]string{
					{"name": "jaxos-linux-amd64", "browser_download_url": "http://" + r.Host + "/download"},
					{"name": "checksums.txt", "browser_download_url": "http://" + r.Host + "/checksums.txt"},
				},
			})
		case "/checksums.txt":
			_, _ = w.Write([]byte(hex.EncodeToString(sum[:]) + "  jaxos-linux-amd64\n"))
		case "/download":
			_, _ = w.Write(release)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	cmd := exec.Command(entry, "-test.run=^TestUpdateHelperProcess$")
	cmd.Env = append(os.Environ(),
		"JAXOS_TEST_SYMLINK_HELPER=1",
		"JAXOS_TEST_RELEASE_URL="+server.URL+"/releases/latest",
		"JAXOS_TEST_JAXOS_HOME="+t.TempDir(),
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("helper: %v\n%s", err, out)
	}

	info, err := os.Lstat(entry)
	if err != nil || info.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("entry symlink not intact: %v", err)
	}
	data, err := os.ReadFile(versioned)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != string(release) {
		t.Fatalf("resolved target = %q", data)
	}
	after, err := os.ReadFile(executable)
	if err != nil {
		t.Fatal(err)
	}
	if sha256.Sum256(after) != sha256.Sum256(original) {
		t.Fatal("original executable was modified")
	}
}
