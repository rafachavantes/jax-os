package update

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

// Result statuses distinct from the read-only API's UpdateStatus.
const (
	ResultUpdated         = "updated"
	ResultReinstalled     = "reinstalled"
	ResultUpToDate        = "up_to_date"
	ResultAhead           = "ahead"
	ResultDev             = "dev"
	ResultUpdateAvailable = "update_available"
)

const (
	ServiceRestarted  = "restarted"
	ServiceSkipped    = "skipped"
	ServiceUnverified = "unverified"
	ServiceMismatch   = "mismatch"
	ServiceFailed     = "failed"
)

// UpdateResult is the structured outcome shared by the CLI card and --json.
type UpdateResult struct {
	Status          string   `json:"status,omitempty"`
	Code            string   `json:"code,omitempty"`
	PreviousVersion string   `json:"previousVersion,omitempty"`
	TargetVersion   string   `json:"targetVersion,omitempty"`
	SHA256          string   `json:"sha256,omitempty"`
	SkillsSync      string   `json:"skillsSync,omitempty"`
	ServiceRestart  string   `json:"serviceRestart,omitempty"`
	ServiceExecPath string   `json:"serviceExecPath,omitempty"`
	Hints           []string `json:"hints,omitempty"`
	ExitCode        int      `json:"-"`
}

// UpdaterOptions injects every environment seam.
type UpdaterOptions struct {
	GOOS           string
	GOARCH         string
	Argv0          string
	CurrentVersion string
	JaxosHome      string
	LookPath       func(string) (string, error)
	Getwd          func() (string, error)
	StatRunningExe func() (os.FileInfo, error)
	MetaClient     *http.Client
	DownloadClient *http.Client
	ReleaseAPIURL  string
	ProbeVersion   func(ctx context.Context, path string) (string, error)
	SyncSkillsCmd  func(ctx context.Context, targetPath, jaxosHome string) error
	RunCmd         func(ctx context.Context, timeout time.Duration, name string, args ...string) (string, error)
}

// RunOptions carries the CLI flags.
type RunOptions struct {
	Check     bool
	Force     bool
	NoRestart bool
}

// Updater performs the self-update sequence.
type Updater struct {
	opts             UpdaterOptions
	maxDownloadBytes int64
}

// NewUpdater applies production defaults for nil dependencies.
func NewUpdater(opts UpdaterOptions) *Updater {
	if opts.GOOS == "" {
		opts.GOOS = "linux"
	}
	if opts.GOARCH == "" {
		opts.GOARCH = "amd64"
	}
	if opts.CurrentVersion == "" {
		opts.CurrentVersion = "dev"
	}
	if opts.LookPath == nil {
		opts.LookPath = exec.LookPath
	}
	if opts.Getwd == nil {
		opts.Getwd = os.Getwd
	}
	if opts.StatRunningExe == nil {
		opts.StatRunningExe = func() (os.FileInfo, error) { return os.Stat("/proc/self/exe") }
	}
	if opts.MetaClient == nil {
		opts.MetaClient = NewSafeHTTPClient(15*time.Second, Policy(true, GitHubReleaseHosts), nil)
	}
	if opts.DownloadClient == nil {
		opts.DownloadClient = NewSafeHTTPClient(120*time.Second, Policy(true, GitHubReleaseHosts), nil)
	}
	if opts.ReleaseAPIURL == "" {
		opts.ReleaseAPIURL = "https://api.github.com/repos/rafachavantes/jax-os/releases/latest"
	}
	if opts.ProbeVersion == nil {
		opts.ProbeVersion = defaultProbeVersion
	}
	if opts.SyncSkillsCmd == nil {
		opts.SyncSkillsCmd = defaultSyncSkills
	}
	if opts.RunCmd == nil {
		opts.RunCmd = defaultRunCmd
	}
	return &Updater{opts: opts, maxDownloadBytes: 128 << 20}
}

type releaseAsset struct {
	Name string `json:"name"`
	URL  string `json:"browser_download_url"`
}

type releaseMeta struct {
	TagName string         `json:"tag_name"`
	Assets  []releaseAsset `json:"assets"`
}

func refusal(code string, hints ...string) UpdateResult {
	return UpdateResult{Code: code, ExitCode: 1, Hints: hints}
}

func (u *Updater) userAgent() string {
	return "jaxos/" + u.opts.CurrentVersion
}

// Run executes the update (or --check) sequence.
func (u *Updater) Run(ctx context.Context, opts RunOptions) UpdateResult {
	if !supportedPlatform(u.opts.GOOS, u.opts.GOARCH) {
		return refusal("unsupported-platform")
	}
	if opts.Check {
		return u.runCheck(ctx)
	}

	targetPath, targetInfo, fail := u.resolveTarget()
	if fail != nil {
		return *fail
	}
	runningInfo, err := u.opts.StatRunningExe()
	if err != nil {
		return refusal("invalid-target")
	}
	if !os.SameFile(targetInfo, runningInfo) {
		return refusal("target-changed-concurrently", "re-run `jaxos update`")
	}

	lock, fail := u.acquireLock(targetPath)
	if fail != nil {
		return *fail
	}
	defer func() {
		_ = unix.Flock(int(lock.Fd()), unix.LOCK_UN)
		_ = lock.Close()
	}()

	installedRaw, installed, installedIsDev, fail := u.postLockVersion(ctx, targetPath)
	if fail != nil {
		return *fail
	}

	meta, serr := u.fetchRelease(ctx)
	if serr != nil {
		return refusal(serr.Code)
	}
	latest, ok := ParseSemVer(meta.TagName)
	if !ok || !IsValidReleaseTag(meta.TagName) {
		return refusal("invalid-response")
	}

	result := UpdateResult{PreviousVersion: installedRaw, TargetVersion: latest.Normalized()}
	wantedStatus := ResultUpdated
	if installedIsDev {
		if !opts.Force {
			result.Code = "dev-build"
			result.Hints = []string{"re-run with --force to overwrite the local dev build"}
			result.ExitCode = 1
			return result
		}
	} else {
		cmp := CompareSemVer(installed, latest)
		switch {
		case cmp > 0:
			if opts.Force {
				result.Code = "downgrade-refused"
				result.Hints = []string{"installed " + installed.Normalized() + " is newer than latest release " + latest.Normalized()}
				result.ExitCode = 1
				return result
			}
			result.Status = ResultAhead
			return result
		case cmp == 0:
			if !opts.Force {
				result.Status = ResultUpToDate
				return result
			}
			wantedStatus = ResultReinstalled
		}
	}
	return u.install(ctx, targetPath, opts, result, wantedStatus, meta)
}

func supportedPlatform(goos, goarch string) bool {
	return goos == "linux" && (goarch == "amd64" || goarch == "arm64")
}

func (u *Updater) runCheck(ctx context.Context) UpdateResult {
	result := UpdateResult{PreviousVersion: u.opts.CurrentVersion}
	latestTag, latest, fail := u.fetchLatest(ctx)
	if fail != nil {
		return *fail
	}
	result.TargetVersion = latest.Normalized()
	_ = latestTag
	current, parsed := ParseSemVer(u.opts.CurrentVersion)
	if !parsed || u.opts.CurrentVersion == "dev" {
		result.Status = ResultDev
		result.PreviousVersion = "dev"
		return result
	}
	result.PreviousVersion = current.Normalized()
	switch cmp := CompareSemVer(current, latest); {
	case cmp == 0:
		result.Status = ResultUpToDate
	case cmp < 0:
		result.Status = ResultUpdateAvailable
	default:
		result.Status = ResultAhead
	}
	return result
}

func (u *Updater) postLockVersion(ctx context.Context, targetPath string) (string, SemVer, bool, *UpdateResult) {
	probeCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	raw, err := u.opts.ProbeVersion(probeCtx, targetPath)
	if err != nil {
		fail := refusal("version-probe-failed")
		return "", SemVer{}, false, &fail
	}
	raw = strings.TrimSpace(raw)
	if raw == "dev" {
		return "dev", SemVer{}, true, nil
	}
	semver, ok := ParseSemVer(raw)
	if !ok {
		fail := refusal("version-probe-failed")
		return "", SemVer{}, false, &fail
	}
	return semver.Normalized(), semver, false, nil
}

func (u *Updater) resolveTarget() (string, os.FileInfo, *UpdateResult) {
	argv0 := u.opts.Argv0
	if argv0 == "" || strings.HasSuffix(argv0, "/") {
		fail := refusal("invalid-target")
		return "", nil, &fail
	}
	parts := strings.Split(argv0, "/")
	for _, part := range parts {
		if part == ".." {
			fail := refusal("invalid-target")
			return "", nil, &fail
		}
	}
	if parts[len(parts)-1] == "." {
		fail := refusal("invalid-target")
		return "", nil, &fail
	}

	entryPoint := argv0
	switch {
	case !strings.Contains(argv0, "/"):
		resolved, err := u.opts.LookPath(argv0)
		if err != nil {
			fail := refusal("invalid-target")
			return "", nil, &fail
		}
		if !validEntryPoint(resolved) {
			fail := refusal("invalid-target")
			return "", nil, &fail
		}
		entryPoint = resolved
	case !strings.HasPrefix(argv0, "/"):
		cwd, err := u.opts.Getwd()
		if err != nil || !validEntryPoint(cwd) {
			fail := refusal("invalid-target")
			return "", nil, &fail
		}
		entryPoint = cwd + "/" + argv0
	}
	if !filepath.IsAbs(entryPoint) || !validEntryPoint(entryPoint) {
		fail := refusal("invalid-target")
		return "", nil, &fail
	}

	// Step 2b: every ancestor directory on the uncleaned path must be a real
	// directory, never a symlink.
	rawParts := strings.Split(entryPoint, "/")
	current := "/"
	for i := 1; i < len(rawParts)-1; i++ {
		part := rawParts[i]
		if part == "" || part == "." {
			continue
		}
		current = filepath.Join(current, part)
		info, err := os.Lstat(current)
		if err != nil {
			fail := refusal("invalid-target")
			return "", nil, &fail
		}
		if info.Mode()&os.ModeSymlink != 0 {
			fail := refusal("symlink-escape-refused")
			return "", nil, &fail
		}
		if !info.IsDir() {
			fail := refusal("invalid-target")
			return "", nil, &fail
		}
	}

	entryDir := filepath.Dir(entryPoint)
	entryPoint = filepath.Join(entryDir, filepath.Base(entryPoint))

	entryInfo, err := os.Lstat(entryPoint)
	if err != nil {
		fail := refusal("invalid-target")
		return "", nil, &fail
	}
	switch {
	case entryInfo.Mode().IsRegular():
		return entryPoint, entryInfo, nil
	case entryInfo.Mode()&os.ModeSymlink != 0:
		targetPath := entryPoint
		for hops := 0; ; hops++ {
			info, err := os.Lstat(targetPath)
			if err != nil {
				fail := refusal("invalid-target")
				return "", nil, &fail
			}
			if info.Mode().IsRegular() {
				return targetPath, info, nil
			}
			if info.Mode()&os.ModeSymlink == 0 {
				fail := refusal("invalid-target")
				return "", nil, &fail
			}
			if hops >= 8 {
				fail := refusal("symlink-escape-refused")
				return "", nil, &fail
			}
			link, err := os.Readlink(targetPath)
			if err != nil {
				fail := refusal("invalid-target")
				return "", nil, &fail
			}
			if hasDotDot(link) {
				fail := refusal("symlink-escape-refused")
				return "", nil, &fail
			}
			next := link
			if !filepath.IsAbs(link) {
				next = filepath.Join(filepath.Dir(targetPath), link)
			}
			if filepath.Dir(filepath.Clean(next)) != entryDir {
				fail := refusal("symlink-escape-refused")
				return "", nil, &fail
			}
			targetPath = filepath.Clean(next)
		}
	default:
		fail := refusal("invalid-target")
		return "", nil, &fail
	}
}

func validEntryPoint(path string) bool {
	if !filepath.IsAbs(path) || strings.HasSuffix(path, "/") || strings.HasSuffix(path, "/.") {
		return false
	}
	return !hasDotDot(path)
}

func hasDotDot(path string) bool {
	for _, part := range strings.Split(path, "/") {
		if part == ".." {
			return true
		}
	}
	return false
}

func (u *Updater) acquireLock(targetPath string) (*os.File, *UpdateResult) {
	lockPath := filepath.Join(filepath.Dir(targetPath), ".jaxos-update.lock")
	fd, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR|syscall.O_NOFOLLOW, 0o600)
	if err != nil {
		if errors.Is(err, syscall.ELOOP) {
			fail := refusal("symlink-escape-refused")
			return nil, &fail
		}
		fail := refusal("invalid-target")
		return nil, &fail
	}
	info, err := fd.Stat()
	if err != nil || !info.Mode().IsRegular() {
		_ = fd.Close()
		fail := refusal("invalid-target")
		return nil, &fail
	}
	if err := unix.Flock(int(fd.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
		_ = fd.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			fail := refusal("update-in-progress")
			return nil, &fail
		}
		fail := refusal("invalid-target")
		return nil, &fail
	}
	return fd, nil
}

func (u *Updater) fetchRelease(ctx context.Context) (*releaseMeta, *SafeError) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.opts.ReleaseAPIURL, nil)
	if err != nil {
		return nil, &SafeError{Code: "request-failed"}
	}
	req.Header.Set("User-Agent", u.userAgent())
	req.Header.Set("Accept", "application/vnd.github+json")
	body, status, serr := DoSafe(u.opts.MetaClient, req, 1<<20)
	if serr != nil {
		return nil, serr
	}
	if status != http.StatusOK {
		return nil, &SafeError{Code: "http-status", HTTPStatus: status}
	}
	var meta releaseMeta
	if err := json.Unmarshal(body, &meta); err != nil {
		return nil, &SafeError{Code: "invalid-response"}
	}
	return &meta, nil
}

func (u *Updater) fetchLatest(ctx context.Context) (string, SemVer, *UpdateResult) {
	meta, serr := u.fetchRelease(ctx)
	if serr != nil {
		fail := refusal(serr.Code)
		return "", SemVer{}, &fail
	}
	latest, ok := ParseSemVer(meta.TagName)
	if !ok || !IsValidReleaseTag(meta.TagName) {
		fail := refusal("invalid-response")
		return "", SemVer{}, &fail
	}
	return meta.TagName, latest, nil
}

func defaultProbeVersion(ctx context.Context, path string) (string, error) {
	probeCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(probeCtx, path, "version").CombinedOutput()
	if err != nil {
		return "", err
	}
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == "jaxos" {
			return fields[1], nil
		}
		return "", fmt.Errorf("unparseable version output")
	}
	return "", fmt.Errorf("empty version output")
}

func defaultSyncSkills(ctx context.Context, targetPath, jaxosHome string) error {
	syncCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	return exec.CommandContext(syncCtx, targetPath, "setup", "--sync-skills", "--home", jaxosHome).Run()
}

func defaultRunCmd(ctx context.Context, timeout time.Duration, name string, args ...string) (string, error) {
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(runCtx, name, args...)
	cmd.WaitDelay = 500 * time.Millisecond
	out, err := cmd.Output()
	if runCtx.Err() != nil {
		if err != nil {
			return string(out), fmt.Errorf("%w: %w", runCtx.Err(), err)
		}
		return string(out), runCtx.Err()
	}
	return string(out), err
}
