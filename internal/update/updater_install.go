package update

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

func (u *Updater) downloadAndInstall(ctx context.Context, targetPath string, meta *releaseMeta) (string, *UpdateResult) {
	assetName := "jaxos-linux-" + u.opts.GOARCH
	assetURL := ""
	checksumsURL := ""
	for _, asset := range meta.Assets {
		switch asset.Name {
		case assetName:
			assetURL = asset.URL
		case "checksums.txt":
			checksumsURL = asset.URL
		}
	}
	if assetURL == "" || checksumsURL == "" {
		fail := refusal("release-asset-missing")
		return "", &fail
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, checksumsURL, nil)
	if err != nil {
		fail := refusal("request-failed")
		return "", &fail
	}
	req.Header.Set("User-Agent", u.userAgent())
	body, status, serr := DoSafe(u.opts.MetaClient, req, 64<<10)
	if serr != nil {
		fail := refusal(serr.Code)
		return "", &fail
	}
	if status != http.StatusOK {
		fail := refusal("http-status")
		return "", &fail
	}
	expected, err := ParseChecksum(body, assetName)
	if err != nil {
		fail := refusal(err.Error())
		return "", &fail
	}

	tmp, err := os.CreateTemp(filepath.Dir(targetPath), ".jaxos-update-*")
	if err != nil {
		fail := refusal("invalid-target")
		return "", &fail
	}
	tmpPath := tmp.Name()
	success := false
	defer func() {
		_ = tmp.Close()
		if !success {
			_ = os.Remove(tmpPath)
		}
	}()

	hasher := sha256.New()
	downloadReq, err := http.NewRequestWithContext(ctx, http.MethodGet, assetURL, nil)
	if err != nil {
		fail := refusal("request-failed")
		return "", &fail
	}
	downloadReq.Header.Set("User-Agent", u.userAgent())
	if _, serr := DoSafeStream(u.opts.DownloadClient, downloadReq, u.maxDownloadBytes, io.MultiWriter(tmp, hasher)); serr != nil {
		fail := refusal(serr.Code)
		return "", &fail
	}
	digest := hex.EncodeToString(hasher.Sum(nil))
	if subtle.ConstantTimeCompare([]byte(digest), []byte(expected)) != 1 {
		fail := refusal("checksum-mismatch")
		return "", &fail
	}
	if err := tmp.Chmod(0o755); err != nil {
		fail := refusal("invalid-target")
		return "", &fail
	}
	if err := tmp.Sync(); err != nil {
		fail := refusal("invalid-target")
		return "", &fail
	}
	if err := tmp.Close(); err != nil {
		fail := refusal("invalid-target")
		return "", &fail
	}
	if err := os.Rename(tmpPath, targetPath); err != nil {
		fail := refusal("invalid-target")
		return "", &fail
	}
	success = true
	return digest, nil
}

// install performs download, verification, atomic swap, skill sync, and the
// conditional service restart.
func (u *Updater) install(ctx context.Context, targetPath string, opts RunOptions, result UpdateResult, wantedStatus string, meta *releaseMeta) UpdateResult {
	digest, fail := u.downloadAndInstall(ctx, targetPath, meta)
	if fail != nil {
		return *fail
	}
	result.SHA256 = digest[:12]

	syncCtx, cancelSync := context.WithTimeout(ctx, 15*time.Second)
	err := u.opts.SyncSkillsCmd(syncCtx, targetPath, u.opts.JaxosHome)
	cancelSync()
	skillsOK := err == nil
	if skillsOK {
		result.SkillsSync = "synced"
	} else {
		result.SkillsSync = "failed"
	}

	service := u.serviceStep(ctx, targetPath, opts.NoRestart)
	result.ServiceRestart = service.status
	if service.execPath != "" {
		result.ServiceExecPath = service.execPath
	}
	result.Hints = append(result.Hints, postSwapHints(skillsOK, service)...)

	result.Status = wantedStatus
	if !skillsOK || !service.ok {
		result.ExitCode = 1
	}
	return result
}

type serviceOutcome struct {
	status     string
	execPath   string
	targetPath string
	ok         bool
}

func (u *Updater) serviceStep(ctx context.Context, targetPath string, noRestart bool) serviceOutcome {
	if noRestart {
		return serviceOutcome{status: ServiceSkipped, ok: true}
	}
	out, err := u.opts.RunCmd(ctx, 5*time.Second, "systemctl", "--user", "is-active", "jaxos.service")
	state := strings.TrimSpace(out)
	switch {
	case err == nil && state == "active":
	case errors.Is(err, exec.ErrNotFound):
		return serviceOutcome{status: ServiceSkipped, ok: true}
	case isConfirmedInactiveExit(err, state):
		return serviceOutcome{status: ServiceSkipped, ok: true}
	default:
		return serviceOutcome{status: ServiceUnverified}
	}

	execOut, err := u.opts.RunCmd(ctx, 5*time.Second, "systemctl", "--user", "show", "-p", "ExecStart", "--value", "jaxos.service")
	if err != nil {
		return serviceOutcome{status: ServiceUnverified}
	}
	resolvedExec, ok := parseExecStartPath(execOut)
	if !ok {
		return serviceOutcome{status: ServiceUnverified}
	}
	targetResolved, err := filepath.EvalSymlinks(targetPath)
	if err != nil {
		return serviceOutcome{status: ServiceUnverified}
	}
	if resolvedExec != targetResolved {
		return serviceOutcome{
			status:     ServiceMismatch,
			execPath:   resolvedExec,
			targetPath: targetResolved,
		}
	}
	if _, err := u.opts.RunCmd(ctx, 15*time.Second, "systemctl", "--user", "restart", "jaxos.service"); err != nil {
		return serviceOutcome{status: ServiceFailed}
	}
	return serviceOutcome{status: ServiceRestarted, ok: true}
}

func postSwapHints(skillsOK bool, service serviceOutcome) []string {
	var hints []string
	if !skillsOK {
		if service.status == ServiceRestarted {
			hints = append(hints, "run `jaxos setup --sync-skills` or `jaxos update --force` to retry the skill sync")
		} else {
			hints = append(hints, "run `jaxos setup --sync-skills` to retry the skill sync")
		}
	}
	switch service.status {
	case ServiceMismatch:
		hints = append(hints, "jaxos.service runs a different binary than the one updated; update the service unit for "+service.targetPath+" with `jaxos setup` and verify the loaded executable (`systemctl --user show -p ExecStart --value jaxos.service`) before restarting `jaxos.service`")
	case ServiceUnverified:
		hints = append(hints, "inspect and confirm the loaded executable path first: `systemctl --user show -p ExecStart --value jaxos.service && systemctl --user status jaxos.service`")
	case ServiceFailed:
		hints = append(hints, "run `systemctl --user restart jaxos.service && systemctl --user status jaxos.service`")
	}
	return hints
}

func isConfirmedInactiveExit(err error, state string) bool {
	if err == nil || !inactiveState(state) {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
		return false
	}
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) || exitErr.ProcessState == nil {
		return false
	}
	return exitErr.Exited() && exitErr.ExitCode() != 0
}

func inactiveState(state string) bool {
	switch state {
	case "inactive", "failed", "dead", "unknown":
		return true
	}
	return false
}

func parseExecStartPath(out string) (string, bool) {
	lines := make([]string, 0, 2)
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if line != "" {
			lines = append(lines, line)
		}
	}
	if len(lines) != 1 {
		return "", false
	}
	line := lines[0]
	if !strings.HasPrefix(line, "{") || !strings.HasSuffix(line, "}") {
		return "", false
	}
	body := strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(line, "{"), "}"))
	for _, field := range strings.Split(body, " ; ") {
		field = strings.TrimSpace(field)
		if !strings.HasPrefix(field, "path=") {
			continue
		}
		raw := strings.TrimPrefix(field, "path=")
		if raw == "" || !filepath.IsAbs(raw) {
			return "", false
		}
		resolved, err := filepath.EvalSymlinks(raw)
		if err != nil {
			return "", false
		}
		return resolved, true
	}
	return "", false
}
