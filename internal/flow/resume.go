package flow

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"syscall"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	checkpointVersion = 1
	checkpointCap     = 128 << 10
	fileReadCap       = 16 << 20
	scanCap           = 64 << 20
)

var sha256Re = regexp.MustCompile(`^[0-9a-f]{64}$`)

// WorkState is the checkpoint's captured worktree identity.
type WorkState struct {
	Head        string `json:"head"`
	PlanSHA256  string `json:"plan_sha256"`
	Fingerprint string `json:"fingerprint"`
}

// ResumeCheckpoint is the persisted retry state of a managed builder.
type ResumeCheckpoint struct {
	Version        int       `json:"version"`
	RunID          string    `json:"run_id"`
	RootBuildRunID string    `json:"root_build_run_id"`
	Repo           string    `json:"repo"`
	Worktree       string    `json:"worktree"`
	Branch         string    `json:"branch"`
	Base           string    `json:"base"`
	Outcome        string    `json:"outcome"`
	PlanRevision   string    `json:"plan_revision"`
	WorkState      WorkState `json:"work_state"`
}

func checkpointPath(controlRepo, runID string) string {
	return filepath.Join(manifestDir(controlRepo, runID), "resume-checkpoint.json")
}

func readCheckpoint(path string) (*ResumeCheckpoint, error) {
	fd, ok := noFollowOpenInside(path, filepath.Dir(path))
	if !ok {
		return nil, Refuse("resume-ineligible")
	}
	file := os.NewFile(uintptr(fd), path)
	defer func() { _ = file.Close() }()
	var stat syscall.Stat_t
	if err := syscall.Fstat(int(file.Fd()), &stat); err != nil {
		return nil, Refuse("resume-ineligible")
	}
	if stat.Mode&syscall.S_IFMT != syscall.S_IFREG || stat.Uid != uint32(os.Getuid()) || stat.Mode&0o777 != 0o600 {
		return nil, Refuse("resume-ineligible")
	}
	raw := make([]byte, checkpointCap+1)
	n, err := file.Read(raw)
	if err != nil && n == 0 {
		return nil, Refuse("resume-ineligible")
	}
	raw = raw[:n]
	if len(raw) > checkpointCap {
		return nil, Refuse("resume-ineligible")
	}
	var checkpoint ResumeCheckpoint
	decoder := json.NewDecoder(strings.NewReader(string(raw)))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&checkpoint); err != nil {
		return nil, Refuse("resume-ineligible")
	}
	if checkpoint.Version != checkpointVersion || !core.RunIDRe.MatchString(checkpoint.RunID) ||
		!core.RunIDRe.MatchString(checkpoint.RootBuildRunID) || !isHexSHA(checkpoint.Base) ||
		!sha256Re.MatchString(checkpoint.PlanRevision) || !isHexSHA(checkpoint.WorkState.Head) ||
		!sha256Re.MatchString(checkpoint.WorkState.PlanSHA256) || !sha256Re.MatchString(checkpoint.WorkState.Fingerprint) ||
		(checkpoint.Outcome != "success" && checkpoint.Outcome != "failure" && checkpoint.Outcome != "blocked") {
		return nil, Refuse("resume-ineligible")
	}
	return &checkpoint, nil
}

func writeCheckpoint(path string, checkpoint ResumeCheckpoint) error {
	payload, err := json.Marshal(checkpoint)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	var random [8]byte
	_, _ = rand.Read(random[:])
	tmp := filepath.Join(dir, "."+filepath.Base(path)+"."+hex.EncodeToString(random[:])+".tmp")
	fd, err := unix.Open(tmp, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return err
	}
	file := os.NewFile(uintptr(fd), tmp)
	defer func() { _ = os.Remove(tmp) }()
	if _, err := file.Write(payload); err != nil {
		_ = file.Close()
		return err
	}
	if err := file.Sync(); err != nil {
		_ = file.Close()
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	if err := os.Link(tmp, path); err != nil {
		if os.IsExist(err) {
			return Refuse("resume-ineligible")
		}
		return err
	}
	_ = os.Remove(tmp)
	return nil
}

func requireSameWorkState(expected, actual WorkState) error {
	if expected != actual {
		return Refuse("resume-state-changed")
	}
	return nil
}

func hashFileNoFollow(path string) ([]byte, error) {
	fd, ok := noFollowOpenInside(path, filepath.Dir(path))
	if !ok {
		return nil, Refuse("resume-ineligible")
	}
	file := os.NewFile(uintptr(fd), path)
	defer func() { _ = file.Close() }()
	raw := make([]byte, fileReadCap+1)
	n, err := file.Read(raw)
	if err != nil && n == 0 {
		return nil, Refuse("resume-ineligible")
	}
	if n > fileReadCap {
		return nil, Refuse("resume-ineligible")
	}
	return raw[:n], nil
}

func hashText(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
}

func runtimeArtifact(rel string) bool {
	normalized := strings.ReplaceAll(rel, "\\", "/")
	return normalized == ".local" || strings.HasPrefix(normalized, ".local/") ||
		normalized == ".jax-os" || strings.HasPrefix(normalized, ".jax-os/")
}

func parsePorcelainZ(blob string) ([][3]string, error) {
	var entries [][3]string
	i := 0
	for i < len(blob) {
		if i+3 > len(blob) || blob[i+2] != ' ' {
			return nil, fmt.Errorf("bad porcelain entry")
		}
		xy := blob[i : i+2]
		i += 3
		end := strings.IndexByte(blob[i:], 0)
		if end < 0 {
			return nil, fmt.Errorf("bad porcelain entry")
		}
		path := blob[i : i+end]
		i += end + 1
		orig := ""
		if strings.ContainsAny(xy, "RC") {
			end = strings.IndexByte(blob[i:], 0)
			if end < 0 {
				return nil, fmt.Errorf("bad porcelain entry")
			}
			orig = blob[i : i+end]
			i += end + 1
		}
		entries = append(entries, [3]string{xy, path, orig})
	}
	return entries, nil
}

func indexMap(e *Env, worktree string) (map[string]string, error) {
	probe := e.run([]string{"git", "ls-files", "-s", "-z"}, worktree)
	if probe.Code != 0 {
		return nil, Refuse("resume-ineligible")
	}
	mapping := map[string]string{}
	for _, record := range strings.Split(probe.Stdout, "\x00") {
		if record == "" {
			continue
		}
		tab := strings.IndexByte(record, '\t')
		if tab < 0 {
			return nil, Refuse("resume-ineligible")
		}
		mapping[record[tab+1:]] = record[:tab]
	}
	return mapping, nil
}

func worktreeIdentity(full string, scanned int) (kind, mode, digest string, scannedOut int, err error) {
	info, statErr := os.Lstat(full)
	if statErr != nil {
		if os.IsNotExist(statErr) {
			return "missing", "", "", scanned, nil
		}
		return "", "", "", scanned, Refuse("resume-ineligible")
	}
	mode = fmt.Sprintf("%o", info.Mode().Perm())
	if info.Mode().IsRegular() {
		if info.Size() > fileReadCap || int(info.Size())+scanned > scanCap {
			return "", "", "", scanned, Refuse("resume-ineligible")
		}
		raw, readErr := hashFileNoFollow(full)
		if readErr != nil {
			return "", "", "", scanned, readErr
		}
		scanned += len(raw)
		if scanned > scanCap {
			return "", "", "", scanned, Refuse("resume-ineligible")
		}
		return "file", mode, hashText(string(raw)), scanned, nil
	}
	if info.Mode()&os.ModeSymlink != 0 {
		target, readErr := os.Readlink(full)
		if readErr != nil {
			return "", "", "", scanned, Refuse("resume-ineligible")
		}
		scanned += len(target)
		if scanned > scanCap {
			return "", "", "", scanned, Refuse("resume-ineligible")
		}
		return "symlink", mode, hashText(target), scanned, nil
	}
	return "", "", "", scanned, Refuse("resume-ineligible")
}

func worktreeFingerprint(e *Env, worktree string) (string, error) {
	status := e.run([]string{"git", "status", "--porcelain=v1", "-z", "--untracked-files=all"}, worktree)
	if status.Code != 0 {
		return "", Refuse("resume-ineligible")
	}
	index, err := indexMap(e, worktree)
	if err != nil {
		return "", err
	}
	entries, err := parsePorcelainZ(status.Stdout)
	if err != nil {
		return "", Refuse("resume-ineligible")
	}
	var records []string
	scanned := 0
	for _, entry := range entries {
		xy, path, orig := entry[0], entry[1], entry[2]
		if xy == "!!" || runtimeArtifact(path) || (orig != "" && runtimeArtifact(orig)) {
			continue
		}
		if strings.Contains(xy, "U") {
			return "", Refuse("resume-ineligible")
		}
		for _, rel := range []string{path, orig} {
			if rel != "" && IsSecretPath(rel) {
				return "", Refuse("secret-detected: " + rel)
			}
		}
		kind, mode, digest, scannedOut, identityErr := worktreeIdentity(filepath.Join(worktree, path), scanned)
		if identityErr != nil {
			return "", identityErr
		}
		scanned = scannedOut
		records = append(records, strings.Join([]string{xy, path, orig, index[path], kind, mode, digest}, "\x00"))
	}
	sort.Strings(records)
	var builder strings.Builder
	for _, record := range records {
		fmt.Fprintf(&builder, "%d\x00", len(record))
		builder.WriteString(record)
	}
	return hashText(builder.String()), nil
}

// CaptureWorkState captures HEAD, the plan digest and the worktree fingerprint.
func CaptureWorkState(e *Env, worktree, planPath string) (WorkState, error) {
	head := e.run([]string{"git", "rev-parse", "--verify", "HEAD^{commit}"}, worktree)
	headSHA := strings.TrimSpace(head.Stdout)
	if head.Code != 0 || !isHexSHA(headSHA) {
		return WorkState{}, Refuse("resume-ineligible")
	}
	planRaw, err := hashFileNoFollow(planPath)
	if err != nil {
		return WorkState{}, err
	}
	fingerprint, err := worktreeFingerprint(e, worktree)
	if err != nil {
		return WorkState{}, err
	}
	return WorkState{Head: headSHA, PlanSHA256: hashText(string(planRaw)), Fingerprint: fingerprint}, nil
}

// worktreeClaimRetry retries EWOULDBLOCK contention for a bounded window.
func worktreeClaimRetry(e *Env, controlRepo, worktree string) (*configedit.LockClaim, error) {
	retry := e.WorkerLockRetry
	if retry <= 0 {
		retry = 2 * time.Second
	}
	backoff := e.WorkerLockBackoff
	if backoff <= 0 {
		backoff = 50 * time.Millisecond
	}
	deadline := time.Now().Add(retry)
	for {
		claim, err := worktreeClaim(controlRepo, worktree)
		if err == nil {
			return claim, nil
		}
		code := ""
		if refusal, ok := asRefusal(err); ok {
			code = refusal.Code
		} else if mapped, ok := configedit.CodeOf(err); ok {
			code = mapped
		}
		if code != "agent-settings-permissions" || !time.Now().Before(deadline) {
			return nil, Refuse(code)
		}
		e.sleep(backoff)
	}
}

// persistResumeCheckpoint writes the retry checkpoint for a managed builder run.
func persistResumeCheckpoint(e *Env, manifest map[string]any, controlRepo, worktree string, payload map[string]any) {
	if strValue(manifest, "requested_profile") == "" {
		return
	}
	planPath := strValue(manifest, "plan_path")
	if planPath == "" {
		return
	}
	state, err := CaptureWorkState(e, worktree, planPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			e.printLine("checkpoint: %s\n", refusal.Code)
		} else {
			e.printLine("checkpoint: error\n")
		}
		return
	}
	runID := strValue(manifest, "run_id")
	branch := strValue(manifest, "target")
	if branch == "" {
		branch = strValue(manifest, "branch")
	}
	rootID := strValue(manifest, "root_build_run_id")
	if rootID == "" {
		rootID = runID
	}
	checkpoint := ResumeCheckpoint{
		Version: checkpointVersion, RunID: runID, RootBuildRunID: rootID,
		Repo: controlRepo, Worktree: worktree, Branch: branch,
		Base: strValue(manifest, "base_sha"), Outcome: strValue(payload, "result"),
		PlanRevision: state.PlanSHA256, WorkState: state,
	}
	if err := writeCheckpoint(checkpointPath(controlRepo, runID), checkpoint); err != nil {
		e.printLine("checkpoint: %s\n", bound(err.Error(), 200))
	}
}
