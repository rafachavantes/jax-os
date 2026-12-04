package workers

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

const (
	resumeFileReadCap = 16 << 20
	resumeScanCap     = 64 << 20
)

var errResumeIneligible = errors.New("resume-ineligible")

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// persistResumeCheckpoint mirrors jaxflow_workerkit's helper: only managed
// builder manifests (requested_profile + plan_path) get a checkpoint, and an
// existing file is never overwritten.
func (w *workflowPoll) persistResumeCheckpoint(ctx context.Context, repo, runDir, runID string, manifest, payload map[string]any) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if requested, ok := manifest["requested_profile"]; !ok || requested == nil || requested == "" {
		return nil
	}
	planPath, ok := manifest["plan_path"].(string)
	if !ok || planPath == "" {
		return nil
	}
	worktree, ok := manifest["worktree"].(string)
	if !ok || worktree == "" {
		return nil
	}
	state, err := w.captureWorkState(ctx, worktree, planPath)
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	branch, _ := manifest["target"].(string)
	if branch == "" {
		branch, _ = manifest["branch"].(string)
	}
	base, _ := manifest["base_sha"].(string)
	rootRunID, _ := manifest["root_build_run_id"].(string)
	if rootRunID == "" {
		rootRunID = runID
	}
	checkpoint := map[string]any{
		"version":           1,
		"run_id":            runID,
		"root_build_run_id": rootRunID,
		"repo":              repo,
		"worktree":          worktree,
		"branch":            branch,
		"base":              base,
		"outcome":           payload["result"],
		"plan_revision":     state["plan_sha256"],
		"work_state":        state,
	}
	raw, err := json.Marshal(checkpoint)
	if err != nil {
		return err
	}
	path := filepath.Join(runDir, "resume-checkpoint.json")
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL|unix.O_NOFOLLOW, 0o600)
	if err != nil {
		if errors.Is(err, os.ErrExist) {
			return nil
		}
		return err
	}
	if _, err := file.Write(raw); err != nil {
		_ = file.Close()
		_ = os.Remove(path)
		return err
	}
	return file.Close()
}

func (w *workflowPoll) captureWorkState(ctx context.Context, worktree, planPath string) (map[string]any, error) {
	head, ok := w.gitRaw(ctx, worktree, "rev-parse", "--verify", "HEAD^{commit}")
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !ok || !sha40Re.MatchString(strings.TrimSpace(head)) {
		return nil, errResumeIneligible
	}
	planBytes, ok := readNoFollow(planPath)
	if !ok {
		return nil, errResumeIneligible
	}
	fingerprint, err := w.worktreeFingerprint(ctx, worktree)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"head":        strings.TrimSpace(head),
		"plan_sha256": sha256Hex(planBytes),
		"fingerprint": fingerprint,
	}, nil
}

func (w *workflowPoll) gitRaw(ctx context.Context, dir string, args ...string) (string, bool) {
	callCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	result, err := w.runner().Run(callCtx, host.Command{
		Name: "git", Args: args, Dir: dir, Timeout: 10 * time.Second, MaxBytes: 64 << 20,
	})
	if err != nil || result.ExitCode != 0 {
		return "", false
	}
	return result.Stdout, true
}

func (w *workflowPoll) worktreeFingerprint(ctx context.Context, worktree string) (string, error) {
	status, ok := w.gitRaw(ctx, worktree, "status", "--porcelain=v1", "-z", "--untracked-files=all")
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if !ok {
		return "", errResumeIneligible
	}
	indexRaw, ok := w.gitRaw(ctx, worktree, "ls-files", "-s", "-z")
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if !ok {
		return "", errResumeIneligible
	}
	index, err := parseIndexMap(indexRaw)
	if err != nil {
		return "", err
	}
	entries, err := parsePorcelainZ(status)
	if err != nil {
		return "", err
	}
	scanned := int64(0)
	records := make([][]byte, 0, len(entries))
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if entry.xy == "!!" || runtimeArtifact(entry.path) || (entry.orig != "" && runtimeArtifact(entry.orig)) {
			continue
		}
		if unmerged(entry.xy) {
			return "", errResumeIneligible
		}
		for _, rel := range []string{entry.path, entry.orig} {
			if rel != "" && secretPath(rel) {
				return "", errResumeIneligible
			}
		}
		idx, present := index[entry.path]
		if present && (idx[0] == "160000" || idx[2] != "0") {
			return "", errResumeIneligible
		}
		worktype, workmode, digest, err := worktreeIdentity(filepath.Join(worktree, entry.path), &scanned)
		if err != nil {
			return "", err
		}
		idxMode, idxBlob, idxStage := "", "", ""
		if present {
			idxMode, idxBlob, idxStage = idx[0], idx[1], idx[2]
		}
		record := strings.Join([]string{
			entry.xy, entry.path, entry.orig, idxMode, idxBlob, idxStage, worktype, workmode, digest,
		}, "\x00")
		records = append(records, []byte(record))
	}
	sort.Slice(records, func(i, j int) bool { return string(records[i]) < string(records[j]) })
	hasher := sha256.New()
	for _, record := range records {
		_, _ = fmt.Fprintf(hasher, "%d\x00", len(record))
		_, _ = hasher.Write(record)
	}
	return hex.EncodeToString(hasher.Sum(nil)), nil
}

type porcelainEntry struct {
	xy, path, orig string
}

func parsePorcelainZ(blob string) ([]porcelainEntry, error) {
	entries := make([]porcelainEntry, 0)
	i := 0
	for i < len(blob) {
		if i+3 > len(blob) || blob[i+2] != ' ' {
			return nil, errResumeIneligible
		}
		xy := blob[i : i+2]
		i += 3
		end := strings.IndexByte(blob[i:], 0)
		if end < 0 {
			return nil, errResumeIneligible
		}
		path := blob[i : i+end]
		i += end + 1
		orig := ""
		if strings.ContainsAny(xy, "RC") {
			end = strings.IndexByte(blob[i:], 0)
			if end < 0 {
				return nil, errResumeIneligible
			}
			orig = blob[i : i+end]
			i += end + 1
		}
		entries = append(entries, porcelainEntry{xy: xy, path: path, orig: orig})
	}
	return entries, nil
}

func parseIndexMap(blob string) (map[string][3]string, error) {
	mapping := make(map[string][3]string)
	i := 0
	for i < len(blob) {
		end := strings.IndexByte(blob[i:], 0)
		if end < 0 {
			return nil, errResumeIneligible
		}
		record := blob[i : i+end]
		i += end + 1
		tab := strings.IndexByte(record, '\t')
		if tab < 0 {
			return nil, errResumeIneligible
		}
		meta := strings.Split(record[:tab], " ")
		if len(meta) != 3 {
			return nil, errResumeIneligible
		}
		mapping[record[tab+1:]] = [3]string{meta[0], meta[1], meta[2]}
	}
	return mapping, nil
}

func unmerged(xy string) bool {
	switch xy {
	case "DD", "AU", "UD", "UA", "DU", "AA", "UU":
		return true
	}
	return strings.Contains(xy, "U")
}

func runtimeArtifact(rel string) bool {
	rel = strings.ReplaceAll(rel, "\\", "/")
	return rel == ".local" || strings.HasPrefix(rel, ".local/") ||
		rel == ".jax-os" || strings.HasPrefix(rel, ".jax-os/")
}

func secretPath(rel string) bool {
	base := strings.ToLower(filepath.Base(rel))
	switch base {
	case ".env.example", ".env.sample", ".env.template":
		return false
	}
	if strings.HasPrefix(base, ".env") {
		return true
	}
	if strings.HasSuffix(base, ".pem") || strings.HasSuffix(base, ".key") {
		return true
	}
	if strings.HasPrefix(base, "id_rsa") || strings.HasPrefix(base, "id_ed25519") {
		return true
	}
	return strings.Contains(base, "credentials") || strings.Contains(base, "secret")
}

func worktreeIdentity(full string, scanned *int64) (string, string, string, error) {
	info, err := os.Lstat(full)
	if errors.Is(err, os.ErrNotExist) {
		return "missing", "", "", nil
	}
	if err != nil {
		return "", "", "", errResumeIneligible
	}
	mode := fmt.Sprintf("%o", info.Mode().Perm())
	if info.Mode().IsRegular() {
		if info.Size() > resumeFileReadCap || *scanned+info.Size() > resumeScanCap {
			return "", "", "", errResumeIneligible
		}
		fd, err := unix.Open(full, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
		if err != nil {
			return "", "", "", errResumeIneligible
		}
		file := os.NewFile(uintptr(fd), full)
		data, readErr := io.ReadAll(io.LimitReader(file, resumeFileReadCap+1))
		_ = file.Close()
		if readErr != nil || len(data) > resumeFileReadCap {
			return "", "", "", errResumeIneligible
		}
		*scanned += int64(len(data))
		if *scanned > resumeScanCap {
			return "", "", "", errResumeIneligible
		}
		if core.RedactSecrets(string(data)) != string(data) {
			return "", "", "", errResumeIneligible
		}
		return "file", mode, sha256Hex(data), nil
	}
	if info.Mode()&os.ModeSymlink != 0 {
		target, err := os.Readlink(full)
		if err != nil {
			return "", "", "", errResumeIneligible
		}
		raw := []byte(target)
		*scanned += int64(len(raw))
		if *scanned > resumeScanCap {
			return "", "", "", errResumeIneligible
		}
		return "symlink", mode, sha256Hex(raw), nil
	}
	return "", "", "", errResumeIneligible
}
