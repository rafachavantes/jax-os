package flow

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

// --- restore -----------------------------------------------------------------

type CheckpointRestoreResult struct {
	RootRunID string `json:"root_run_id"`
	Ref       string `json:"ref"`
	CommitSHA string `json:"commit_sha"`
	Worktree  string `json:"worktree"`
	Branch    string `json:"branch"`
}

func validTreePath(rel string) bool {
	if rel == "" || strings.Contains(rel, "\\") || filepath.IsAbs(rel) || path.Clean(rel) != rel {
		return false
	}
	if runtimeArtifact(rel) {
		return false
	}
	for _, part := range strings.Split(rel, "/") {
		if part == ".." || part == "." || part == ".git" {
			return false
		}
	}
	return true
}

func pathIsAncestor(ancestor, candidate string) bool {
	return strings.HasPrefix(candidate, ancestor+"/")
}

func hasSymlinkAncestor(worktree, rel string) bool {
	parent := path.Dir(rel)
	if parent == "." || parent == "" {
		return false
	}
	current := worktree
	for _, part := range strings.Split(parent, "/") {
		current = filepath.Join(current, part)
		info, err := os.Lstat(current)
		if err != nil {
			return false
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return true
		}
	}
	return false
}

func readTargetTree(e *Env, controlRepo, commitSHA, failConflictCode, failInvalidCode string) (map[string]bool, error) {
	probe := e.runWithEnv([]string{"git", "ls-tree", "-r", "-z", commitSHA}, controlRepo,
		[]string{"GIT_OPTIONAL_LOCKS=0"}, nil)
	if probe.Code != 0 {
		return nil, Refuse(failInvalidCode)
	}
	targetPaths := map[string]bool{}
	for _, record := range strings.Split(probe.Stdout, "\x00") {
		if record == "" {
			continue
		}
		tab := strings.IndexByte(record, '\t')
		if tab < 0 {
			return nil, Refuse(failInvalidCode)
		}
		meta := strings.Fields(record[:tab])
		if len(meta) != 3 {
			return nil, Refuse(failInvalidCode)
		}
		mode, filePath := meta[0], record[tab+1:]
		if mode == "160000" {
			return nil, Refuse(failConflictCode)
		}
		if !validTreePath(filePath) {
			return nil, Refuse(failInvalidCode)
		}
		targetPaths[filePath] = true
	}
	return targetPaths, nil
}

func readIndexPaths(e *Env, worktree, failConflictCode, failInvalidCode string) ([]string, error) {
	probe := e.runWithEnv([]string{"git", "ls-files", "--stage", "-z"}, worktree,
		[]string{"GIT_OPTIONAL_LOCKS=0"}, nil)
	if probe.Code != 0 {
		return nil, Refuse(failInvalidCode)
	}
	var tracked []string
	seen := map[string]bool{}
	for _, record := range strings.Split(probe.Stdout, "\x00") {
		if record == "" {
			continue
		}
		tab := strings.IndexByte(record, '\t')
		if tab < 0 {
			return nil, Refuse(failInvalidCode)
		}
		meta := strings.Fields(record[:tab])
		if len(meta) != 3 {
			return nil, Refuse(failInvalidCode)
		}
		if meta[0] == "160000" {
			return nil, Refuse(failConflictCode)
		}
		filePath := record[tab+1:]
		if seen[filePath] {
			continue
		}
		seen[filePath] = true
		tracked = append(tracked, filePath)
	}
	return tracked, nil
}

func readHeadPaths(e *Env, worktree, failCode string) (map[string]bool, error) {
	probe := e.runWithEnv([]string{"git", "ls-tree", "-r", "-z", "--name-only", "HEAD"}, worktree,
		[]string{"GIT_OPTIONAL_LOCKS=0"}, nil)
	if probe.Code != 0 {
		return nil, Refuse(failCode)
	}
	headPaths := map[string]bool{}
	for _, headPath := range strings.Split(probe.Stdout, "\x00") {
		if headPath != "" {
			headPaths[headPath] = true
		}
	}
	return headPaths, nil
}

func removeEmptyParents(worktree, rel string) {
	root := ResolveLoose(worktree)
	dir := filepath.Dir(filepath.Join(worktree, rel))
	for {
		if ResolveLoose(dir) == root || !Contained(dir, worktree) {
			return
		}
		info, err := os.Lstat(dir)
		if err != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
			return
		}
		entries, readErr := os.ReadDir(dir)
		if readErr != nil || len(entries) != 0 {
			return
		}
		if removeErr := os.Remove(dir); removeErr != nil {
			return
		}
		dir = filepath.Dir(dir)
	}
}

// resolveRestoreCheckpoint matches a full commit ID exactly against the run's
// own checkpoint refs; sequence numbers and prefixes never resolve.
func resolveRestoreCheckpoint(entries []checkpointRefMeta, id string) (checkpointRefMeta, error) {
	for _, entry := range entries {
		if entry.CommitSHA == id {
			return entry, nil
		}
	}
	return checkpointRefMeta{}, Refuse("checkpoint-not-found", checkpointRestoreHint)
}

// RestoreCheckpoint rewrites the registered worktree of a finished builder run
// to the tree of one of its checkpoints without moving HEAD or the real index
// away from HEAD. Every error before the first filesystem write is a *Refusal.
func RestoreCheckpoint(e *Env, runID, ref string) (CheckpointRestoreResult, error) {
	if !core.RunIDRe.MatchString(runID) {
		return CheckpointRestoreResult{}, Refuse("run-id-invalid")
	}
	if !ValidCheckpointCommitID(ref) {
		return CheckpointRestoreResult{}, Refuse("checkpoint-ref-invalid", checkpointRestoreHint)
	}
	l, err := openRO(e.DBPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return CheckpointRestoreResult{}, refusal
		}
		return CheckpointRestoreResult{}, Refuse("unknown-run")
	}
	started, _, project, rowsErr := l.BuilderRunRows(runID)
	_ = l.Close()
	if rowsErr != nil {
		if refusal, ok := asRefusal(rowsErr); ok {
			return CheckpointRestoreResult{}, refusal
		}
	}
	if rowsErr != nil || started == nil {
		return CheckpointRestoreResult{}, Refuse("unknown-run")
	}
	controlRepo := strValue(started, "repo")
	branch := strValue(started, "target")
	if branch == "" {
		branch = strValue(started, "branch")
	}
	rootID := strValue(started, "root_build_run_id")
	if rootID == "" {
		rootID = runID
	}
	if controlRepo == "" || branch == "" {
		return CheckpointRestoreResult{}, Refuse("unknown-run")
	}
	worktree := branchWorktreePath(e.AllowlistRoot, project, branch, true)
	if err := validateGitDirsContained(e, e.AllowlistRoot, controlRepo, worktree, true, "worktree-missing"); err != nil {
		return CheckpointRestoreResult{}, err
	}
	if !isDir(worktree) || !isRegisteredWorktree(e, controlRepo, worktree, branch) {
		return CheckpointRestoreResult{}, Refuse("worktree-missing")
	}
	claim, err := worktreeClaim(controlRepo, worktree)
	if err != nil {
		return CheckpointRestoreResult{}, err
	}
	defer func() { _ = claim.Close() }()
	if err := ensureNoActiveBuilderRuns(e, project, controlRepo, branch, runID); err != nil {
		return CheckpointRestoreResult{}, err
	}
	entries, err := listCheckpointRefs(e, controlRepo, rootID)
	if err != nil {
		return CheckpointRestoreResult{}, Refuse("checkpoint-list-failed")
	}
	entry, err := resolveRestoreCheckpoint(entries, ref)
	if err != nil {
		return CheckpointRestoreResult{}, err
	}
	commitProbe := e.run([]string{"git", "rev-parse", "--verify", entry.CommitSHA + "^{commit}"}, controlRepo)
	if commitProbe.Code != 0 || !isHexSHA(strings.TrimSpace(commitProbe.Stdout)) {
		return CheckpointRestoreResult{}, Refuse("checkpoint-not-found", checkpointRestoreHint)
	}
	fullRef, commitSHA := entry.Ref, entry.CommitSHA
	if err := checkUnsupportedIndexFlags(e, worktree, "checkpoint-index-only-changes"); err != nil {
		return CheckpointRestoreResult{}, err
	}
	headPaths, err := readHeadPaths(e, worktree, "checkpoint-restore-conflict")
	if err != nil {
		return CheckpointRestoreResult{}, err
	}
	targetPaths, err := readTargetTree(e, controlRepo, commitSHA, "checkpoint-restore-conflict", "checkpoint-invalid")
	if err != nil {
		return CheckpointRestoreResult{}, err
	}
	for targetPath := range targetPaths {
		if IsSecretPath(targetPath) && !headPaths[targetPath] {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
	}
	trackedPaths, err := readIndexPaths(e, worktree, "checkpoint-restore-conflict", "checkpoint-invalid")
	if err != nil {
		return CheckpointRestoreResult{}, err
	}
	statusProbe := e.runWithEnv([]string{"git", "status", "--porcelain=v1", "-z", "--ignored=matching", "--untracked-files=all", "--no-renames"},
		worktree, []string{"GIT_OPTIONAL_LOCKS=0"}, nil)
	if statusProbe.Code != 0 {
		return CheckpointRestoreResult{}, Refuse("checkpoint-invalid")
	}
	statusEntries, err := parsePorcelainZ(statusProbe.Stdout)
	if err != nil {
		return CheckpointRestoreResult{}, Refuse("checkpoint-invalid")
	}
	protectedPaths := map[string]bool{".local": true, ".jax-os": true}
	indexedAbsentFromHead := []string{}
	for _, trackedPath := range trackedPaths {
		if !runtimeArtifact(trackedPath) && !headPaths[trackedPath] {
			indexedAbsentFromHead = append(indexedAbsentFromHead, trackedPath)
		}
	}
	var untrackedNonProtected []string
	for _, entry := range statusEntries {
		xy, entryPath := entry[0], entry[1]
		x, y := xy[0], xy[1]
		if x == 'U' || y == 'U' || (x == 'A' && y == 'A') || (x == 'D' && y == 'D') {
			return CheckpointRestoreResult{}, Refuse("checkpoint-index-only-changes")
		}
		if x != ' ' && x != '?' && x != '!' && y != ' ' {
			return CheckpointRestoreResult{}, Refuse("checkpoint-index-only-changes")
		}
		if x == 'D' && y == ' ' {
			if _, statErr := os.Lstat(filepath.Join(worktree, entryPath)); statErr == nil {
				return CheckpointRestoreResult{}, Refuse("checkpoint-index-only-changes")
			}
		}
		if x == '!' && y == '!' {
			protectedPaths[strings.TrimSuffix(entryPath, "/")] = true
			continue
		}
		if IsSecretPath(entryPath) && !headPaths[entryPath] {
			protectedPaths[entryPath] = true
			continue
		}
		if x == '?' && y == '?' && !runtimeArtifact(entryPath) {
			untrackedNonProtected = append(untrackedNonProtected, entryPath)
		}
	}
	if len(indexedAbsentFromHead) > 0 {
		sort.Strings(indexedAbsentFromHead)
		ignoredIndexed, ignoredErr := checkIgnoredPaths(e, worktree, indexedAbsentFromHead)
		if ignoredErr != nil {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
		if len(ignoredIndexed) > 0 {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
	}
	for _, entryPath := range untrackedNonProtected {
		if strings.HasSuffix(entryPath, "/") {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
		if info, statErr := os.Lstat(filepath.Join(worktree, entryPath)); statErr == nil && info.IsDir() {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
	}
	toDelete := []string{}
	toDeleteSet := map[string]bool{}
	for _, trackedPath := range trackedPaths {
		if runtimeArtifact(trackedPath) || protectedPaths[trackedPath] || targetPaths[trackedPath] {
			continue
		}
		toDelete = append(toDelete, trackedPath)
		toDeleteSet[trackedPath] = true
	}
	for _, entryPath := range untrackedNonProtected {
		if protectedPaths[entryPath] || targetPaths[entryPath] || toDeleteSet[entryPath] {
			continue
		}
		toDelete = append(toDelete, entryPath)
		toDeleteSet[entryPath] = true
	}
	for targetPath := range targetPaths {
		for protectedPath := range protectedPaths {
			if targetPath == protectedPath || pathIsAncestor(targetPath, protectedPath) || pathIsAncestor(protectedPath, targetPath) {
				return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
			}
		}
	}
	for _, entryPath := range toDelete {
		full := filepath.Join(worktree, entryPath)
		if info, statErr := os.Lstat(full); statErr == nil && info.IsDir() {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
		if !Contained(ResolveLoose(filepath.Dir(full)), ResolveLoose(worktree)) {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
		if hasSymlinkAncestor(worktree, entryPath) {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
	}
	for targetPath := range targetPaths {
		if hasSymlinkAncestor(worktree, targetPath) {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
		full := filepath.Join(worktree, targetPath)
		info, statErr := os.Lstat(full)
		if statErr != nil || !info.IsDir() {
			continue
		}
		unexpected := ""
		walkErr := filepath.WalkDir(full, func(current string, entry os.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if current == full {
				return nil
			}
			rel, relErr := filepath.Rel(worktree, current)
			if relErr != nil {
				return relErr
			}
			rel = filepath.ToSlash(rel)
			if entry.IsDir() {
				scheduled := false
				for deleted := range toDeleteSet {
					if pathIsAncestor(rel, deleted) {
						scheduled = true
						break
					}
				}
				if !scheduled {
					unexpected = rel
					return filepath.SkipAll
				}
				return nil
			}
			if !toDeleteSet[rel] {
				unexpected = rel
				return filepath.SkipAll
			}
			return nil
		})
		if walkErr != nil || unexpected != "" {
			return CheckpointRestoreResult{}, Refuse("checkpoint-restore-conflict")
		}
	}
	tmpDir, err := os.MkdirTemp("", "jaxos-ckpt-*")
	if err != nil {
		return CheckpointRestoreResult{}, Refuse("checkpoint-restore-failed")
	}
	_ = os.Chmod(tmpDir, 0o700)
	defer func() { _ = os.RemoveAll(tmpDir) }()
	indexEnv := []string{"GIT_INDEX_FILE=" + filepath.Join(tmpDir, "index")}
	if probe := e.runWithEnv([]string{"git", "read-tree", commitSHA}, worktree, indexEnv, nil); probe.Code != 0 {
		return CheckpointRestoreResult{}, Refuse("checkpoint-restore-failed")
	}

	// From the first filesystem modification onward, errors are plain errors so
	// the hub records the effect as unconfirmed.
	for _, entryPath := range toDelete {
		full := filepath.Join(worktree, entryPath)
		if !Contained(ResolveLoose(filepath.Dir(full)), ResolveLoose(worktree)) {
			return CheckpointRestoreResult{}, fmt.Errorf("refusing to remove %s outside the worktree", entryPath)
		}
		if removeErr := os.Remove(full); removeErr != nil && !isAbsentOnDisk(removeErr) {
			return CheckpointRestoreResult{}, fmt.Errorf("remove %s: %w", entryPath, removeErr)
		}
		removeEmptyParents(worktree, entryPath)
	}
	targetNames := make([]string, 0, len(targetPaths))
	for targetPath := range targetPaths {
		targetNames = append(targetNames, targetPath)
	}
	sort.Strings(targetNames)
	for _, targetPath := range targetNames {
		full := filepath.Join(worktree, targetPath)
		info, statErr := os.Lstat(full)
		if statErr != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
			continue
		}
		if entries, readErr := os.ReadDir(full); readErr == nil && len(entries) == 0 {
			if removeErr := os.Remove(full); removeErr != nil {
				return CheckpointRestoreResult{}, fmt.Errorf("remove empty directory %s: %w", targetPath, removeErr)
			}
		}
	}
	if probe := e.runWithEnv([]string{"git", "checkout-index", "-a", "-f"}, worktree, indexEnv, nil); probe.Code != 0 {
		return CheckpointRestoreResult{}, fmt.Errorf("git checkout-index failed (exit %d)", probe.Code)
	}
	if probe := e.runWithEnv([]string{"git", "read-tree", "HEAD"}, worktree, nil, nil); probe.Code != 0 {
		return CheckpointRestoreResult{}, fmt.Errorf("git read-tree HEAD failed (exit %d)", probe.Code)
	}
	return CheckpointRestoreResult{
		RootRunID: rootID, Ref: fullRef, CommitSHA: commitSHA, Worktree: worktree, Branch: branch,
	}, nil
}
