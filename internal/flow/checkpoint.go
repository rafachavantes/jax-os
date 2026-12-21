package flow

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const checkpointRefPrefix = "refs/jaxos/checkpoints/"

const checkpointMaxSeq = 999999

const checkpointRestoreHint = "hint: run jaxflow checkpoint list <run_id> and copy a commit ID"

var (
	checkpointSeqRe     = regexp.MustCompile(`^[1-9][0-9]{0,5}$`)
	checkpointFullRefRe = regexp.MustCompile(`^refs/jaxos/checkpoints/([A-Za-z0-9._-]+)/([1-9][0-9]{0,5})$`)
)

func gitDirResolved(e *Env, dir string) (string, bool) {
	probe := e.run([]string{"git", "rev-parse", "--git-dir"}, dir)
	return resolveGitPathOutput(dir, probe)
}

func gitPathResolved(e *Env, dir, rel string) (string, bool) {
	probe := e.run([]string{"git", "rev-parse", "--git-path", rel}, dir)
	return resolveGitPathOutput(dir, probe)
}

func isAbsentOnDisk(err error) bool {
	return os.IsNotExist(err) || errors.Is(err, syscall.ENOTDIR)
}

// validateGitDirsContained verifies that the control repo, its lock path, the
// linked worktree, and every resolved git directory stay inside the allowlist.
func validateGitDirsContained(e *Env, allowlistRoot, repo, worktree string, requireLocks bool, failCode string) error {
	if repo == "" || allowlistRoot == "" || !Contained(repo, allowlistRoot) {
		return Refuse("path-outside-allowlist")
	}
	if requireLocks {
		if !Contained(filepath.Join(repo, ".local"), repo) ||
			!Contained(filepath.Join(repo, ".local", "runs", "locks"), repo) {
			return Refuse("path-outside-allowlist")
		}
	}
	if worktree != "" && !Contained(worktree, allowlistRoot) {
		return Refuse("path-outside-allowlist")
	}
	repoGit, ok := gitDirResolved(e, repo)
	if !ok {
		return Refuse(failCode)
	}
	repoCommon, ok := gitCommonDir(e, repo)
	if !ok {
		return Refuse(failCode)
	}
	repoObjects, ok := gitPathResolved(e, repo, "objects")
	if !ok {
		return Refuse(failCode)
	}
	repoRefs, ok := gitPathResolved(e, repo, "refs/jaxos/checkpoints")
	if !ok {
		return Refuse(failCode)
	}
	if !Contained(repoGit, allowlistRoot) || !Contained(repoCommon, allowlistRoot) ||
		!Contained(repoObjects, allowlistRoot) || !Contained(repoRefs, allowlistRoot) {
		return Refuse("path-outside-allowlist")
	}
	if worktree != "" {
		wtGit, ok := gitDirResolved(e, worktree)
		if !ok {
			return Refuse(failCode)
		}
		wtCommon, ok := gitCommonDir(e, worktree)
		if !ok || wtCommon != repoCommon {
			return Refuse(failCode)
		}
		wtObjects, ok := gitPathResolved(e, worktree, "objects")
		if !ok {
			return Refuse(failCode)
		}
		wtIndex, ok := gitPathResolved(e, worktree, "index")
		if !ok {
			return Refuse(failCode)
		}
		if !Contained(wtGit, allowlistRoot) || !Contained(wtCommon, allowlistRoot) ||
			!Contained(wtObjects, allowlistRoot) || !Contained(wtIndex, allowlistRoot) {
			return Refuse("path-outside-allowlist")
		}
	}
	return nil
}

func checkUnsupportedIndexFlags(e *Env, worktree, failCode string) error {
	probe := e.runWithEnv([]string{"git", "ls-files", "-v", "-z"}, worktree,
		[]string{"GIT_OPTIONAL_LOCKS=0"}, nil)
	if probe.Code != 0 {
		return Refuse(failCode)
	}
	for _, record := range strings.Split(probe.Stdout, "\x00") {
		if record == "" {
			continue
		}
		if len(record) < 3 || record[1] != ' ' {
			return Refuse(failCode)
		}
		tag := record[0]
		filePath := record[2:]
		if (tag >= 'a' && tag <= 'z') || tag == 'S' {
			return Refuse(failCode, fmt.Sprintf("hint: unsupported index flag %q on %s", tag, filePath))
		}
	}
	return nil
}

func checkIgnoredPaths(e *Env, worktree string, paths []string) (map[string]bool, error) {
	if len(paths) == 0 {
		return map[string]bool{}, nil
	}
	var stdin strings.Builder
	for _, item := range paths {
		// git check-ignore rejects --literal-pathspecs; prefixing "./" prevents
		// git from parsing a leading ":" (e.g. ":(draft).txt") as pathspec magic.
		stdin.WriteString("./")
		stdin.WriteString(item)
		stdin.WriteByte(0)
	}
	probe := e.runWithEnv([]string{"git", "check-ignore", "--no-index", "-z", "--stdin"}, worktree,
		[]string{"GIT_OPTIONAL_LOCKS=0"}, []byte(stdin.String()))
	switch probe.Code {
	case 0:
		ignored := map[string]bool{}
		for _, record := range strings.Split(probe.Stdout, "\x00") {
			if record != "" {
				ignored[strings.TrimPrefix(record, "./")] = true
			}
		}
		return ignored, nil
	case 1:
		return map[string]bool{}, nil
	default:
		return nil, fmt.Errorf("git check-ignore exited %d", probe.Code)
	}
}

type checkpointRefMeta struct {
	Ref       string
	CommitSHA string
	Seq       int
	Timestamp string
	Stage     string
	RunID     string
	HeadSHA   string
}

func listCheckpointRefs(e *Env, repo, rootID string) ([]checkpointRefMeta, error) {
	format := "%(refname)%00%(objectname)%00%(symref)%00%(committerdate:iso-strict)%00" +
		"%(trailers:key=Jaxos-Stage,valueonly,separator= )%00" +
		"%(trailers:key=Jaxos-Run-Id,valueonly,separator= )%00" +
		"%(trailers:key=Jaxos-Head-Sha,valueonly,separator= )"
	probe := e.run([]string{"git", "for-each-ref", "--format=" + format, checkpointRefPrefix + rootID + "/"}, repo)
	if probe.Code != 0 {
		return nil, fmt.Errorf("git for-each-ref exited %d", probe.Code)
	}
	var out []checkpointRefMeta
	for _, line := range strings.Split(probe.Stdout, "\n") {
		if line == "" {
			continue
		}
		fields := strings.SplitN(line, "\x00", 7)
		if len(fields) != 7 {
			continue
		}
		if fields[2] != "" {
			continue
		}
		seqText := fields[0][strings.LastIndexByte(fields[0], '/')+1:]
		if !checkpointSeqRe.MatchString(seqText) {
			continue
		}
		seq, err := strconv.Atoi(seqText)
		if err != nil {
			continue
		}
		out = append(out, checkpointRefMeta{
			Ref:       fields[0],
			CommitSHA: fields[1],
			Seq:       seq,
			Timestamp: fields[3],
			Stage:     strings.TrimSpace(fields[4]),
			RunID:     strings.TrimSpace(fields[5]),
			HeadSHA:   strings.TrimSpace(fields[6]),
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Seq < out[j].Seq })
	return out, nil
}

type checkpointCaptureOpts struct {
	ControlRepo string
	Worktree    string
	RootRunID   string
	RunID       string
	Branch      string
	BaseSHA     string
	Stage       string
	ClaimHeld   bool
}

func nulJoin(items []string) []byte {
	var builder strings.Builder
	for _, item := range items {
		builder.WriteString(item)
		builder.WriteByte(0)
	}
	return []byte(builder.String())
}

func captureCheckpoint(e *Env, opts checkpointCaptureOpts) (string, string, error) {
	if err := validateGitDirsContained(e, e.AllowlistRoot, opts.ControlRepo, opts.Worktree, true, "checkpoint-capture-failed"); err != nil {
		return "", "", err
	}
	if !opts.ClaimHeld {
		claim, err := worktreeClaim(opts.ControlRepo, opts.Worktree)
		if err != nil {
			return "", "", err
		}
		defer func() { _ = claim.Close() }()
	}
	headProbe := e.runWithEnv([]string{"git", "rev-parse", "--verify", "HEAD^{commit}"}, opts.Worktree,
		[]string{"GIT_OPTIONAL_LOCKS=0"}, nil)
	headSHA := strings.TrimSpace(headProbe.Stdout)
	if headProbe.Code != 0 || !isHexSHA(headSHA) {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	if err := checkUnsupportedIndexFlags(e, opts.Worktree, "checkpoint-capture-failed"); err != nil {
		return "", "", err
	}
	treeProbe := e.runWithEnv([]string{"git", "ls-tree", "-r", "-z", "--name-only", headSHA}, opts.Worktree,
		[]string{"GIT_OPTIONAL_LOCKS=0"}, nil)
	if treeProbe.Code != 0 {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	headPaths := map[string]bool{}
	for _, headPath := range strings.Split(treeProbe.Stdout, "\x00") {
		if headPath != "" {
			headPaths[headPath] = true
		}
	}
	existing, err := listCheckpointRefs(e, opts.ControlRepo, opts.RootRunID)
	if err != nil {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	seq := 0
	for _, entry := range existing {
		if entry.Seq > seq {
			seq = entry.Seq
		}
	}
	seq++
	if seq > checkpointMaxSeq {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	tmpDir, err := os.MkdirTemp("", "jaxos-ckpt-*")
	if err != nil {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	_ = os.Chmod(tmpDir, 0o700)
	defer func() { _ = os.RemoveAll(tmpDir) }()
	indexEnv := []string{"GIT_INDEX_FILE=" + filepath.Join(tmpDir, "index")}
	if probe := e.runWithEnv([]string{"git", "read-tree", "HEAD"}, opts.Worktree, indexEnv, nil); probe.Code != 0 {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	statusProbe := e.runWithEnv([]string{"git", "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames"},
		opts.Worktree, []string{"GIT_OPTIONAL_LOCKS=0"}, nil)
	if statusProbe.Code != 0 {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	entries, err := parsePorcelainZ(statusProbe.Stdout)
	if err != nil {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	var toRemove, toAdd []string
	absentFromHeadAdded := map[string]bool{}
	for _, entry := range entries {
		xy, filePath := entry[0], entry[1]
		x, y := xy[0], xy[1]
		if (x == '!' && y == '!') || runtimeArtifact(filePath) {
			continue
		}
		if IsSecretPath(filePath) && ((x == '?' && y == '?') || !headPaths[filePath]) {
			continue
		}
		if x == 'D' && y == ' ' {
			toRemove = append(toRemove, filePath)
			continue
		}
		info, statErr := os.Lstat(filepath.Join(opts.Worktree, filePath))
		if isAbsentOnDisk(statErr) {
			toRemove = append(toRemove, filePath)
			continue
		}
		if statErr != nil {
			return "", "", Refuse("checkpoint-capture-failed", "hint: "+bound(statErr.Error(), 200))
		}
		if info.IsDir() {
			if x != '?' || y != '?' {
				toRemove = append(toRemove, filePath)
			}
			continue
		}
		if info.Mode().IsRegular() || info.Mode()&os.ModeSymlink != 0 {
			toAdd = append(toAdd, filePath)
			if !headPaths[filePath] {
				absentFromHeadAdded[filePath] = true
			}
			continue
		}
		if x != '?' || y != '?' {
			return "", "", Refuse("checkpoint-capture-failed", "hint: unsupported tracked file type: "+filePath)
		}
	}
	if len(absentFromHeadAdded) > 0 {
		candidates := make([]string, 0, len(absentFromHeadAdded))
		for item := range absentFromHeadAdded {
			candidates = append(candidates, item)
		}
		sort.Strings(candidates)
		ignored, ignoredErr := checkIgnoredPaths(e, opts.Worktree, candidates)
		if ignoredErr != nil {
			return "", "", Refuse("checkpoint-capture-failed", "hint: "+bound(ignoredErr.Error(), 200))
		}
		filtered := toAdd[:0]
		for _, item := range toAdd {
			if ignored[item] {
				continue
			}
			filtered = append(filtered, item)
		}
		toAdd = filtered
	}
	if len(toRemove) > 0 {
		probe := e.runWithEnv([]string{"git", "update-index", "--force-remove", "-z", "--stdin"}, opts.Worktree,
			indexEnv, nulJoin(toRemove))
		if probe.Code != 0 {
			return "", "", Refuse("checkpoint-capture-failed")
		}
	}
	if len(toAdd) > 0 {
		probe := e.runWithEnv([]string{"git", "--literal-pathspecs", "add", "--pathspec-from-file=-", "--pathspec-file-nul"},
			opts.Worktree, indexEnv, nulJoin(toAdd))
		if probe.Code != 0 {
			return "", "", Refuse("checkpoint-capture-failed")
		}
	}
	if probe := e.runWithEnv([]string{"git", "rm", "--cached", "-rf", "--ignore-unmatch", "-q", "--", ".local", ".jax-os"},
		opts.Worktree, indexEnv, nil); probe.Code != 0 {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	treeSHAProbe := e.runWithEnv([]string{"git", "write-tree"}, opts.Worktree, indexEnv, nil)
	treeSHA := strings.TrimSpace(treeSHAProbe.Stdout)
	if treeSHAProbe.Code != 0 || !isHexSHA(treeSHA) {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	timestamp := e.now().UTC().Format(time.RFC3339)
	message := fmt.Sprintf("jaxos checkpoint %d (%s)\n\n", seq, opts.Stage) +
		"Jaxos-Checkpoint-Version: 1\n" +
		"Jaxos-Root-Run-Id: " + opts.RootRunID + "\n" +
		"Jaxos-Run-Id: " + opts.RunID + "\n" +
		"Jaxos-Stage: " + opts.Stage + "\n" +
		"Jaxos-Branch: " + opts.Branch + "\n" +
		"Jaxos-Base-Sha: " + opts.BaseSHA + "\n" +
		"Jaxos-Head-Sha: " + headSHA + "\n"
	commitEnv := []string{
		"GIT_AUTHOR_NAME=jaxos", "GIT_AUTHOR_EMAIL=jaxos@local",
		"GIT_COMMITTER_NAME=jaxos", "GIT_COMMITTER_EMAIL=jaxos@local",
		"GIT_AUTHOR_DATE=" + timestamp, "GIT_COMMITTER_DATE=" + timestamp,
	}
	commitProbe := e.runWithEnv([]string{"git", "-c", "commit.gpgsign=false", "commit-tree", treeSHA, "-p", headSHA, "-m", message},
		opts.ControlRepo, commitEnv, nil)
	commitSHA := strings.TrimSpace(commitProbe.Stdout)
	if commitProbe.Code != 0 || !isHexSHA(commitSHA) {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	ref := fmt.Sprintf("%s%s/%d", checkpointRefPrefix, opts.RootRunID, seq)
	zeroOID := strings.Repeat("0", len(headSHA))
	if probe := e.run([]string{"git", "update-ref", "--no-deref", ref, commitSHA, zeroOID}, opts.ControlRepo); probe.Code != 0 {
		return "", "", Refuse("checkpoint-capture-failed")
	}
	return ref, commitSHA, nil
}

// captureCheckpointBestEffort snapshots a builder attempt without ever failing
// the caller: errors are logged to stderr and only.
func captureCheckpointBestEffort(e *Env, manifest map[string]any, controlRepo, worktree string, claimHeld bool) {
	runID := strValue(manifest, "run_id")
	rootID := strValue(manifest, "root_build_run_id")
	if rootID == "" {
		rootID = runID
	}
	branch := strValue(manifest, "target")
	if branch == "" {
		branch = strValue(manifest, "branch")
	}
	if runID == "" || rootID == "" {
		return
	}
	_, _, err := captureCheckpoint(e, checkpointCaptureOpts{
		ControlRepo: controlRepo, Worktree: worktree, RootRunID: rootID, RunID: runID,
		Branch: branch, BaseSHA: strValue(manifest, "base_sha"), Stage: "post", ClaimHeld: claimHeld,
	})
	if err != nil {
		e.printErr("checkpoint-ref: %v\n", err)
	}
}

// ensureNoActiveBuilderRuns refuses when the ledger or tmux shows any live
// builder attempt for the run or for its branch.
func ensureNoActiveBuilderRuns(e *Env, project, repo, branch, runID string) error {
	l, err := openRO(e.DBPath)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return refusal
		}
		return Refuse("checkpoint-run-active")
	}
	defer func() { _ = l.Close() }()
	started, finished, _, rowsErr := l.BuilderRunRows(runID)
	if rowsErr != nil {
		if refusal, ok := asRefusal(rowsErr); ok {
			return refusal
		}
		return Refuse("checkpoint-run-active")
	}
	sessions := map[string]bool{}
	if started != nil {
		if finished == nil {
			return Refuse("checkpoint-run-active")
		}
		if session := strValue(started, "session"); session != "" {
			sessions[session] = true
		}
	}
	attempts, err := l.ListBuilderAttempts(project, repo, branch)
	if err != nil {
		return Refuse("checkpoint-run-active")
	}
	for _, attempt := range attempts {
		if !attempt.Finished {
			return Refuse("checkpoint-run-active")
		}
		if attempt.Session != "" {
			sessions[attempt.Session] = true
		}
	}
	names := make([]string, 0, len(sessions))
	for session := range sessions {
		names = append(names, session)
	}
	sort.Strings(names)
	for _, session := range names {
		probe := e.run([]string{"tmux", "has-session", "-t", "=" + session}, "")
		if probe.Code == 0 {
			return Refuse("checkpoint-run-active")
		}
		lowered := strings.ToLower(probe.Stderr)
		if probe.Code == 1 {
			if strings.Contains(lowered, "can't find session") ||
				strings.Contains(lowered, "no server running") ||
				(strings.Contains(lowered, "no such file or directory") && !strings.Contains(lowered, "permission denied")) {
				continue
			}
		}
		return Refuse("checkpoint-run-active")
	}
	return nil
}
