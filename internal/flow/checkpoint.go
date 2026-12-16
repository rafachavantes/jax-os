package flow

import (
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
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
	raw := strings.TrimSpace(probe.Stdout)
	if probe.Code != 0 || raw == "" {
		return "", false
	}
	found := raw
	if !filepath.IsAbs(found) {
		found = filepath.Join(dir, found)
	}
	return ResolveLoose(found), true
}

func gitPathResolved(e *Env, dir, rel string) (string, bool) {
	probe := e.run([]string{"git", "rev-parse", "--git-path", rel}, dir)
	raw := strings.TrimSpace(probe.Stdout)
	if probe.Code != 0 || raw == "" {
		return "", false
	}
	found := raw
	if !filepath.IsAbs(found) {
		found = filepath.Join(dir, found)
	}
	return ResolveLoose(found), true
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

func checkpointPruneValidated(e *Env, repo string, requireLocks bool) bool {
	if !isDir(repo) {
		return false
	}
	return validateGitDirsContained(e, e.AllowlistRoot, repo, "", requireLocks, "checkpoint-prune-failed") == nil
}

func pruneCheckpointRef(e *Env, repo, ref, oid string) {
	if !checkpointPruneValidated(e, repo, false) {
		return
	}
	e.run([]string{"git", "update-ref", "--no-deref", "-d", ref, oid}, repo)
}

func parseRefTriples(blob string) [][3]string {
	var out [][3]string
	for _, line := range strings.Split(blob, "\n") {
		if line == "" {
			continue
		}
		fields := strings.SplitN(line, "\x00", 3)
		if len(fields) != 3 || fields[0] == "" || fields[1] == "" || fields[2] != "" {
			continue
		}
		out = append(out, [3]string{fields[0], fields[1], fields[2]})
	}
	return out
}

func pruneCheckpointsByPrefix(e *Env, repo, rootID string) {
	if !checkpointPruneValidated(e, repo, false) {
		return
	}
	format := "%(refname)%00%(objectname)%00%(symref)"
	probe := e.run([]string{"git", "for-each-ref", "--format=" + format, checkpointRefPrefix + rootID + "/"}, repo)
	if probe.Code != 0 {
		return
	}
	for _, entry := range parseRefTriples(probe.Stdout) {
		e.run([]string{"git", "update-ref", "--no-deref", "-d", entry[0], entry[1]}, repo)
	}
}

func pruneCheckpointsForBranch(e *Env, repo, branch string) {
	if !checkpointPruneValidated(e, repo, false) {
		return
	}
	format := "%(refname)%00%(objectname)%00%(symref)%00%(trailers:key=Jaxos-Branch,valueonly,separator= )"
	probe := e.run([]string{"git", "for-each-ref", "--format=" + format, checkpointRefPrefix}, repo)
	if probe.Code != 0 {
		return
	}
	for _, line := range strings.Split(probe.Stdout, "\n") {
		if line == "" {
			continue
		}
		fields := strings.SplitN(line, "\x00", 4)
		if len(fields) != 4 || fields[0] == "" || fields[1] == "" || fields[2] != "" {
			continue
		}
		if strings.TrimSpace(fields[3]) != branch {
			continue
		}
		e.run([]string{"git", "update-ref", "--no-deref", "-d", fields[0], fields[1]}, repo)
	}
}

func pruneCheckpointsForRun(e *Env, repo, rootID, runID string) {
	if !checkpointPruneValidated(e, repo, false) {
		return
	}
	format := "%(refname)%00%(objectname)%00%(symref)%00%(trailers:key=Jaxos-Run-Id,valueonly,separator= )"
	probe := e.run([]string{"git", "for-each-ref", "--format=" + format, checkpointRefPrefix + rootID + "/"}, repo)
	if probe.Code != 0 {
		return
	}
	type runRef struct {
		ref   string
		oid   string
		runID string
	}
	var refs []runRef
	others := false
	for _, line := range strings.Split(probe.Stdout, "\n") {
		if line == "" {
			continue
		}
		fields := strings.SplitN(line, "\x00", 4)
		if len(fields) != 4 || fields[0] == "" || fields[1] == "" || fields[2] != "" {
			continue
		}
		refRun := strings.TrimSpace(fields[3])
		refs = append(refs, runRef{ref: fields[0], oid: fields[1], runID: refRun})
		if refRun != "" && refRun != runID {
			others = true
		}
	}
	for _, entry := range refs {
		if entry.runID == runID || (runID == rootID && !others) {
			e.run([]string{"git", "update-ref", "--no-deref", "-d", entry.ref, entry.oid}, repo)
		}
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

type expiredCheckpointRef struct {
	Ref    string
	OID    string
	Branch string
}

// PruneExpiredCheckpoints deletes checkpoint refs older than ttl for inactive
// runs; every error is best-effort and skips the repo or chain.
func PruneExpiredCheckpoints(e *Env, repo string, ttl time.Duration) error {
	if !checkpointPruneValidated(e, repo, true) {
		return nil
	}
	format := "%(refname)%00%(objectname)%00%(symref)%00%(committerdate:unix)%00" +
		"%(trailers:key=Jaxos-Root-Run-Id,valueonly,separator= )%00" +
		"%(trailers:key=Jaxos-Branch,valueonly,separator= )"
	probe := e.run([]string{"git", "for-each-ref", "--format=" + format, checkpointRefPrefix}, repo)
	if probe.Code != 0 {
		return nil
	}
	groups := map[string][]expiredCheckpointRef{}
	var order []string
	for _, line := range strings.Split(probe.Stdout, "\n") {
		if line == "" {
			continue
		}
		fields := strings.SplitN(line, "\x00", 6)
		if len(fields) != 6 || fields[0] == "" || fields[1] == "" || fields[2] != "" {
			continue
		}
		committedUnix, err := strconv.ParseInt(strings.TrimSpace(fields[3]), 10, 64)
		if err != nil {
			continue
		}
		if e.now().Sub(time.Unix(committedUnix, 0)) <= ttl {
			continue
		}
		rootID := strings.TrimSpace(fields[4])
		if rootID == "" {
			rest := strings.TrimPrefix(fields[0], checkpointRefPrefix)
			parts := strings.Split(rest, "/")
			if len(parts) != 2 || !checkpointSeqRe.MatchString(parts[1]) {
				continue
			}
			rootID = parts[0]
		}
		if rootID == "" {
			continue
		}
		if _, seen := groups[rootID]; !seen {
			order = append(order, rootID)
		}
		groups[rootID] = append(groups[rootID], expiredCheckpointRef{
			Ref: fields[0], OID: fields[1], Branch: strings.TrimSpace(fields[5]),
		})
	}
	for _, rootID := range order {
		pruneExpiredChain(e, repo, rootID, groups[rootID])
	}
	return nil
}

func pruneExpiredChain(e *Env, repo, rootRunID string, group []expiredCheckpointRef) {
	project, branch := "", ""
	if l, err := openRO(e.DBPath); err == nil {
		started, _, rowProject, rowsErr := l.BuilderRunRows(rootRunID)
		_ = l.Close()
		if rowsErr == nil && started != nil {
			project = rowProject
			branch = strValue(started, "target")
			if branch == "" {
				branch = strValue(started, "branch")
			}
		}
	}
	if branch == "" {
		project = SlugifyProject(filepath.Base(repo))
		branch = group[0].Branch
	}
	if project == "" || branch == "" {
		return
	}
	worktree := branchWorktreePath(e.AllowlistRoot, project, branch, true)
	claim, err := worktreeClaim(repo, worktree)
	if err != nil {
		return
	}
	defer func() { _ = claim.Close() }()
	if err := ensureNoActiveBuilderRuns(e, project, repo, branch, rootRunID); err != nil {
		return
	}
	for _, entry := range group {
		e.run([]string{"git", "update-ref", "--no-deref", "-d", entry.Ref, entry.OID}, repo)
	}
}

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
