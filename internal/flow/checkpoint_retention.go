package flow

import (
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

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
