package flow

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
)

const reportCopyMax = 4 << 20

var reportNameRe = regexp.MustCompile(`^[0-9a-f]{12}(\.md|\.tests\.txt)$`)

type testFrame struct{ ExitCode int }

func parseTestsFrames(text string, expected []string) ([]testFrame, string) {
	if len(expected) == 0 {
		return nil, "no-commands"
	}
	lines := strings.Split(text, "\n")
	opening := make([]string, len(expected))
	for i, cmd := range expected {
		opening[i] = "COMMAND: " + cmd
	}
	starts := []int{}
	for i, line := range lines {
		if line == opening[0] {
			starts = append(starts, i)
			break
		}
	}
	if len(starts) == 0 {
		return nil, "frame-1-missing"
	}
	for _, line := range lines[:starts[0]] {
		if strings.TrimSpace(line) != "" {
			return nil, "leading-content"
		}
	}
	for k := 1; k < len(expected); k++ {
		found := false
		for i := starts[len(starts)-1] + 1; i < len(lines); i++ {
			if lines[i] == opening[k] {
				starts = append(starts, i)
				found = true
				break
			}
		}
		if !found {
			return nil, fmt.Sprintf("frame-%d-missing", k+1)
		}
	}
	starts = append(starts, len(lines))
	frames := make([]testFrame, 0, len(expected))
	for k := range expected {
		exitCode := 0
		hasExit := false
		for _, line := range lines[starts[k]+1 : starts[k+1]] {
			if strings.HasPrefix(line, "EXIT: ") {
				if n, err := strconv.Atoi(strings.TrimPrefix(line, "EXIT: ")); err == nil {
					exitCode = n
					hasExit = true
				}
			}
		}
		if !hasExit {
			return nil, fmt.Sprintf("frame-%d-no-exit", k+1)
		}
		frames = append(frames, testFrame{ExitCode: exitCode})
	}
	return frames, ""
}

func decideVerifyReuse(headMatches, porcelainClean, commandsMatch bool, frames []testFrame, parseError string) (bool, string) {
	if !headMatches {
		return false, "head-sha-changed"
	}
	if !porcelainClean {
		return false, "worktree-dirty"
	}
	if !commandsMatch {
		return false, "verify-command-changed"
	}
	if parseError != "" {
		return false, parseError
	}
	if len(frames) == 0 {
		return false, "tests-file-missing"
	}
	for _, frame := range frames {
		if frame.ExitCode != 0 {
			return false, "prior-verify-failed"
		}
	}
	return true, "all-conditions-met"
}

func mergeChecksReuse(e *Env, repo, project, worktree, branch, sha, checksCmd string, recheck bool) (bool, string, string) {
	if recheck {
		return false, "recheck-forced", ""
	}
	if !Contained(worktree, e.AllowlistRoot) || !isDir(worktree) || !isRegisteredWorktree(e, repo, worktree, branch) {
		return false, "worktree-missing", ""
	}
	l, err := openRO(e.DBPath)
	if err != nil {
		return false, "lookup-failed", ""
	}
	defer func() { _ = l.Close() }()
	reviewID, err := l.LatestDiffReview(project, repo, branch)
	if err != nil {
		return false, "lookup-failed", ""
	}
	if reviewID == "" {
		return false, "no-diff-review", ""
	}
	runDir, ok := SafeRunSubpath(repo, "runs", reviewID, "")
	if !ok {
		return false, "manifest-unreadable", ""
	}
	manifestPath := filepath.Join(runDir, "manifest.json")
	if !Contained(manifestPath, runDir) {
		return false, "lookup-failed", ""
	}
	raw, ok := ReadCappedNoFollow(manifestPath, 1<<20)
	if !ok {
		return false, "manifest-unreadable", ""
	}
	var manifest map[string]any
	if err := json.Unmarshal(raw, &manifest); err != nil || strValue(manifest, "kind") != "diff" {
		return false, "manifest-unreadable", ""
	}
	verify, ok := manifest["verify"].(map[string]any)
	if !ok {
		return false, "manifest-unreadable", ""
	}
	builderID := strValue(manifest, "builder_run_id")
	built, err := l.LoadStarted(builderID)
	if err != nil || built == nil || built.Role != "builder" {
		return false, "no-build-run", ""
	}
	verifyCmd := strValue(built.Payload, "verify")
	buildCmd := strValue(built.Payload, "build")
	cmds := []string{core.RedactSecrets(verifyCmd)}
	if buildCmd != "" {
		cmds = append(cmds, core.RedactSecrets(buildCmd))
	}
	frames := []testFrame(nil)
	parseError := "tests-file-missing"
	if testsPath, ok := SafeRunSubpath(worktree, "reports", builderID, ".tests.txt"); ok {
		if info, err := os.Lstat(testsPath); err == nil && info.Mode().IsRegular() && info.Mode()&os.ModeSymlink == 0 {
			if data, ok := ReadCappedNoFollow(testsPath, reportCopyMax); ok {
				frames, parseError = parseTestsFrames(string(data), cmds)
			}
		}
	}
	porcelain := e.run([]string{"git", "status", "--porcelain", "--untracked-files=all"}, worktree)
	reuse, _ := decideVerifyReuse(
		sha == strValue(verify, "head_sha"),
		porcelain.Code == 0 && porcelain.Stdout == "",
		checksCmd == verifyCmd,
		frames, parseError,
	)
	if !reuse {
		return false, "conditions-unmet", ""
	}
	return true, "all-conditions-met", reviewID
}

func checksAudit(reused bool, reviewID, sha string) map[string]any {
	if reused {
		return map[string]any{"mode": "reused", "source_review_run_id": reviewID, "head_sha": sha}
	}
	return map[string]any{"mode": "run"}
}

func checksLine(audit map[string]any, checksCmd string) string {
	if strValue(audit, "mode") == "reused" {
		return "checks: reused from review " + strValue(audit, "source_review_run_id") + " at " + firstN(strValue(audit, "head_sha"), 12)
	}
	if strValue(audit, "mode") == "run" {
		return "checks: " + checksCmd + " exit 0"
	}
	return ""
}

func isDir(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

func copyRunReports(e *Env, worktree, repo string) (failed, existed bool) {
	srcFD, err := unix.Open(worktree, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return !errors.Is(err, unix.ENOENT), false
	}
	defer func() { _ = unix.Close(srcFD) }()
	destFD, err := unix.Open(repo, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return true, false
	}
	defer func() { _ = unix.Close(destFD) }()
	for _, part := range []string{".local", "reports"} {
		srcFD, err = unix.Openat(srcFD, part, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
		if err != nil {
			if errors.Is(err, unix.ENOENT) {
				return false, false
			}
			e.printLine("reports copy skipped (%s)\n", bound(err.Error(), 200))
			return true, false
		}
		_ = unix.Mkdirat(destFD, part, 0o700)
		destFD, err = unix.Openat(destFD, part, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
		if err != nil {
			e.printLine("reports copy skipped (%s)\n", bound(err.Error(), 200))
			return true, false
		}
	}
	names, err := listDirNames(srcFD)
	if err != nil {
		e.printLine("reports copy skipped (%s)\n", bound(err.Error(), 200))
		return true, false
	}
	sort.Strings(names)
	for _, name := range names {
		if !reportNameRe.MatchString(name) {
			e.printLine("report %s skipped (not a run report)\n", name)
			continue
		}
		ok, wasExisted := copyOneReport(e, srcFD, destFD, name)
		if wasExisted {
			existed = true
		}
		if !ok {
			failed = true
		}
	}
	return failed, existed
}

func listDirNames(fd int) ([]string, error) {
	dup, err := unix.Dup(fd)
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(dup), "dir")
	defer func() { _ = f.Close() }()
	return f.Readdirnames(-1)
}

func copyOneReport(e *Env, srcFD, destFD int, name string) (bool, bool) {
	fd, err := unix.Openat(srcFD, name, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		e.printLine("report %s skipped (%s)\n", name, bound(err.Error(), 200))
		return false, false
	}
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil || st.Mode&unix.S_IFMT != unix.S_IFREG || st.Nlink != 1 {
		_ = unix.Close(fd)
		e.printLine("report %s skipped (not a single-linked regular file)\n", name)
		return false, false
	}
	if st.Size > reportCopyMax {
		_ = unix.Close(fd)
		e.printLine("report %s skipped (%d bytes, over the %d limit)\n", name, st.Size, reportCopyMax)
		return false, false
	}
	body := make([]byte, 0, st.Size)
	buf := make([]byte, 65536)
	for len(body) <= reportCopyMax {
		n, err := unix.Read(fd, buf)
		if n > 0 {
			body = append(body, buf[:n]...)
		}
		if err != nil || n == 0 {
			break
		}
	}
	_ = unix.Close(fd)
	if int64(len(body)) != st.Size {
		e.printLine("report %s skipped (changed while being read)\n", name)
		return false, false
	}
	out, err := unix.Openat(destFD, name, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		if errors.Is(err, unix.EEXIST) {
			return verifyExistingReport(e, destFD, name, body)
		}
		e.printLine("report %s skipped (%s)\n", name, bound(err.Error(), 200))
		return false, false
	}
	written := 0
	for written < len(body) {
		n, err := unix.Write(out, body[written:])
		if err != nil {
			_ = unix.Close(out)
			_ = unix.Unlinkat(destFD, name, 0)
			e.printLine("report %s skipped (%s)\n", name, bound(err.Error(), 200))
			return false, false
		}
		written += n
	}
	if err := unix.Close(out); err != nil {
		_ = unix.Unlinkat(destFD, name, 0)
		return false, false
	}
	return true, false
}

func verifyExistingReport(e *Env, destFD int, name string, source []byte) (bool, bool) {
	fd, err := unix.Openat(destFD, name, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		e.printLine("report %s skipped (existing destination unreadable: %s)\n", name, bound(err.Error(), 200))
		return false, false
	}
	defer func() { _ = unix.Close(fd) }()
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil || st.Mode&unix.S_IFMT != unix.S_IFREG || st.Nlink != 1 {
		e.printLine("report %s skipped (existing destination is not a regular file)\n", name)
		return false, false
	}
	existing := make([]byte, 0, st.Size)
	buf := make([]byte, 65536)
	for len(existing) <= reportCopyMax {
		n, err := unix.Read(fd, buf)
		if n > 0 {
			existing = append(existing, buf[:n]...)
		}
		if err != nil || n == 0 {
			break
		}
	}
	if !bytes.Equal(existing, source) {
		e.printLine("report %s skipped (existing destination differs from source)\n", name)
		return false, false
	}
	e.printLine("report %s already present, kept\n", name)
	return true, false
}
