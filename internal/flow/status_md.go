package flow

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

// StatusManifest is the subset of a run manifest that owns the project card.
type StatusManifest struct {
	Repo             string
	Kind             string
	Runtime          string
	Branch           string
	Target           string
	DispatchStart    time.Time
	WorkerSummary    string
	WorkerOutcome    string
	SpecGateRequired bool
}

var stageByKind = map[string]string{
	"spec": "spec", "plan": "spec", "build": "build", "diff": "review",
	"merge": "ship", "pr-open": "review",
}

var statusFrontmatterRe = regexp.MustCompile(`(?s)\A---\r?\n(.*?)\r?\n---(\r?\n)?`)

var statusNowHeadingRe = regexp.MustCompile(`(?m)^##[ \t]+Now[ \t]*\r?\n`)

var statusNextSectionRe = regexp.MustCompile(`\r?\n##[ \t]`)

// UpdateStatusMD rewrites <owner>/.jax-os/status.md as a run by-product. It is
// best-effort: every failure prints a bounded note and returns.
func UpdateStatusMD(e *Env, m StatusManifest) {
	repo := ResolveLoose(m.Repo)
	if !Contained(repo, e.AllowlistRoot) {
		e.printLine("status.md: skipped (repo outside allowlist)\n")
		return
	}
	owner, resolved := controlOwner(e, repo)
	if !resolved {
		e.printLine("status.md: skipped (owner lookup unresolved)\n")
		return
	}
	statusDir := filepath.Join(owner, ".jax-os")
	dirFD, err := unix.Open(statusDir, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		e.printLine("status.md: skipped (unreadable status directory)\n")
		return
	}
	defer func() { _ = unix.Close(dirFD) }()
	var dirStat unix.Stat_t
	if err := unix.Fstat(dirFD, &dirStat); err != nil || dirStat.Mode&unix.S_IFMT != unix.S_IFDIR || dirStat.Uid != uint32(os.Getuid()) {
		e.printLine("status.md: skipped (unsafe status directory)\n")
		return
	}

	claim, ok := acquireStatusLock(e, owner)
	if !ok {
		return
	}
	defer func() { _ = claim.Close() }()

	raw, err := readStatusFile(dirFD)
	if err != nil {
		e.printLine("status.md: skipped (unreadable status.md)\n")
		return
	}
	text := string(raw)
	fields, frontmatter, body, ok := parseStatusFrontmatter(text)
	if !ok {
		e.printLine("status.md: unparseable frontmatter, skipping\n")
		return
	}
	if !m.DispatchStart.IsZero() {
		if existing := fields["updated"]; existing != "" {
			if parsed, ok := parseISOTime(existing); ok && !parsed.Before(m.DispatchStart) {
				e.printLine("status.md: skipped stale write (a newer run already updated it)\n")
				return
			}
		}
	}

	stage, known := stageByKind[m.Kind]
	if !known {
		e.printLine("status.md: skipped (unknown kind)\n")
		return
	}
	updates := map[string]string{"stage": stage}
	if m.Runtime != "" {
		updates["builder"] = m.Runtime
	}
	switch m.Kind {
	case "build", "diff", "merge", "pr-open":
		branch := m.Branch
		if branch == "" {
			branch = m.Target
		}
		updates["branch"] = branch
	default:
		branch := currentBranch(e, owner)
		isDirect := false
		if text, found, readErr := readSafeAgentsPolicy(e, owner); readErr == nil && found {
			isDirect = core.IsActiveDirectPreset(text)
		}
		if !isDirect || branch != "" {
			updates["branch"] = branch
		}
	}
	updates["updated"] = ISO8601(e.now())

	gate := ""
	switch {
	case m.Kind == "diff" && (m.WorkerOutcome == "approve" || m.WorkerOutcome == "approve-with-changes"):
		gate = "awaiting-approval"
	case m.Kind == "spec" && m.WorkerOutcome != "reject" && m.SpecGateRequired:
		gate = "awaiting-approval"
	case m.Kind == "pr-open":
		gate = "awaiting-approval"
	}
	removeKeys := []string{}
	if gate != "" {
		updates["gate"] = gate
	} else {
		removeKeys = append(removeKeys, "gate")
	}

	eol := detectLineEnding(text)
	newBody := replaceNowSection(body, m.WorkerSummary, eol)
	newFrontmatter := spliceStatusFrontmatter(frontmatter, updates, removeKeys, eol)
	if err := atomicWriteStatus(dirFD, newFrontmatter+newBody); err != nil {
		e.printLine("status.md: skipped (%s)\n", bound(err.Error(), 200))
	}
}

func acquireStatusLock(e *Env, owner string) (*configedit.LockClaim, bool) {
	lockPath := filepath.Join(owner, ".local", "runs", "locks", "status.lock")
	for attempt := 0; attempt < 40; attempt++ {
		claim, err := configedit.ClaimLock(lockPath)
		if err == nil {
			return claim, true
		}
		code, _ := configedit.CodeOf(err)
		if code == "agent-settings-symlink" {
			e.printLine("status.md: skipped (lock path is a symlink)\n")
			return nil, false
		}
		if code != "agent-settings-permissions" || attempt == 39 {
			e.printLine("status.md: skipped (lock unavailable)\n")
			return nil, false
		}
		e.sleep(50 * time.Millisecond)
	}
	return nil, false
}

func readStatusFile(dirFD int) ([]byte, error) {
	fd, err := unix.Openat(dirFD, "status.md", unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(fd), "status.md")
	defer func() { _ = f.Close() }()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, errors.New("not a regular file")
	}
	data, err := io.ReadAll(io.LimitReader(f, (1<<20)+1))
	if err != nil {
		return nil, err
	}
	if len(data) > 1<<20 {
		return nil, errors.New("too large")
	}
	return data, nil
}

func atomicWriteStatus(dirFD int, content string) error {
	var random [8]byte
	if _, err := rand.Read(random[:]); err != nil {
		return err
	}
	tmpName := ".status.md." + hex.EncodeToString(random[:]) + ".tmp"
	fd, err := unix.Openat(dirFD, tmpName, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o644)
	if err != nil {
		return err
	}
	f := os.NewFile(uintptr(fd), tmpName)
	remove := true
	defer func() {
		if remove {
			_ = unix.Unlinkat(dirFD, tmpName, 0)
		}
	}()
	if _, err := f.WriteString(content); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := unix.Renameat(dirFD, tmpName, dirFD, "status.md"); err != nil {
		return err
	}
	remove = false
	return nil
}

func controlOwner(e *Env, repo string) (string, bool) {
	gitPath := filepath.Join(repo, ".git")
	if info, err := os.Lstat(gitPath); err == nil && info.IsDir() {
		return repo, true
	}
	if _, err := os.Lstat(gitPath); errors.Is(err, os.ErrNotExist) {
		return repo, true
	}
	probe := e.run([]string{"git", "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"}, repo)
	if probe.Code != 0 {
		return repo, false
	}
	var lines []string
	for _, line := range strings.Split(probe.Stdout, "\n") {
		if trimmed := strings.TrimSpace(line); trimmed != "" {
			lines = append(lines, trimmed)
		}
	}
	if len(lines) < 2 {
		return repo, false
	}
	gitdir := ResolveLoose(lines[0])
	common := ResolveLoose(lines[1])
	if gitdir == common {
		return repo, true
	}
	listed := e.run([]string{"git", "worktree", "list", "--porcelain"}, repo)
	if listed.Code != 0 {
		return repo, false
	}
	candidate := ""
	for _, line := range strings.Split(listed.Stdout, "\n") {
		if strings.HasPrefix(line, "worktree ") {
			candidate = ResolveLoose(strings.TrimSpace(strings.TrimPrefix(line, "worktree ")))
			break
		}
	}
	if candidate == "" || candidate == repo {
		return repo, false
	}
	if _, err := os.Lstat(filepath.Join(candidate, ".git")); err != nil {
		return repo, false
	}
	if !Contained(candidate, e.AllowlistRoot) {
		return repo, false
	}
	return candidate, true
}

func parseStatusFrontmatter(text string) (map[string]string, string, string, bool) {
	m := statusFrontmatterRe.FindStringSubmatchIndex(text)
	if m == nil {
		return nil, "", "", false
	}
	inner := text[m[2]:m[3]]
	fields := map[string]string{}
	for _, line := range strings.Split(inner, "\n") {
		line = strings.TrimSuffix(line, "\r")
		if idx := strings.Index(line, ": "); idx >= 0 {
			fields[strings.TrimSpace(line[:idx])] = strings.TrimSpace(line[idx+2:])
		}
	}
	frontmatter := text[:m[1]]
	body := text[m[1]:]
	return fields, frontmatter, body, true
}

func detectLineEnding(text string) string {
	crlf := strings.Count(text, "\r\n")
	if crlf > strings.Count(text, "\n")-crlf {
		return "\r\n"
	}
	return "\n"
}

func spliceStatusFrontmatter(frontmatter string, updates map[string]string, removeKeys []string, eol string) string {
	remove := map[string]bool{}
	for _, key := range removeKeys {
		remove[key] = true
	}
	lines := splitKeepEnds(frontmatter)
	seen := map[string]bool{}
	out := make([]string, 0, len(lines)+len(updates))
	for _, line := range lines {
		stripped := strings.TrimRight(line, "\r\n")
		if stripped == "---" || !strings.Contains(stripped, ": ") {
			out = append(out, line)
			continue
		}
		key := strings.TrimSpace(strings.SplitN(stripped, ": ", 2)[0])
		if remove[key] {
			continue
		}
		if value, ok := updates[key]; ok {
			lineEOL := line[len(stripped):]
			out = append(out, key+": "+value+lineEOL)
			seen[key] = true
			continue
		}
		out = append(out, line)
	}
	var missing []string
	for key, value := range updates {
		if !seen[key] {
			missing = append(missing, key+": "+value+eol)
		}
	}
	if len(missing) > 0 && len(out) > 0 {
		last := out[len(out)-1]
		out = append(out[:len(out)-1], append(missing, last)...)
	}
	return strings.Join(out, "")
}

func splitKeepEnds(s string) []string {
	var out []string
	for len(s) > 0 {
		idx := strings.IndexByte(s, '\n')
		if idx < 0 {
			out = append(out, s)
			break
		}
		out = append(out, s[:idx+1])
		s = s[idx+1:]
	}
	return out
}

func replaceNowSection(body, paragraph, eol string) string {
	paragraph = strings.ReplaceAll(strings.ReplaceAll(paragraph, "\r\n", "\n"), "\n", eol)
	loc := statusNowHeadingRe.FindStringIndex(body)
	if loc == nil {
		sep := ""
		if body == "" || strings.HasSuffix(body, "\n\n") || strings.HasSuffix(body, "\r\n\r\n") {
			sep = ""
		} else if strings.HasSuffix(body, "\n") {
			sep = eol
		} else {
			sep = eol + eol
		}
		return body + sep + "## Now" + eol + paragraph + eol
	}
	sectionStart := loc[1]
	rest := body[sectionStart:]
	replacement := paragraph + eol
	if strings.HasPrefix(rest, "## ") || strings.HasPrefix(rest, "##\t") {
		return body[:sectionStart] + replacement + eol + rest
	}
	if next := statusNextSectionRe.FindStringIndex(rest); next != nil {
		return body[:sectionStart] + replacement + body[sectionStart+next[0]:]
	}
	return body[:sectionStart] + replacement
}

func currentBranch(e *Env, repo string) string {
	result := e.run([]string{"git", "branch", "--show-current"}, repo)
	if result.Code != 0 {
		return ""
	}
	return strings.TrimSpace(result.Stdout)
}

func parseISOTime(s string) (time.Time, bool) {
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339, "2006-01-02T15:04:05", "2006-01-02"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t, true
		}
	}
	return time.Time{}, false
}

type statusUpdateOpts struct {
	Updates    map[string]string
	RemoveKeys []string
	Now        string
	StaleAfter time.Time
	CheckStale bool
}

var (
	errStatusMissing = errors.New("status missing")
	errStatusInvalid = errors.New("status invalid")
	errStatusStale   = errors.New("status stale")
	errStatusWrite   = errors.New("status write failed")
)

// writeStatusMDFD applies a validated update to an already-open `.jax-os`
// directory, shared by jaxflow record.
func writeStatusMDFD(dirFD int, opts statusUpdateOpts) error {
	raw, err := readStatusFile(dirFD)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return errStatusMissing
		}
		return errStatusInvalid
	}
	text := string(raw)
	fields, frontmatter, body, ok := parseStatusFrontmatter(text)
	if !ok {
		return errStatusInvalid
	}
	if opts.CheckStale && !opts.StaleAfter.IsZero() {
		if existing := fields["updated"]; existing != "" {
			if parsed, ok := parseISOTime(existing); ok && !parsed.Before(opts.StaleAfter) {
				return errStatusStale
			}
		}
	}
	eol := detectLineEnding(text)
	newBody := replaceNowSection(body, opts.Now, eol)
	newFrontmatter := spliceStatusFrontmatter(frontmatter, opts.Updates, opts.RemoveKeys, eol)
	if err := atomicWriteStatus(dirFD, newFrontmatter+newBody); err != nil {
		return errStatusWrite
	}
	return nil
}
