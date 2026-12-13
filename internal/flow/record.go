package flow

import (
	"crypto/rand"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
	"time"
	"unicode"
	"unicode/utf8"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

// RecordArgs carries every `record` flag.
type RecordArgs struct {
	Stage      string
	Summary    string
	Branch     string
	BranchSet  bool
	Gate       string
	GateSet    bool
	Outcome    string
	OutcomeSet bool
	Evidence   []string
	Pending    []string
	NoReport   bool
}

var recordStages = map[string]bool{"spec": true, "build": true, "review": true, "test": true, "ship": true}

var recordOutcomes = map[string]bool{"in-progress": true, "done": true, "blocked": true, "failed": true}

var recordQueryRe = regexp.MustCompile(`\?\S`)

var recordIDGenerator = func(now time.Time) string {
	var raw [3]byte
	_, _ = rand.Read(raw[:])
	return fmt.Sprintf("direct-%s-%06x", now.UTC().Format("20060102-150405"), raw)
}

var recordTestFsync func(fd int) error

var recordTestAfterPublish func(reportPath string)

func hasControlChars(s string) bool {
	for _, r := range s {
		if unicode.IsControl(r) {
			return true
		}
	}
	return false
}

func resolveRecordRoot(e *Env) (string, error) {
	cwd, err := e.Cwd()
	if err != nil {
		return "", Refuse("not-a-git-toplevel")
	}
	root := ResolveLoose(cwd)
	isGit := false
	top := e.run([]string{"git", "rev-parse", "--show-toplevel"}, cwd)
	if top.Code == 0 && strings.TrimSpace(top.Stdout) != "" {
		root = ResolveLoose(strings.TrimSpace(top.Stdout))
		isGit = true
	}
	if !Contained(root, e.AllowlistRoot) {
		return "", Refuse("path-outside-allowlist")
	}
	if !isGit {
		if hasGit, markerErr := core.HasGitAncestor(root); markerErr != nil || hasGit {
			return "", Refuse("not-a-git-toplevel")
		}
	} else if info, statErr := os.Lstat(filepath.Join(root, ".git")); (statErr == nil && !info.IsDir()) || (statErr != nil && !errors.Is(statErr, os.ErrNotExist)) {
		probe := e.run([]string{"git", "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"}, root)
		var lines []string
		for _, line := range strings.Split(probe.Stdout, "\n") {
			if trimmed := strings.TrimSpace(line); trimmed != "" {
				lines = append(lines, trimmed)
			}
		}
		if probe.Code != 0 || len(lines) < 2 || ResolveLoose(lines[0]) != ResolveLoose(lines[1]) {
			return "", Refuse("record-linked-worktree", "hint: run jaxflow record from the main checkout")
		}
	}
	text, found, err := readSafeAgentsPolicy(e, root)
	if err != nil {
		return "", err
	}
	if !found || !core.IsActiveDirectPreset(text) {
		return "", Refuse("preset-not-direct", "hint: jaxflow record only works on projects declaring Preset: direct in AGENTS.md")
	}
	return root, nil
}

func normalizeRecordArgs(args RecordArgs) (RecordArgs, error) {
	out := args
	if !recordStages[args.Stage] {
		return out, Refuse("record-invalid-stage")
	}
	if !utf8.ValidString(args.Summary) || hasControlChars(args.Summary) {
		return out, Refuse("record-invalid-summary")
	}
	summary := strings.TrimSpace(args.Summary)
	if summary == "" || len([]rune(summary)) > 300 || strings.HasPrefix(summary, "#") {
		return out, Refuse("record-invalid-summary")
	}
	out.Summary = summary
	if args.BranchSet {
		if !utf8.ValidString(args.Branch) || hasControlChars(args.Branch) {
			return out, Refuse("record-invalid-branch")
		}
		branch := strings.TrimSpace(args.Branch)
		if branch == "" || len([]rune(branch)) > 128 {
			return out, Refuse("record-invalid-branch")
		}
		out.Branch = branch
	}
	if args.GateSet && args.Gate != "awaiting-approval" && args.Gate != "blocked" {
		return out, Refuse("record-invalid-gate")
	}
	outcome := args.Outcome
	if args.OutcomeSet {
		if !recordOutcomes[outcome] {
			return out, Refuse("record-invalid-outcome")
		}
	} else {
		switch {
		case args.GateSet && args.Gate == "awaiting-approval":
			outcome = "in-progress"
		case args.GateSet && args.Gate == "blocked":
			outcome = "blocked"
		case !args.GateSet && args.Stage == "ship":
			outcome = "done"
		default:
			outcome = "in-progress"
		}
	}
	if outcome == "done" && args.GateSet {
		return out, Refuse("record-invalid-outcome")
	}
	out.Outcome = outcome
	total := 0
	normalizeList := func(items []string, invalidCode string) ([]string, error) {
		norm := make([]string, 0, len(items))
		for _, item := range items {
			if !utf8.ValidString(item) || hasControlChars(item) {
				return nil, Refuse(invalidCode)
			}
			value := strings.TrimSpace(item)
			if value == "" {
				return nil, Refuse(invalidCode)
			}
			length := len([]rune(value))
			if length > 4000 {
				return nil, Refuse("record-field-too-long")
			}
			total += length
			if total > 16000 {
				return nil, Refuse("record-field-too-long")
			}
			norm = append(norm, value)
		}
		return norm, nil
	}
	evidence, err := normalizeList(args.Evidence, "record-invalid-evidence")
	if err != nil {
		return out, err
	}
	pending, err := normalizeList(args.Pending, "record-invalid-pending")
	if err != nil {
		return out, err
	}
	out.Evidence = evidence
	out.Pending = pending
	if args.NoReport && (len(evidence) > 0 || len(pending) > 0 || args.OutcomeSet) {
		return out, Refuse("record-no-report-conflict")
	}
	return out, nil
}

func recordFieldHasSecret(value string) bool {
	return strings.Contains(value, "//") || recordQueryRe.MatchString(value) || core.HasRecognizedSecret(value)
}

func redactRecordArgs(args RecordArgs) (RecordArgs, error) {
	out := args
	out.Summary = core.RedactSecrets(args.Summary)
	if out.Summary == "" || hasControlChars(out.Summary) || strings.HasPrefix(strings.TrimSpace(out.Summary), "#") {
		return out, Refuse("record-invalid-summary")
	}
	if args.BranchSet {
		out.Branch = core.RedactSecrets(args.Branch)
		if out.Branch == "" || hasControlChars(out.Branch) {
			return out, Refuse("record-invalid-branch")
		}
	}
	redactList := func(items []string, invalidCode string) ([]string, error) {
		redacted := make([]string, 0, len(items))
		for _, item := range items {
			value := core.RedactSecrets(item)
			if value == "" || hasControlChars(value) {
				return nil, Refuse(invalidCode)
			}
			redacted = append(redacted, value)
		}
		return redacted, nil
	}
	evidence, err := redactList(args.Evidence, "record-invalid-evidence")
	if err != nil {
		return out, err
	}
	pending, err := redactList(args.Pending, "record-invalid-pending")
	if err != nil {
		return out, err
	}
	out.Evidence = evidence
	out.Pending = pending
	return out, nil
}

func checkRecordSecrets(args RecordArgs) error {
	fields := []string{args.Summary}
	if args.BranchSet {
		fields = append(fields, args.Branch)
	}
	fields = append(fields, args.Evidence...)
	fields = append(fields, args.Pending...)
	for _, field := range fields {
		if recordFieldHasSecret(field) {
			return Refuse("record-secret-detected")
		}
	}
	return nil
}

func recordOwnedDir(info os.FileInfo) bool {
	if info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return false
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	return ok && stat.Uid == uint32(os.Getuid())
}

func validateRecordDestinations(root, reportsDir string, noReport bool) error {
	statusDir := filepath.Join(root, ".jax-os")
	info, err := os.Lstat(statusDir)
	if errors.Is(err, os.ErrNotExist) {
		return Refuse("status-missing")
	}
	if err != nil {
		return Refuse("status-invalid")
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return Refuse("path-outside-allowlist")
	}
	if !recordOwnedDir(info) {
		return Refuse("status-invalid")
	}
	statusPath := filepath.Join(statusDir, "status.md")
	info, err = os.Lstat(statusPath)
	if errors.Is(err, os.ErrNotExist) {
		return Refuse("status-missing")
	}
	if err != nil {
		return Refuse("status-invalid")
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return Refuse("path-outside-allowlist")
	}
	if !info.Mode().IsRegular() {
		return Refuse("status-invalid")
	}
	raw, ok := ReadCappedNoFollow(statusPath, 1<<20)
	if !ok {
		return Refuse("status-invalid")
	}
	if _, _, _, parseOK := parseStatusFrontmatter(string(raw)); !parseOK {
		return Refuse("status-invalid")
	}
	lockParts := []struct {
		rel  string
		leaf bool
	}{
		{".local", false},
		{".local/runs", false},
		{".local/runs/locks", false},
		{".local/runs/locks/status.lock", true},
	}
	for _, part := range lockParts {
		info, err := os.Lstat(filepath.Join(root, part.rel))
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return Refuse("status-write-failed")
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return Refuse("path-outside-allowlist")
		}
		if part.leaf {
			if !info.Mode().IsRegular() {
				return Refuse("status-write-failed")
			}
		} else if !info.IsDir() {
			return Refuse("status-write-failed")
		}
	}
	if noReport {
		return nil
	}
	for _, rel := range []string{".local", ".local/reports"} {
		info, err := os.Lstat(filepath.Join(root, rel))
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return Refuse("report-write-failed")
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return Refuse("path-outside-allowlist")
		}
		if !recordOwnedDir(info) {
			return Refuse("report-write-failed")
		}
	}
	return nil
}

func renderRecordReport(root string, args RecordArgs, recordID string, now time.Time) string {
	evidence := "None recorded."
	if len(args.Evidence) > 0 {
		lines := make([]string, 0, len(args.Evidence))
		for _, item := range args.Evidence {
			lines = append(lines, "- "+item)
		}
		evidence = strings.Join(lines, "\n")
	}
	pending := "None."
	if len(args.Pending) > 0 {
		lines := make([]string, 0, len(args.Pending))
		for _, item := range args.Pending {
			lines = append(lines, "- "+item)
		}
		pending = strings.Join(lines, "\n")
	}
	var builder strings.Builder
	builder.WriteString("---\n")
	builder.WriteString("record_id: " + recordID + "\n")
	builder.WriteString("project: " + SlugifyProject(filepath.Base(root)) + "\n")
	builder.WriteString("kind: direct\n")
	builder.WriteString("stage: " + args.Stage + "\n")
	builder.WriteString("outcome: " + args.Outcome + "\n")
	if args.Branch != "" {
		builder.WriteString("branch: " + args.Branch + "\n")
	}
	if args.Gate != "" {
		builder.WriteString("gate: " + args.Gate + "\n")
	}
	builder.WriteString("recorded_at: " + ISO8601(now) + "\n")
	builder.WriteString("summary: " + args.Summary + "\n")
	builder.WriteString("---\n\n")
	builder.WriteString("## Verification & Evidence\n\n")
	builder.WriteString(evidence + "\n\n")
	builder.WriteString("## Pending & Approvals\n\n")
	builder.WriteString(pending + "\n")
	return builder.String()
}

func claimRecordLock(e *Env, root string) (*configedit.LockClaim, error) {
	lockPath := filepath.Join(root, ".local", "runs", "locks", "status.lock")
	for attempt := 0; attempt < 40; attempt++ {
		claim, err := configedit.ClaimLock(lockPath)
		if err == nil {
			return claim, nil
		}
		code, _ := configedit.CodeOf(err)
		if code == "agent-settings-symlink" {
			return nil, Refuse("path-outside-allowlist")
		}
		if code != "agent-settings-permissions" || attempt == 39 {
			return nil, Refuse("status-write-failed")
		}
		e.sleep(50 * time.Millisecond)
	}
	return nil, Refuse("status-write-failed")
}

func publishRecordReport(reportsDir string, recordID, content string) (string, error) {
	fd, err := configedit.OpenDirNoFollow(reportsDir, true)
	if err != nil {
		if code, _ := configedit.CodeOf(err); code == "agent-settings-symlink" {
			return "", Refuse("path-outside-allowlist")
		}
		return "", Refuse("report-write-failed")
	}
	defer func() { _ = unix.Close(fd) }()
	tmpName := "." + recordID + ".md.tmp"
	tmpfd, err := unix.Openat(fd, tmpName, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return "", Refuse("report-write-failed")
	}
	remove := true
	defer func() {
		if remove {
			_ = unix.Unlinkat(fd, tmpName, 0)
		}
	}()
	f := os.NewFile(uintptr(tmpfd), tmpName)
	if _, err := f.WriteString(content); err != nil {
		_ = f.Close()
		return "", Refuse("report-write-failed")
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return "", Refuse("report-write-failed")
	}
	if err := f.Close(); err != nil {
		return "", Refuse("report-write-failed")
	}
	finalName := recordID + ".md"
	if err := unix.Renameat2(fd, tmpName, fd, finalName, unix.RENAME_NOREPLACE); err != nil {
		return "", Refuse("report-write-failed")
	}
	remove = false
	reportPath := filepath.Join(reportsDir, finalName)
	fsync := unix.Fsync
	if recordTestFsync != nil {
		fsync = recordTestFsync
	}
	if err := fsync(fd); err != nil {
		return reportPath, Refuse("report-write-failed", "hint: report already published at "+reportPath)
	}
	return reportPath, nil
}

// RunRecord writes a direct-record report and/or updates `.jax-os/status.md`.
func RunRecord(e *Env, args RecordArgs) (string, error) {
	root, err := resolveRecordRoot(e)
	if err != nil {
		return "", err
	}
	normalized, err := normalizeRecordArgs(args)
	if err != nil {
		return "", err
	}
	if err := checkRecordSecrets(normalized); err != nil {
		return "", err
	}
	redacted, err := redactRecordArgs(normalized)
	if err != nil {
		return "", err
	}
	reportsDir := filepath.Join(root, ".local", "reports")
	if err := validateRecordDestinations(root, reportsDir, redacted.NoReport); err != nil {
		return "", err
	}
	claim, err := claimRecordLock(e, root)
	if err != nil {
		return "", err
	}
	defer func() { _ = claim.Close() }()

	reportPath := ""
	if !redacted.NoReport {
		now := e.now()
		recordID := recordIDGenerator(now)
		content := renderRecordReport(root, redacted, recordID, now)
		reportPath, err = publishRecordReport(reportsDir, recordID, content)
		if err != nil {
			return reportPath, err
		}
	}
	if recordTestAfterPublish != nil {
		recordTestAfterPublish(reportPath)
	}

	statusPath := filepath.Join(root, ".jax-os")
	dirFD, err := unix.Open(statusPath, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	statusFailed := func() (string, error) {
		if reportPath != "" {
			return reportPath, Refuse("status-write-failed", "hint: report already written: "+reportPath)
		}
		return "", Refuse("status-write-failed")
	}
	if err != nil {
		return statusFailed()
	}
	defer func() { _ = unix.Close(dirFD) }()
	var dirStat unix.Stat_t
	if err := unix.Fstat(dirFD, &dirStat); err != nil || dirStat.Mode&unix.S_IFMT != unix.S_IFDIR || dirStat.Uid != uint32(os.Getuid()) {
		return statusFailed()
	}
	updates := map[string]string{
		"stage":   redacted.Stage,
		"builder": "direct",
		"updated": ISO8601(e.now()),
	}
	removeKeys := []string{}
	if redacted.GateSet {
		updates["gate"] = redacted.Gate
	} else {
		removeKeys = append(removeKeys, "gate")
	}
	if redacted.BranchSet {
		updates["branch"] = redacted.Branch
	}
	if err := writeStatusMDFD(dirFD, statusUpdateOpts{
		Updates:    updates,
		RemoveKeys: removeKeys,
		Now:        redacted.Summary,
	}); err != nil {
		return statusFailed()
	}
	if redacted.NoReport {
		e.printLine("status.md updated (stage=%s)\n", redacted.Stage)
	} else {
		e.printLine("status.md updated (stage=%s, outcome=%s)\n", redacted.Stage, redacted.Outcome)
		e.printLine("report: %s\n", reportPath)
	}
	return reportPath, nil
}

func runRecordCLI(e *Env, args []string) int {
	parsed, err := scanRecordArgs(args)
	if err != nil {
		return usageError(e, err.Error())
	}
	if _, err := RunRecord(e, parsed); err != nil {
		return failRefusal(e, err)
	}
	return OK
}

func scanRecordArgs(args []string) (RecordArgs, error) {
	var out RecordArgs
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if !strings.HasPrefix(arg, "--") {
			return RecordArgs{}, fmt.Errorf("unexpected argument: %s", arg)
		}
		name, value, hasValue := strings.Cut(arg, "=")
		if name == "--no-report" {
			if hasValue {
				return RecordArgs{}, fmt.Errorf("--no-report takes no value")
			}
			out.NoReport = true
			continue
		}
		switch name {
		case "--stage", "--summary", "--branch", "--gate", "--outcome", "--evidence", "--pending":
		default:
			return RecordArgs{}, fmt.Errorf("unknown flag: %s", name)
		}
		if !hasValue {
			i++
			if i >= len(args) {
				return RecordArgs{}, fmt.Errorf("%s requires a value", name)
			}
			value = args[i]
		}
		switch name {
		case "--stage":
			out.Stage = value
		case "--summary":
			out.Summary = value
		case "--branch":
			out.Branch, out.BranchSet = value, true
		case "--gate":
			out.Gate, out.GateSet = value, true
		case "--outcome":
			out.Outcome, out.OutcomeSet = value, true
		case "--evidence":
			out.Evidence = append(out.Evidence, value)
		case "--pending":
			out.Pending = append(out.Pending, value)
		}
	}
	return out, nil
}
