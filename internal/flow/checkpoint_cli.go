package flow

import (
	"errors"
	"fmt"
	"net"
	"regexp"
	"strings"
	"syscall"

	"github.com/rafachavantes/jax-os/internal/core"
)

var checkpointCommitIDRe = regexp.MustCompile(`^[0-9a-f]{40}$`)

// ValidCheckpointCommitID accepts only a full lowercase 40-hex commit ID,
// shared by the CLI, the flow entry point and the hub.
func ValidCheckpointCommitID(commitID string) bool {
	return checkpointCommitIDRe.MatchString(commitID)
}

func resolveCheckpointToken(rootID, token string) (string, error) {
	if checkpointSeqRe.MatchString(token) {
		return checkpointRefPrefix + rootID + "/" + token, nil
	}
	matches := checkpointFullRefRe.FindStringSubmatch(token)
	if matches != nil && matches[1] == rootID {
		return token, nil
	}
	return "", Refuse("checkpoint-ref-invalid")
}

func resolveBuilderChain(e *Env, runID string) (project, controlRepo, branch, rootID string, err error) {
	if !core.RunIDRe.MatchString(runID) {
		return "", "", "", "", Refuse("run-id-invalid")
	}
	l, openErr := openRO(e.DBPath)
	if openErr != nil {
		if refusal, ok := asRefusal(openErr); ok {
			return "", "", "", "", refusal
		}
		return "", "", "", "", Refuse("unknown-run")
	}
	defer func() { _ = l.Close() }()
	started, _, project, rowsErr := l.BuilderRunRows(runID)
	if rowsErr != nil {
		if refusal, ok := asRefusal(rowsErr); ok {
			return "", "", "", "", refusal
		}
	}
	if rowsErr != nil || started == nil {
		return "", "", "", "", Refuse("unknown-run")
	}
	controlRepo = strValue(started, "repo")
	branch = strValue(started, "target")
	if branch == "" {
		branch = strValue(started, "branch")
	}
	rootID = strValue(started, "root_build_run_id")
	if rootID == "" {
		rootID = runID
	}
	if err := validateGitDirsContained(e, e.AllowlistRoot, controlRepo, "", false, "unknown-run"); err != nil {
		return "", "", "", "", err
	}
	return project, controlRepo, branch, rootID, nil
}

// RunCheckpointList formats the ordered checkpoint chain of a builder run.
func RunCheckpointList(e *Env, runID string) (string, error) {
	_, controlRepo, _, rootID, err := resolveBuilderChain(e, runID)
	if err != nil {
		return "", err
	}
	entries, err := listCheckpointRefs(e, controlRepo, rootID)
	if err != nil {
		return "", err
	}
	if len(entries) == 0 {
		return fmt.Sprintf("no checkpoints for %s\n", runID), nil
	}
	var out strings.Builder
	for i, entry := range entries {
		prevObj := entry.CommitSHA + "^"
		if i == 0 {
			if entry.HeadSHA != "" {
				prevObj = entry.HeadSHA
			}
		} else {
			prevObj = entries[i-1].CommitSHA
		}
		shortstatProbe := e.run([]string{"git", "diff", "--no-ext-diff", "--no-textconv", "--shortstat", prevObj, entry.CommitSHA, "--"}, controlRepo)
		if shortstatProbe.Code != 0 {
			return "", Refuse("checkpoint-diff-failed")
		}
		shortstat := strings.TrimSpace(shortstatProbe.Stdout)
		if shortstat == "" {
			shortstat = "clean"
		}
		fmt.Fprintf(&out, "%d\t%s\t%s\t%s\t%s\trun=%s\t%s\n",
			entry.Seq, entry.Ref, entry.CommitSHA, entry.Timestamp, entry.Stage, entry.RunID, shortstat)
	}
	return out.String(), nil
}

// RunCheckpointDiff diffs one checkpoint against its predecessor, the latest
// change window by default, or an explicit from..to pair.
func RunCheckpointDiff(e *Env, runID, rangeSpec string) (string, error) {
	_, controlRepo, _, rootID, err := resolveBuilderChain(e, runID)
	if err != nil {
		return "", err
	}
	var fromObj, toObj string
	if rangeSpec == "" {
		entries, listErr := listCheckpointRefs(e, controlRepo, rootID)
		if listErr != nil {
			return "", listErr
		}
		switch len(entries) {
		case 0:
			return "", Refuse("checkpoint-not-found")
		case 1:
			fromObj = entries[0].Ref + "^"
			toObj = entries[0].Ref
		default:
			fromObj = entries[len(entries)-2].Ref
			toObj = entries[len(entries)-1].Ref
		}
	} else {
		if strings.Count(rangeSpec, "..") != 1 || strings.Contains(rangeSpec, "...") {
			return "", Refuse("checkpoint-ref-invalid")
		}
		left, right, found := strings.Cut(rangeSpec, "..")
		if !found || left == "" || right == "" || strings.HasPrefix(left, "-") || strings.HasPrefix(right, "-") {
			return "", Refuse("checkpoint-ref-invalid")
		}
		if fromObj, err = resolveCheckpointToken(rootID, left); err != nil {
			return "", err
		}
		if toObj, err = resolveCheckpointToken(rootID, right); err != nil {
			return "", err
		}
	}
	resolved := make([]string, 2)
	for i, obj := range []string{fromObj, toObj} {
		probe := e.run([]string{"git", "rev-parse", "--verify", obj + "^{commit}"}, controlRepo)
		sha := strings.TrimSpace(probe.Stdout)
		if probe.Code != 0 || !isHexSHA(sha) {
			return "", Refuse("checkpoint-not-found")
		}
		resolved[i] = sha
	}
	diffProbe := e.run([]string{"git", "diff", "--no-ext-diff", "--no-textconv", resolved[0], resolved[1], "--"}, controlRepo)
	if diffProbe.Code != 0 {
		return "", Refuse("checkpoint-diff-failed")
	}
	if strings.TrimSpace(diffProbe.Stdout) == "" {
		return "(no changes)\n", nil
	}
	return diffProbe.Stdout, nil
}

func isPreConnectError(err error) bool {
	if errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, syscall.ENOENT) {
		return true
	}
	var dnsErr *net.DNSError
	if errors.As(err, &dnsErr) {
		return true
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) && opErr.Op == "dial" {
		return true
	}
	return false
}

// RunCheckpointRestoreCLI routes a worktree rollback through the loopback hub so
// every restore is audited in `mutations`.
func RunCheckpointRestoreCLI(e *Env, runID, ref string) (string, error) {
	if !core.RunIDRe.MatchString(runID) {
		return "", Refuse("run-id-invalid")
	}
	if !ValidCheckpointCommitID(ref) {
		return "", Refuse("checkpoint-ref-invalid", checkpointRestoreHint)
	}
	if err := requireCompatibleLedger(e); err != nil {
		return "", err
	}
	status, decoded, err := e.postWorkflow(e.APIBaseURL+"/api/workflow/checkpoints/restore", map[string]any{
		"run_id": runID, "ref": ref,
	})
	if err != nil {
		if isPreConnectError(err) {
			return "", e.hubRefusal(err)
		}
		return "", Refuse("hub-unconfirmed", "hint: request may have reached the hub; inspect the worktree before retrying")
	}
	if status < 200 || status >= 300 || decoded == nil || decoded["ok"] != true {
		errText := ""
		hint := ""
		effect := ""
		audit := ""
		if decoded != nil {
			if text, ok := decoded["error"].(string); ok {
				errText = text
			}
			if text, ok := decoded["hint"].(string); ok {
				hint = text
			}
			if text, ok := decoded["effect"].(string); ok {
				effect = text
			}
			if text, ok := decoded["audit"].(string); ok {
				audit = text
			}
		}
		if errText == "" {
			errText = fmt.Sprintf("checkpoint-restore-rejected: %d", status)
		}
		if effect == string(core.MutationEffectApplied) || effect == string(core.MutationEffectUnconfirmed) {
			return "", Refuse(errText, fmt.Sprintf("hint: worktree restore state is %s (audit %s); inspect the worktree before retrying", effect, audit))
		}
		if hint != "" {
			return "", Refuse(errText, hint)
		}
		return "", Refuse(errText)
	}
	data, _ := decoded["data"].(map[string]any)
	worktree := strValue(data, "worktree")
	refOut := strValue(data, "ref")
	commitSHA := strValue(data, "commit_sha")
	return fmt.Sprintf("restored %s to %s (%s)\n", worktree, refOut, firstN(commitSHA, 12)), nil
}

func runCheckpointCLI(e *Env, args []string) int {
	if len(args) == 0 {
		return usageError(e, "checkpoint requires a subcommand")
	}
	switch args[0] {
	case "list":
		if len(args) != 2 {
			return usageError(e, "checkpoint list requires exactly one run_id")
		}
		text, err := RunCheckpointList(e, args[1])
		if err != nil {
			return failRefusal(e, err)
		}
		e.printLine("%s", text)
		return OK
	case "diff":
		if len(args) != 2 && len(args) != 3 {
			return usageError(e, "checkpoint diff requires <run_id> [from..to]")
		}
		rangeSpec := ""
		if len(args) == 3 {
			rangeSpec = args[2]
		}
		text, err := RunCheckpointDiff(e, args[1], rangeSpec)
		if err != nil {
			return failRefusal(e, err)
		}
		e.printLine("%s", text)
		return OK
	case "restore":
		if len(args) != 3 {
			return usageError(e, "checkpoint restore requires <run_id> <commit-id>")
		}
		text, err := RunCheckpointRestoreCLI(e, args[1], args[2])
		if err != nil {
			return failRefusal(e, err)
		}
		e.printLine("%s", text)
		return OK
	default:
		return usageError(e, "unknown checkpoint subcommand: "+args[0])
	}
}
