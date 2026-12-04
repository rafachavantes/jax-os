package flow

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

func readManifestField(repo, runID, field string) string {
	data, err := readManifestNoFollow(filepath.Join(manifestDir(repo, runID), "manifest.json"))
	if err != nil {
		return ""
	}
	return strValue(data, field)
}

func snapshotEvidence(testsPath string) ([]byte, bool, func()) {
	info, err := os.Lstat(testsPath)
	existed := err == nil && info.Mode().IsRegular()
	var before []byte
	if existed {
		before, _ = os.ReadFile(testsPath)
	}
	restore := func() {
		if info, err := os.Lstat(testsPath); err == nil && info.Mode()&os.ModeSymlink != 0 {
			return
		}
		if existed {
			_ = os.WriteFile(testsPath, before, 0o644)
		} else {
			_ = os.Remove(testsPath)
		}
	}
	return before, existed, restore
}

func verifyOrReuse(e *Env, args ReviewArgs, worktree, testsPath string, existing []byte, existed bool, restore func(), builderRunID, verifyCmd, buildCmd string, finished map[string]any) (map[string]any, error) {
	headProbe := e.run([]string{"git", "rev-parse", "HEAD"}, worktree)
	currentHead := ""
	if headProbe.Code == 0 {
		currentHead = strings.TrimSpace(headProbe.Stdout)
	}
	porcelain := e.run([]string{"git", "status", "--porcelain"}, worktree)
	requested := []string{verifyCmd}
	if buildCmd != "" {
		requested = append(requested, buildCmd)
	}
	redacted := make([]string, len(requested))
	for i, cmd := range requested {
		redacted[i] = coreRedact(cmd)
	}
	var frames []testFrame
	parseError := "tests-file-missing"
	if existed {
		parsed, parseErr := ParseTestsFrames(string(existing), redacted)
		parseError = parseErr
		for _, code := range parsed {
			frames = append(frames, testFrame{ExitCode: code})
		}
	}
	shouldReuse, reason := decideVerifyReuse(
		currentHead != "" && currentHead == strValue(finished, "head_sha"),
		porcelain.Code == 0 && porcelain.Stdout == "",
		true, frames, parseError,
	)
	if args.Reverify {
		shouldReuse, reason = false, "reverify-forced"
	}
	if shouldReuse {
		e.printLine("verification reused from build `%s` at `%s`\n", builderRunID, currentHead)
		return map[string]any{
			"mode": "reused", "reason": reason,
			"source_build_run_id": builderRunID, "head_sha": currentHead,
		}, nil
	}
	e.printLine("verification rerun: %s\n", reason)
	verifyFrames := runVerifyCommands(e, worktree, verifyCmd, buildCmd)
	if !writeVerifyTestsFile(testsPath, verifyFrames, worktree) {
		restore()
		return nil, Refuse("path-outside-allowlist", "hint: evidence path is a symlink or not a regular file: "+testsPath)
	}
	for _, frame := range verifyFrames {
		if frame.Result.Code != 0 {
			return nil, Refuse("verify-failed")
		}
	}
	return map[string]any{
		"mode": "rerun", "reason": reason,
		"source_build_run_id": builderRunID, "head_sha": currentHead,
	}, nil
}

func coreRedact(text string) string { return core.RedactSecrets(text) }
