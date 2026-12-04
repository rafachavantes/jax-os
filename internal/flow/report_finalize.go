package flow

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
)

func noFollowOpenInside(path, root string) (int, bool) {
	resolved := ResolveLoose(path)
	if !Contained(resolved, root) {
		return -1, false
	}
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return -1, false
	}
	var opened, named unix.Stat_t
	if err := unix.Fstat(fd, &opened); err != nil {
		_ = unix.Close(fd)
		return -1, false
	}
	if err := unix.Lstat(path, &named); err != nil || opened.Ino != named.Ino || opened.Dev != named.Dev {
		_ = unix.Close(fd)
		return -1, false
	}
	return fd, true
}

// FinalizeBuilderReport validates and locks the builder's own report.md at paths.Report.
func FinalizeBuilderReport(e *Env, worktree, reportPath, runID, project, phase string) (string, string, string) {
	if _, err := os.Lstat(reportPath); err != nil {
		if os.IsNotExist(err) {
			return "missing", "Report missing", ""
		}
		return "invalid", "", ""
	}
	fd, ok := noFollowOpenInside(reportPath, worktree)
	if !ok {
		return "invalid", "", ""
	}
	file := os.NewFile(uintptr(fd), reportPath)
	raw, readErr := io.ReadAll(io.LimitReader(file, reportFinalizeCap+1))
	_ = file.Close()
	if readErr != nil || len(raw) > reportFinalizeCap {
		return "invalid", "", ""
	}
	text := string(raw)
	validation := ValidateReport(text, runID, project, "builder", phase)
	if validation.Status != "ok" {
		return "invalid", "Report invalid", validation.Outcome
	}
	fd2, ok := noFollowOpenInside(reportPath, worktree)
	if !ok {
		return "invalid", "", validation.Outcome
	}
	defer func() { _ = unix.Close(fd2) }()
	if err := unix.Fchmod(fd2, 0o444); err != nil {
		return "invalid", "", validation.Outcome
	}
	return "ok", validation.Summary, validation.Outcome
}

func atomicFinalize(path, content, reportsRoot string, lock bool) error {
	rootResolved := ResolveLoose(reportsRoot)
	dest := ResolveLoose(path)
	if !Contained(dest, rootResolved) {
		return fmt.Errorf("finalize escapes")
	}
	if info, err := os.Lstat(path); err == nil && info.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("destination is a symlink")
	}
	if info, err := os.Lstat(filepath.Dir(path)); err == nil && info.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("destination is a symlink")
	}
	var random [16]byte
	if _, err := rand.Read(random[:]); err != nil {
		return err
	}
	tmp := filepath.Join(filepath.Dir(path), "."+filepath.Base(path)+"."+hex.EncodeToString(random[:])+".tmp")
	fd, err := unix.Open(tmp, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return err
	}
	file := os.NewFile(uintptr(fd), tmp)
	remove := true
	defer func() {
		if remove {
			_ = os.Remove(tmp)
		}
	}()
	if _, err := file.WriteString(content); err != nil {
		_ = file.Close()
		return err
	}
	if err := file.Sync(); err != nil {
		_ = file.Close()
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	remove = false
	if lock {
		if err := os.Chmod(path, 0o444); err != nil {
			return err
		}
	}
	return nil
}

// FinalizeReviewerReport validates the reviewer's raw output and finalizes report.md.
func FinalizeReviewerReport(e *Env, paths RunPaths, runID, project, phase string) (status, summary, outcome string, findings map[string]int) {
	raw, ok := ReadCappedNoFollow(paths.ReviewerOutput, reportFinalizeCap)
	if !ok {
		return "missing", "Report missing", "", nil
	}
	text := string(raw)
	validation := ValidateReport(text, runID, project, "reviewer", phase)
	if validation.Status != "ok" {
		if _, err := os.Lstat(paths.Report); err != nil {
			_ = atomicFinalize(paths.Report, text, filepath.Dir(paths.Report), false)
		}
		return "invalid", "Report invalid", validation.Outcome, nil
	}
	if err := atomicFinalize(paths.Report, text, filepath.Dir(paths.Report), true); err != nil {
		return "invalid", "Report invalid", validation.Outcome, nil
	}
	return "ok", validation.Summary, validation.Outcome, CountFindings(text, validation.Summary)
}

// payloadJSONSize measures the payload the way the TS ingress validator does:
// re-serialized UTF-8 bytes with non-ASCII characters kept raw.
func payloadJSONSize(payload map[string]any) int {
	var buf strings.Builder
	encoder := json.NewEncoder(&buf)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(payload); err != nil {
		return 0
	}
	return len(strings.TrimRight(buf.String(), "\n"))
}
