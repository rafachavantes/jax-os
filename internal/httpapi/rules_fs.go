package httpapi

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

// rulePaths returns the four fixed managed targets; nothing here is ever
// derived from request input beyond selecting one of these keys.
func rulePaths(userHome, claudeConfigDir, codexHome string) map[string]string {
	claudeDir := claudeConfigDir
	if claudeDir == "" {
		claudeDir = filepath.Join(userHome, ".claude")
	}
	codexDir := codexHome
	if codexDir == "" {
		codexDir = filepath.Join(userHome, ".codex")
	}
	return map[string]string{
		string(core.AppClaude):   filepath.Join(claudeDir, "CLAUDE.md"),
		string(core.AppCodex):    filepath.Join(codexDir, "AGENTS.md"),
		string(core.AppOpencode): filepath.Join(userHome, ".config", "opencode", "AGENTS.md"),
		string(core.AppAgy):      filepath.Join(userHome, ".gemini", "config", "AGENTS.md"),
	}
}

// displayPath renders a managed target with the home directory as "~".
func displayPath(absPath, userHome string) string {
	home := filepath.Clean(userHome)
	if absPath == home || strings.HasPrefix(absPath, home+string(filepath.Separator)) {
		return "~" + absPath[len(home):]
	}
	return absPath
}

type ruleFileRead struct {
	Raw *string
	Buf []byte
	Err string
}

// readRuleFileRaw is lstat-first: a symlink at the target is an error, never
// a followed read.
func readRuleFileRaw(absPath string) ruleFileRead {
	info, err := os.Lstat(absPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return ruleFileRead{}
		}
		return ruleFileRead{Err: err.Error()}
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return ruleFileRead{Err: "target is a symlink"}
	}
	buf, err := os.ReadFile(absPath)
	if err != nil {
		return ruleFileRead{Err: err.Error()}
	}
	raw := string(buf)
	return ruleFileRead{Raw: &raw, Buf: buf}
}

func hashOrAbsent(buf []byte) string {
	if buf == nil {
		return core.AbsentHash
	}
	return core.SHA256Hex(buf)
}

var errSymlinkInPath = errors.New("symlink in path")

// assertNoSymlinkInPath walks every existing component from the filesystem
// root; a component that does not exist yet is fine (MkdirAll creates it).
func assertNoSymlinkInPath(path string) error {
	absPath, err := filepath.Abs(path)
	if err != nil {
		return err
	}
	sep := string(filepath.Separator)
	current := sep
	for _, part := range strings.Split(strings.TrimPrefix(filepath.Clean(absPath), sep), sep) {
		if part == "" {
			continue
		}
		current = filepath.Join(current, part)
		info, err := os.Lstat(current)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return errSymlinkInPath
		}
	}
	return nil
}

type ruleApplyResult struct {
	OK     bool
	Bytes  int
	Backup *string
	Reason string
	Error  string
}

// RuleFileApplier holds the per-target busy lock and the injectable seams the
// deterministic failure-path tests need.
type RuleFileApplier struct {
	mu      sync.Mutex
	busy    map[string]struct{}
	randHex func() (string, error)
	rename  func(oldpath, newpath string) error
}

func defaultRandHex() (string, error) {
	buf := make([]byte, 3)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	return hex.EncodeToString(buf), nil
}

func newRuleFileApplier() *RuleFileApplier {
	return &RuleFileApplier{
		busy:    make(map[string]struct{}),
		randHex: defaultRandHex,
		rename:  os.Rename,
	}
}

func (a *RuleFileApplier) nextHex() (string, error) {
	if a.randHex == nil {
		return defaultRandHex()
	}
	return a.randHex()
}

func (a *RuleFileApplier) renameFile(oldpath, newpath string) error {
	if a.rename == nil {
		return os.Rename(oldpath, newpath)
	}
	return a.rename(oldpath, newpath)
}

func fsError(err error) ruleApplyResult {
	return ruleApplyResult{Reason: "fs-error", Error: err.Error()}
}

// Apply performs the whole guard -> backup -> temp -> rename sequence.
func (a *RuleFileApplier) Apply(targetPath, expectedContent, clientHash string, now time.Time) ruleApplyResult {
	absTarget, err := filepath.Abs(targetPath)
	if err != nil {
		return fsError(err)
	}
	targetPath = absTarget
	a.mu.Lock()
	if a.busy == nil {
		a.busy = make(map[string]struct{})
	}
	if _, busy := a.busy[targetPath]; busy {
		a.mu.Unlock()
		return ruleApplyResult{Reason: "stale"}
	}
	a.busy[targetPath] = struct{}{}
	a.mu.Unlock()
	defer func() {
		a.mu.Lock()
		delete(a.busy, targetPath)
		a.mu.Unlock()
	}()

	if err := assertNoSymlinkInPath(targetPath); err != nil {
		if errors.Is(err, errSymlinkInPath) {
			return ruleApplyResult{Reason: "symlink"}
		}
		return fsError(err)
	}

	currentBuf, err := os.ReadFile(targetPath)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return fsError(err)
		}
		currentBuf = nil
	}
	if hashOrAbsent(currentBuf) != clientHash {
		return ruleApplyResult{Reason: "stale"}
	}

	targetMode := os.FileMode(0o600)
	if currentBuf != nil {
		if info, err := os.Lstat(targetPath); err == nil {
			targetMode = info.Mode().Perm()
		} else {
			targetMode = 0o600
		}
	}

	dir := filepath.Dir(targetPath)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fsError(err)
	}

	var backupName *string
	if currentBuf != nil {
		suffix, err := a.nextHex()
		if err != nil {
			return fsError(err)
		}
		name := ".bak-jaxrules-" + db.FormatTS(now) + "-" + suffix
		f, err := os.OpenFile(filepath.Join(dir, name), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err != nil {
			return fsError(err)
		}
		if _, err := f.Write(currentBuf); err != nil {
			_ = f.Close()
			return fsError(err)
		}
		if err := f.Sync(); err != nil {
			_ = f.Close()
			return fsError(err)
		}
		if err := f.Close(); err != nil {
			return fsError(err)
		}
		backupName = &name
	}

	suffix, err := a.nextHex()
	if err != nil {
		return fsError(err)
	}
	tmpPath := filepath.Join(dir, ".tmp-jaxrules-"+suffix)
	f, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		// The colliding name belongs to someone else: never delete it.
		return fsError(err)
	}
	writeErr := func() error {
		if _, err := f.Write([]byte(expectedContent)); err != nil {
			return err
		}
		if err := f.Chmod(targetMode); err != nil {
			return err
		}
		if err := f.Sync(); err != nil {
			return err
		}
		return f.Close()
	}()
	if writeErr != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return fsError(writeErr)
	}
	if err := a.renameFile(tmpPath, targetPath); err != nil {
		_ = os.Remove(tmpPath)
		return fsError(err)
	}
	return ruleApplyResult{OK: true, Bytes: len(expectedContent), Backup: backupName}
}
