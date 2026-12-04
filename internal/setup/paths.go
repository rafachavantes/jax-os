package setup

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unicode"
)

// ErrUnsafePath marks a write refused by the containment policy.
var ErrUnsafePath = errors.New("setup-refused: unsafe path")

type guard struct {
	userHome  string
	jaxosHome string
	now       func() time.Time
}

func newGuard(opts Options) *guard {
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	return &guard{userHome: filepath.Clean(opts.UserHome), jaxosHome: filepath.Clean(opts.JaxosHome), now: now}
}

func (g *guard) permitted(path string) bool {
	clean := filepath.Clean(path)
	roots := []string{
		g.jaxosHome,
		filepath.Join(g.userHome, ".claude"),
		filepath.Join(g.userHome, ".codex"),
		filepath.Join(g.userHome, ".gemini", "config"),
		filepath.Join(g.userHome, ".agents", "skills"),
		filepath.Join(g.userHome, ".claude", "skills"),
		filepath.Join(g.userHome, ".codex", "skills"),
		filepath.Join(g.userHome, ".local", "bin"),
		filepath.Join(g.userHome, ".config", "systemd", "user"),
	}
	for _, root := range roots {
		if containsPath(clean, root) {
			return true
		}
	}
	return false
}

func containsPath(path, root string) bool {
	relative, err := filepath.Rel(root, path)
	if err != nil {
		return false
	}
	return relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator)) && !filepath.IsAbs(relative)
}

// checkComponents rejects a symlink on any ancestor or component from the
// filesystem root up to path (including userHome and jaxosHome themselves).
func (g *guard) checkComponents(path string) error {
	clean := filepath.Clean(path)
	if !filepath.IsAbs(clean) {
		return fmt.Errorf("%w: non-absolute path %s", ErrUnsafePath, path)
	}
	relative, err := filepath.Rel(string(filepath.Separator), clean)
	if err != nil {
		return ErrUnsafePath
	}
	current := string(filepath.Separator)
	for _, part := range strings.Split(relative, string(filepath.Separator)) {
		if part == "" || part == "." {
			continue
		}
		current = filepath.Join(current, part)
		info, err := os.Lstat(current)
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		if err != nil {
			return err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("%w: symlinked component %s", ErrUnsafePath, current)
		}
	}
	return nil
}

func (g *guard) readNoSymlink(path string) ([]byte, error) {
	if err := g.checkComponents(path); err != nil {
		return nil, err
	}
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, os.ErrNotExist
	}
	if err != nil {
		return nil, err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("%w: symlinked file %s", ErrUnsafePath, path)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: not a regular file %s", ErrUnsafePath, path)
	}
	return os.ReadFile(path)
}

// ensureDir creates the directory without ever writing through a symlink.
func (g *guard) ensureDir(path string, mode os.FileMode) error {
	clean := filepath.Clean(path)
	if err := g.checkComponents(clean); err != nil {
		return err
	}
	var missing []string
	current := clean
	for {
		info, err := os.Lstat(current)
		if err == nil {
			if info.Mode()&os.ModeSymlink != 0 {
				return fmt.Errorf("%w: symlinked directory %s", ErrUnsafePath, current)
			}
			if !info.IsDir() {
				return fmt.Errorf("%w: not a directory %s", ErrUnsafePath, current)
			}
			break
		}
		if !errors.Is(err, os.ErrNotExist) {
			return err
		}
		parent := filepath.Dir(current)
		if parent == current {
			break
		}
		missing = append(missing, current)
		current = parent
	}
	for i := len(missing) - 1; i >= 0; i-- {
		if err := os.Mkdir(missing[i], mode); err != nil && !errors.Is(err, os.ErrExist) {
			return err
		}
	}
	return nil
}

// backupFile writes an exclusive 0600 copy at <file>.bak-<ts>.
func (g *guard) backupFile(path string) (string, error) {
	if err := g.checkComponents(path); err != nil {
		return "", err
	}
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return "", fmt.Errorf("%w: symlinked file %s", ErrUnsafePath, path)
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("%w: not a regular file %s", ErrUnsafePath, path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	dest := path + ".bak-" + g.now().Format("20060102T150405.000000000")
	fd, err := os.OpenFile(dest, os.O_WRONLY|os.O_CREATE|os.O_EXCL|syscall.O_NOFOLLOW, 0o600)
	if err != nil {
		return "", err
	}
	if _, err := fd.Write(data); err != nil {
		_ = fd.Close()
		return "", err
	}
	if err := fd.Sync(); err != nil {
		_ = fd.Close()
		return "", err
	}
	return dest, fd.Close()
}

// atomicReplace writes data through O_CREAT|O_EXCL|O_NOFOLLOW and renames it
// over the target. The caller refuses symlinked leaves beforehand.
func (g *guard) atomicReplace(path string, data []byte, mode os.FileMode) error {
	if !g.permitted(path) {
		return fmt.Errorf("%w: outside permitted roots %s", ErrUnsafePath, path)
	}
	if err := g.checkComponents(path); err != nil {
		return err
	}
	if info, err := os.Lstat(path); err == nil {
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("%w: symlinked target %s", ErrUnsafePath, path)
		}
		if !info.Mode().IsRegular() {
			return fmt.Errorf("%w: not a regular file %s", ErrUnsafePath, path)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	dir := filepath.Dir(path)
	suffix := make([]byte, 8)
	if _, err := rand.Read(suffix); err != nil {
		return err
	}
	tmp := filepath.Join(dir, "."+filepath.Base(path)+".tmp-"+hex.EncodeToString(suffix))
	fd, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL|syscall.O_NOFOLLOW, mode)
	if err != nil {
		return err
	}
	cleanup := func() {
		_ = fd.Close()
		_ = os.Remove(tmp)
	}
	if _, err := fd.Write(data); err != nil {
		cleanup()
		return err
	}
	if err := fd.Sync(); err != nil {
		cleanup()
		return err
	}
	if err := fd.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// jaxosBinary resolves the running executable to an absolute, symlink-free
// path used by shims, hooks and the systemd unit.
func (g *guard) jaxosBinary(opts Options) (string, error) {
	if opts.Executable == nil {
		return "", errors.New("setup: executable resolver missing")
	}
	exe, err := opts.Executable()
	if err != nil {
		return "", err
	}
	absolute, err := filepath.Abs(exe)
	if err != nil {
		return "", err
	}
	if resolved, err := filepath.EvalSymlinks(absolute); err == nil {
		return resolved, nil
	}
	return absolute, nil
}

const shellMetaChars = ";&|<>()$`\\\"'*?[]{}~#!"

func shellSafePath(path string) error {
	if path == "" {
		return fmt.Errorf("setup-refused: empty path cannot be embedded in a hook command")
	}
	for _, r := range path {
		if r <= 0x1f || r == 0x7f || unicode.IsControl(r) || unicode.IsSpace(r) || strings.ContainsRune(shellMetaChars, r) {
			return fmt.Errorf("setup-refused: path %q cannot be embedded in a hook command", path)
		}
	}
	return nil
}

func symlinkAtomic(path, target string) error {
	suffix := make([]byte, 8)
	if _, err := rand.Read(suffix); err != nil {
		return err
	}
	dir := filepath.Dir(path)
	tmp := filepath.Join(dir, "."+filepath.Base(path)+".tmp-"+hex.EncodeToString(suffix))
	if err := os.Symlink(target, tmp); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// installShim creates or updates one managed CLI shim.
func (g *guard) installShim(path, target string) (string, error) {
	if !g.permitted(path) {
		return "", fmt.Errorf("%w: outside permitted roots %s", ErrUnsafePath, path)
	}
	if err := g.ensureDir(filepath.Dir(path), 0o755); err != nil {
		return "", err
	}
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return "create", symlinkAtomic(path, target)
	}
	if err != nil {
		return "", err
	}
	switch {
	case info.Mode()&os.ModeSymlink != 0:
		resolved, resolveErr := filepath.EvalSymlinks(path)
		if resolveErr == nil && filepath.Clean(resolved) == filepath.Clean(target) {
			return "keep", nil
		}
		return "update", symlinkAtomic(path, target)
	case info.Mode().IsRegular():
		if _, err := g.backupFile(path); err != nil {
			return "", err
		}
		return "update", symlinkAtomic(path, target)
	default:
		return "", fmt.Errorf("%w: shim target is not a regular file or symlink %s", ErrUnsafePath, path)
	}
}
