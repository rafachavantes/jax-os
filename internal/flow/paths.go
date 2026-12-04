package flow

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
)

var secretSuffixes = []string{".pem", ".key"}

var publicEnvTemplates = map[string]bool{
	".env.example": true, ".env.sample": true, ".env.template": true,
}

// IsSecretPath mirrors jax_init._is_secret_path.

func IsSecretPath(path string) bool {
	lowered := strings.ToLower(filepath.Base(path))
	if publicEnvTemplates[lowered] {
		return false
	}
	if strings.HasPrefix(lowered, ".env") {
		return true
	}
	for _, suffix := range secretSuffixes {
		if strings.HasSuffix(lowered, suffix) {
			return true
		}
	}
	if strings.HasPrefix(lowered, "id_rsa") {
		return true
	}
	return strings.Contains(lowered, "credentials") || strings.Contains(lowered, "secret")
}

// SafeRunSubpath resolves <repo>/.local/<subdir>/<runID><suffix>, refusing a
// non-canonical run id or any escape from the base directory.

func ResolveLoose(path string) string {
	abs, err := filepath.Abs(path)
	if err != nil {
		return path
	}
	return resolveLooseAbs(abs, 0)
}

func resolveLooseAbs(abs string, depth int) string {
	if depth > 40 {
		return abs
	}
	parts := strings.Split(strings.TrimPrefix(abs, string(filepath.Separator)), string(filepath.Separator))
	cur := string(filepath.Separator)
	for i, part := range parts {
		if part == "" || part == "." {
			continue
		}
		next := filepath.Join(cur, part)
		info, err := os.Lstat(next)
		if err != nil {
			return filepath.Join(append([]string{next}, parts[i+1:]...)...)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			target, err := os.Readlink(next)
			if err != nil {
				return filepath.Join(append([]string{next}, parts[i+1:]...)...)
			}
			if !filepath.IsAbs(target) {
				target = filepath.Join(cur, target)
			}
			combined := target
			if i+1 < len(parts) {
				combined = filepath.Join(append([]string{target}, parts[i+1:]...)...)
			}
			return resolveLooseAbs(filepath.Clean(combined), depth+1)
		}
		cur = next
	}
	return cur
}

// Contained reports whether path resolves inside root (equality included).

func Contained(path, root string) bool {
	resolvedPath := ResolveLoose(path)
	resolvedRoot := ResolveLoose(root)
	rel, err := filepath.Rel(resolvedRoot, resolvedPath)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)))
}

func SafeRunSubpath(repo, subdir, runID, suffix string) (string, bool) {
	if !core.RunIDRe.MatchString(runID) {
		return "", false
	}
	base := ResolveLoose(filepath.Join(repo, ".local", subdir))
	candidate := ResolveLoose(filepath.Join(base, runID+suffix))
	if !Contained(candidate, base) {
		return "", false
	}
	return candidate, true
}

// ReadCappedNoFollow reads a regular file without following a final symlink.
// O_NONBLOCK keeps a FIFO from ever blocking; Fstat then rejects it.

func ReadCappedNoFollow(path string, cap int64) ([]byte, bool) {
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, false
	}
	f := os.NewFile(uintptr(fd), path)
	defer func() { _ = f.Close() }()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return nil, false
	}
	data, err := io.ReadAll(io.LimitReader(f, cap+1))
	if err != nil || int64(len(data)) > cap {
		return nil, false
	}
	return data, true
}

func strValue(m map[string]any, key string) string {
	if m == nil {
		return ""
	}
	if v, ok := m[key].(string); ok {
		return v
	}
	return ""
}

func hasKey(m map[string]any, key string) bool {
	if m == nil {
		return false
	}
	_, ok := m[key]
	return ok
}

// ISO8601 mirrors Python `dt.isoformat(timespec="seconds")` for an aware local
// time.

func ISO8601(t time.Time) string {
	return t.Format("2006-01-02T15:04:05-07:00")
}
