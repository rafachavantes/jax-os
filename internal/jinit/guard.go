package jinit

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
	"unicode/utf8"

	"golang.org/x/sys/unix"
)

func containsPath(path, root string) bool {
	relative, err := filepath.Rel(root, path)
	if err != nil {
		return false
	}
	return relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator)) && !filepath.IsAbs(relative)
}

// resolvePath is Path.resolve(): absolute, symlinks of the existing prefix
// resolved, missing trailing components appended unchanged.
func resolvePath(raw string) (string, error) {
	absolute, err := filepath.Abs(raw)
	if err != nil {
		return "", err
	}
	current := absolute
	var missing []string
	for {
		if _, err := os.Lstat(current); err == nil {
			resolved, err := filepath.EvalSymlinks(current)
			if err != nil {
				return "", err
			}
			for i := len(missing) - 1; i >= 0; i-- {
				resolved = filepath.Join(resolved, missing[i])
			}
			return filepath.Clean(resolved), nil
		}
		parent := filepath.Dir(current)
		if parent == current {
			return filepath.Clean(absolute), nil
		}
		missing = append(missing, filepath.Base(current))
		current = parent
	}
}

func nearestExistingAncestor(path string) (string, error) {
	for candidate := path; ; candidate = filepath.Dir(candidate) {
		if _, err := os.Lstat(candidate); err == nil {
			return candidate, nil
		}
		parent := filepath.Dir(candidate)
		if parent == candidate {
			return "", errors.New("no ancestor")
		}
	}
}

func writeNew(path string, data []byte, mode os.FileMode) error {
	fd, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL|syscall.O_NOFOLLOW, mode)
	if err != nil {
		return err
	}
	if _, err := fd.Write(data); err != nil {
		_ = fd.Close()
		return err
	}
	return fd.Close()
}

func writeFileAtomicNoReplace(dir, name string, data []byte, mode uint32) (bool, error) {
	dirfd, err := unix.Open(dir, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return false, err
	}
	defer func() { _ = unix.Close(dirfd) }()

	var randBuf [8]byte
	if _, err := rand.Read(randBuf[:]); err != nil {
		return false, err
	}
	tmpName := fmt.Sprintf(".%s.tmp.%d.%s", name, os.Getpid(), hex.EncodeToString(randBuf[:]))
	tmpfd, err := unix.Openat(dirfd, tmpName, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, mode)
	if err != nil {
		return false, err
	}
	unlinkTmp := func() { _ = unix.Unlinkat(dirfd, tmpName, 0) }
	f := os.NewFile(uintptr(tmpfd), filepath.Join(dir, tmpName))
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		unlinkTmp()
		return false, err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		unlinkTmp()
		return false, err
	}
	if err := f.Close(); err != nil {
		unlinkTmp()
		return false, err
	}
	if err := unix.Renameat2(dirfd, tmpName, dirfd, name, unix.RENAME_NOREPLACE); err != nil {
		unlinkTmp()
		if errors.Is(err, unix.EEXIST) {
			return false, nil
		}
		return false, err
	}
	_ = unix.Fsync(dirfd)
	return true, nil
}

func (o *options) writeStatusSeed(canonical string, seed []byte, st *state, dryRun bool) error {
	const rel = ".jax-os/status.md"
	dest, err := o.resolveDest(canonical, rel)
	if err != nil {
		return err
	}
	if _, err := os.Lstat(dest); err == nil {
		st.kept = append(st.kept, rel)
		return nil
	}
	if !dryRun {
		created, err := writeFileAtomicNoReplace(filepath.Dir(dest), filepath.Base(dest), seed, 0o644)
		if err != nil {
			return readerError(rel)
		}
		if !created {
			st.kept = append(st.kept, rel)
			return nil
		}
	}
	st.record("create", rel)
	return nil
}

func validName(name string) bool {
	if name == "" || strings.Contains(name, "\n") {
		return false
	}
	for _, r := range name {
		if unicode.IsControl(r) {
			return false
		}
	}
	return true
}

func validCommitSubject(text string) bool {
	if text == "" || text != strings.TrimSpace(text) || !utf8.ValidString(text) {
		return false
	}
	for _, r := range text {
		if unicode.IsControl(r) || r == '\ufeff' {
			return false
		}
	}
	return !strings.Contains(strings.ToLower(text), "co-authored-by")
}

var (
	publicEnvTemplates = map[string]struct{}{
		".env.example": {}, ".env.sample": {}, ".env.template": {},
	}
	secretSuffixes = []string{".pem", ".key"}
	secretParts    = []string{"credentials", "secret"}
)

func isSecretPath(relPath string) bool {
	lowered := strings.ToLower(filepath.Base(relPath))
	if _, ok := publicEnvTemplates[lowered]; ok {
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
	for _, part := range secretParts {
		if strings.Contains(lowered, part) {
			return true
		}
	}
	return false
}

func detectBuilder(lookup func(string) (string, bool)) string {
	if v, ok := lookup("CLAUDECODE"); ok && v != "" {
		return "claude-code"
	}
	if v, ok := lookup("CODEX_THREAD_ID"); ok && v != "" {
		return "codex"
	}
	if v, ok := lookup("ANTIGRAVITY_AGENT"); ok && v != "" {
		return "agy"
	}
	if v, ok := lookup("ANTIGRAVITY_CONVERSATION_ID"); ok && v != "" {
		return "agy"
	}
	return "tech-lead"
}

func isoTimestamp(t time.Time) string {
	return t.Format("2006-01-02T15:04:05-07:00")
}

func statusSeed(name, branch, builder string, now time.Time) []byte {
	return []byte("---\n" +
		"project: " + name + "\n" +
		"stage: spec\n" +
		"builder: " + builder + "\n" +
		"branch: " + branch + "\n" +
		"updated: " + isoTimestamp(now) + "\n" +
		"---\n\n" +
		"## Now\n" +
		"Initialised by jax-init; first spec pending.\n")
}
