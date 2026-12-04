package configedit

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"

	"golang.org/x/sys/unix"
)

// ReadFileCapped reads a protected regular file without following the leaf or
// any symlinked ancestor. A missing file returns (nil, nil). The prefix selects
// the refusal-code family ("agent-settings" or "inventory").
func ReadFileCapped(path string, cap int64, prefix string) ([]byte, error) {
	return ReadFileNoFollowAncestors(path, cap, prefix)
}

func readAllCap(fd int, cap int64, prefix string) ([]byte, error) {
	buf := make([]byte, 0, 4096)
	tmp := make([]byte, 32*1024)
	var total int64
	for {
		n, err := unix.Read(fd, tmp)
		if n > 0 {
			total += int64(n)
			if total > cap {
				return nil, Refuse(prefix + "-too-large")
			}
			buf = append(buf, tmp[:n]...)
		}
		if errors.Is(err, io.EOF) || n == 0 && err == nil {
			return buf, nil
		}
		if err != nil {
			return nil, Refuse(prefix + "-permissions")
		}
	}
}

// ReadFileProtected reads a 128 KiB agent-settings file.
func ReadFileProtected(path string) ([]byte, error) {
	return ReadFileCapped(path, 128*1024, "agent-settings")
}

// SourceToken returns "absent" or the SHA-256 hex digest of a native source.
func SourceToken(path string, cap int64, prefix string) (string, error) {
	raw, err := ReadFileCapped(path, cap, prefix)
	if err != nil {
		return "", err
	}
	if raw == nil {
		return "absent", nil
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}

// FileCandidate is one staged publication target.
type FileCandidate struct {
	Path    string
	Content []byte
	Cap     int64
}

type stagedFile struct {
	parentFD int
	leaf     string
	tmp      string
	kind     string
}

func randomSuffix() string {
	buf := make([]byte, 4)
	if _, err := rand.Read(buf); err != nil {
		return "00000000"
	}
	return hex.EncodeToString(buf)
}

func backupFile(parentFD int, leaf, artifactID string, cap int64) error {
	var st unix.Stat_t
	err := unix.Fstatat(parentFD, leaf, &st, unix.AT_SYMLINK_NOFOLLOW)
	if errors.Is(err, unix.ENOENT) {
		return nil
	}
	if err != nil {
		return Refuse("agent-settings-permissions")
	}
	if st.Mode&unix.S_IFMT == unix.S_IFLNK {
		return Refuse("agent-settings-symlink")
	}
	if st.Mode&unix.S_IFMT != unix.S_IFREG {
		return Refuse("agent-settings-not-file")
	}
	fd, err := unix.Openat(parentFD, leaf, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return Refuse("agent-settings-permissions")
	}
	defer func() { _ = unix.Close(fd) }()
	raw, err := readAllCap(fd, cap, "agent-settings")
	if err != nil {
		return err
	}
	return writeNew(parentFD, leaf+".bak-"+artifactID, raw, 0o600)
}

func writeNew(parentFD int, name string, data []byte, mode uint32) error {
	fd, err := unix.Openat(parentFD, name, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		if errors.Is(err, unix.EEXIST) {
			return Refuse("inventory-destination-exists")
		}
		return Refuse("agent-settings-permissions")
	}
	if err := unix.Fchmod(fd, mode); err != nil {
		_ = unix.Close(fd)
		_ = unix.Unlinkat(parentFD, name, 0)
		return Refuse("agent-settings-permissions")
	}
	if err := writeAll(fd, data); err != nil {
		_ = unix.Close(fd)
		_ = unix.Unlinkat(parentFD, name, 0)
		return err
	}
	if err := unix.Fsync(fd); err != nil {
		_ = unix.Close(fd)
		_ = unix.Unlinkat(parentFD, name, 0)
		return Refuse("agent-settings-permissions")
	}
	if err := unix.Close(fd); err != nil {
		_ = unix.Unlinkat(parentFD, name, 0)
		return Refuse("agent-settings-permissions")
	}
	return nil
}

func writeAll(fd int, data []byte) error {
	for len(data) > 0 {
		n, err := unix.Write(fd, data)
		if err != nil || n == 0 {
			return Refuse("agent-settings-permissions")
		}
		data = data[n:]
	}
	return nil
}

func existingMode(parentFD int, leaf string) uint32 {
	var st unix.Stat_t
	if err := unix.Fstatat(parentFD, leaf, &st, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		return 0o600
	}
	mode := st.Mode & 0o777
	if mode == 0 {
		return 0o600
	}
	return mode
}

func stageFile(parentFD int, leaf string, data []byte, mode uint32) (string, error) {
	tmp := "." + leaf + "." + itoa(os.Getpid()) + "." + randomSuffix() + ".tmp"
	if err := writeNew(parentFD, tmp, data, mode); err != nil {
		return "", err
	}
	return tmp, nil
}

func itoa(v int) string {
	return string(appendInt(nil, int64(v)))
}

func appendInt(dst []byte, v int64) []byte {
	if v == 0 {
		return append(dst, '0')
	}
	negative := v < 0
	if negative {
		v = -v
	}
	var buf [20]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	if negative {
		i--
		buf[i] = '-'
	}
	return append(dst, buf[i:]...)
}

func cleanupStaged(staged []stagedFile) {
	for _, item := range staged {
		if item.tmp != "" {
			_ = unix.Unlinkat(item.parentFD, item.tmp, 0)
		}
		_ = unix.Close(item.parentFD)
	}
}

// PublishRenameHook, when non-nil, runs immediately before each publish
// rename. It exists for tests that simulate an external writer during publish;
// production leaves it nil.
var PublishRenameHook func(kind, leaf string)

// PublishTwoPhase stages native files and the settings document, re-checks
// state through verify, publishes natives first and settings last, and reports
// a partial publication as activation-pending.
func PublishTwoPhase(artifactID string, native []FileCandidate, settings *FileCandidate, verify func() error) (bool, error) {
	staged := []stagedFile{}
	fail := func(err error) (bool, error) {
		cleanupStaged(staged)
		return false, err
	}
	stage := func(candidate FileCandidate, kind string) error {
		parent := filepath.Dir(candidate.Path)
		leaf := filepath.Base(candidate.Path)
		parentFD, err := OpenDirNoFollow(parent, true)
		if err != nil {
			return err
		}
		if err := RequireSameDirectory(parentFD, parent); err != nil {
			_ = unix.Close(parentFD)
			return err
		}
		if err := backupFile(parentFD, leaf, artifactID, candidate.Cap); err != nil {
			_ = unix.Close(parentFD)
			return err
		}
		mode := existingMode(parentFD, leaf)
		tmp, err := stageFile(parentFD, leaf, candidate.Content, mode)
		if err != nil {
			_ = unix.Close(parentFD)
			return err
		}
		staged = append(staged, stagedFile{parentFD: parentFD, leaf: leaf, tmp: tmp, kind: kind})
		return nil
	}
	for _, candidate := range native {
		if err := stage(candidate, "native"); err != nil {
			return fail(err)
		}
	}
	if settings != nil {
		if err := stage(*settings, "settings"); err != nil {
			return fail(err)
		}
	}
	if verify != nil {
		if err := verify(); err != nil {
			return fail(err)
		}
	}
	nativePublished := false
	settingsPublished := false
	for i := range staged {
		item := &staged[i]
		if item.kind != "native" {
			continue
		}
		if PublishRenameHook != nil {
			PublishRenameHook(item.kind, item.leaf)
		}
		if err := unix.Renameat(item.parentFD, item.tmp, item.parentFD, item.leaf); err != nil {
			if nativePublished {
				cleanupStaged(staged)
				return true, nil
			}
			return fail(refuseRename(err))
		}
		item.tmp = ""
		_ = unix.Fsync(item.parentFD)
		nativePublished = true
	}
	for i := range staged {
		item := &staged[i]
		if item.kind != "settings" {
			continue
		}
		if PublishRenameHook != nil {
			PublishRenameHook(item.kind, item.leaf)
		}
		if err := unix.Renameat(item.parentFD, item.tmp, item.parentFD, item.leaf); err != nil {
			cleanupStaged(staged)
			if nativePublished && !settingsPublished {
				return true, nil
			}
			return false, refuseRename(err)
		}
		item.tmp = ""
		_ = unix.Fsync(item.parentFD)
		settingsPublished = true
	}
	for i := range staged {
		_ = unix.Close(staged[i].parentFD)
		staged[i].parentFD = -1
	}
	_ = nativePublished
	_ = settingsPublished
	return false, nil
}

func refuseRename(err error) error {
	if errors.Is(err, unix.EXDEV) {
		return Refuse("inventory-cross-device")
	}
	return Refuse("agent-settings-permissions")
}

// PublishFileAtomic replaces one native file after verifying its exact current
// bytes, taking an exclusive backup first.
func PublishFileAtomic(targetPath string, expectedRaw, newContent []byte, artifactID string) error {
	parent := filepath.Dir(targetPath)
	leaf := filepath.Base(targetPath)
	parentFD, err := OpenDirNoFollow(parent, true)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(parentFD) }()
	if err := RequireSameDirectory(parentFD, parent); err != nil {
		return err
	}
	current, err := ReadFileCapped(targetPath, SourceCap, "inventory")
	if err != nil {
		return err
	}
	if !bytesEqual(current, expectedRaw) {
		return Refuse("inventory-source-changed")
	}
	if err := backupFile(parentFD, leaf, artifactID, SourceCap); err != nil {
		return err
	}
	mode := existingMode(parentFD, leaf)
	tmp, err := stageFile(parentFD, leaf, newContent, mode)
	if err != nil {
		return err
	}
	if PublishRenameHook != nil {
		PublishRenameHook("atomic", leaf)
	}
	// Re-verify directory identity and exact target bytes immediately before
	// the rename so an intervening writer is never overwritten.
	if err := RequireSameDirectory(parentFD, parent); err != nil {
		_ = unix.Unlinkat(parentFD, tmp, 0)
		return err
	}
	latest, err := readFileAt(parentFD, leaf, SourceCap, "inventory")
	if err != nil {
		_ = unix.Unlinkat(parentFD, tmp, 0)
		return err
	}
	if !bytesEqual(latest, expectedRaw) {
		_ = unix.Unlinkat(parentFD, tmp, 0)
		return Refuse("inventory-source-changed")
	}
	if err := unix.Renameat(parentFD, tmp, parentFD, leaf); err != nil {
		_ = unix.Unlinkat(parentFD, tmp, 0)
		return refuseRename(err)
	}
	return unix.Fsync(parentFD)
}

func readFileAt(parentFD int, leaf string, cap int64, prefix string) ([]byte, error) {
	fd, err := unix.Openat(parentFD, leaf, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		if errors.Is(err, unix.ENOENT) {
			return nil, nil
		}
		if errors.Is(err, unix.ELOOP) {
			return nil, Refuse(prefix + "-symlink")
		}
		return nil, Refuse(prefix + "-permissions")
	}
	defer func() { _ = unix.Close(fd) }()
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		return nil, Refuse(prefix + "-permissions")
	}
	if st.Mode&unix.S_IFMT != unix.S_IFREG {
		return nil, Refuse(prefix + "-not-file")
	}
	return readAllCap(fd, cap, prefix)
}

func bytesEqual(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
