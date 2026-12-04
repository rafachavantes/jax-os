package configedit

import (
	"errors"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
)

// LockClaim is an exclusive non-blocking flock over the configuration lock
// file, together with the verified parent directory descriptor.
type LockClaim struct {
	lockFD   int
	parentFD int
}

// Close releases the flock and every descriptor.
func (c *LockClaim) Close() error {
	var first error
	if c.lockFD >= 0 {
		if err := unix.Close(c.lockFD); err != nil {
			first = err
		}
		c.lockFD = -1
	}
	if c.parentFD >= 0 {
		if err := unix.Close(c.parentFD); err != nil && first == nil {
			first = err
		}
		c.parentFD = -1
	}
	return first
}

func refusalForOpen(err error) error {
	switch {
	case errors.Is(err, unix.ELOOP):
		return Refuse("agent-settings-symlink")
	case errors.Is(err, unix.EWOULDBLOCK), errors.Is(err, unix.EAGAIN):
		return Refuse("agent-settings-permissions")
	default:
		return Refuse("agent-settings-permissions")
	}
}

// OpenDirNoFollow walks an absolute path component by component from "/" using
// O_NOFOLLOW, permitting root-owned ancestors but requiring the final directory
// to be owned by the current uid. Missing components are created 0700 when
// create is true.
func OpenDirNoFollow(path string, create bool) (int, error) {
	if !filepath.IsAbs(path) {
		abs, err := filepath.Abs(path)
		if err != nil {
			return -1, Refuse("agent-settings-permissions")
		}
		path = abs
	}
	fd, err := unix.Open("/", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if err != nil {
		return -1, Refuse("agent-settings-permissions")
	}
	parts := strings.Split(strings.Trim(path, "/"), "/")
	if len(parts) == 1 && parts[0] == "" {
		return fd, nil
	}
	for i, part := range parts {
		var st unix.Stat_t
		err := unix.Fstatat(fd, part, &st, unix.AT_SYMLINK_NOFOLLOW)
		if err != nil {
			if errors.Is(err, unix.ENOENT) && create {
				var parent unix.Stat_t
				if err := unix.Fstat(fd, &parent); err != nil || parent.Uid != uint32(os.Getuid()) || parent.Mode&unix.S_IFMT != unix.S_IFDIR {
					_ = unix.Close(fd)
					return -1, Refuse("agent-settings-permissions")
				}
				if err := unix.Mkdirat(fd, part, 0o700); err != nil && !errors.Is(err, unix.EEXIST) {
					_ = unix.Close(fd)
					return -1, Refuse("agent-settings-permissions")
				}
				if err := unix.Fstatat(fd, part, &st, unix.AT_SYMLINK_NOFOLLOW); err != nil {
					_ = unix.Close(fd)
					return -1, Refuse("agent-settings-permissions")
				}
			} else {
				_ = unix.Close(fd)
				if errors.Is(err, unix.ELOOP) {
					return -1, Refuse("agent-settings-symlink")
				}
				return -1, Refuse("agent-settings-permissions")
			}
		}
		if st.Mode&unix.S_IFMT == unix.S_IFLNK {
			_ = unix.Close(fd)
			return -1, Refuse("agent-settings-symlink")
		}
		if st.Mode&unix.S_IFMT != unix.S_IFDIR {
			_ = unix.Close(fd)
			return -1, Refuse("agent-settings-permissions")
		}
		next, err := unix.Openat(fd, part, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
		if err != nil {
			_ = unix.Close(fd)
			return -1, refusalForOpen(err)
		}
		_ = unix.Close(fd)
		fd = next
		var opened unix.Stat_t
		if err := unix.Fstat(fd, &opened); err != nil || opened.Mode&unix.S_IFMT != unix.S_IFDIR {
			_ = unix.Close(fd)
			return -1, Refuse("agent-settings-permissions")
		}
		if i == len(parts)-1 && opened.Uid != uint32(os.Getuid()) {
			_ = unix.Close(fd)
			return -1, Refuse("agent-settings-permissions")
		}
	}
	return fd, nil
}

// RequireSameDirectory verifies that path currently resolves to the directory
// open at parentFD.
func RequireSameDirectory(parentFD int, path string) error {
	namedFD, err := OpenDirNoFollow(path, false)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(namedFD) }()
	var left, right unix.Stat_t
	if err := unix.Fstat(parentFD, &left); err != nil {
		return Refuse("agent-settings-permissions")
	}
	if err := unix.Fstat(namedFD, &right); err != nil {
		return Refuse("agent-settings-permissions")
	}
	if left.Dev != right.Dev || left.Ino != right.Ino {
		return Refuse("agent-settings-permissions")
	}
	return nil
}

// ClaimLock acquires the configuration lock, enforcing symlink and ownership
// safety along the whole path and inode stability on the final parent and lock.
func ClaimLock(lockPath string) (*LockClaim, error) {
	parent := filepath.Dir(lockPath)
	leaf := filepath.Base(lockPath)
	parentFD, err := OpenDirNoFollow(parent, true)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*LockClaim, error) {
		_ = unix.Close(parentFD)
		return nil, err
	}
	var opened, named unix.Stat_t
	if err := unix.Fstat(parentFD, &opened); err != nil {
		return fail(Refuse("agent-settings-permissions"))
	}
	if err := unix.Stat(parent, &named); err != nil {
		return fail(Refuse("agent-settings-permissions"))
	}
	if named.Mode&unix.S_IFMT != unix.S_IFDIR || named.Uid != uint32(os.Getuid()) ||
		named.Dev != opened.Dev || named.Ino != opened.Ino {
		return fail(Refuse("agent-settings-permissions"))
	}
	var existing unix.Stat_t
	err = unix.Fstatat(parentFD, leaf, &existing, unix.AT_SYMLINK_NOFOLLOW)
	if err != nil && !errors.Is(err, unix.ENOENT) {
		return fail(Refuse("agent-settings-permissions"))
	}
	if err == nil {
		if existing.Mode&unix.S_IFMT == unix.S_IFLNK {
			return fail(Refuse("agent-settings-symlink"))
		}
		if existing.Mode&unix.S_IFMT != unix.S_IFREG || existing.Uid != uint32(os.Getuid()) {
			return fail(Refuse("agent-settings-permissions"))
		}
	}
	lockFD, err := unix.Openat(parentFD, leaf, unix.O_RDWR|unix.O_CREAT|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return fail(refusalForOpen(err))
	}
	claim := &LockClaim{lockFD: lockFD, parentFD: parentFD}
	closeFail := func(err error) (*LockClaim, error) {
		_ = claim.Close()
		return nil, err
	}
	var st unix.Stat_t
	if err := unix.Fstat(lockFD, &st); err != nil {
		return closeFail(Refuse("agent-settings-permissions"))
	}
	if st.Mode&unix.S_IFMT != unix.S_IFREG || st.Uid != uint32(os.Getuid()) {
		return closeFail(Refuse("agent-settings-permissions"))
	}
	if err := unix.Fstatat(parentFD, leaf, &named, unix.AT_SYMLINK_NOFOLLOW); err != nil ||
		named.Dev != st.Dev || named.Ino != st.Ino {
		return closeFail(Refuse("agent-settings-permissions"))
	}
	if err := unix.Fchmod(lockFD, 0o600); err != nil {
		return closeFail(Refuse("agent-settings-permissions"))
	}
	if err := unix.Flock(lockFD, unix.LOCK_EX|unix.LOCK_NB); err != nil {
		return closeFail(refusalForOpen(err))
	}
	namedFD, err := OpenDirNoFollow(parent, false)
	if err != nil {
		return closeFail(err)
	}
	defer func() { _ = unix.Close(namedFD) }()
	var right unix.Stat_t
	if err := unix.Fstat(namedFD, &right); err != nil || right.Dev != opened.Dev || right.Ino != opened.Ino {
		return closeFail(Refuse("agent-settings-permissions"))
	}
	var namedLock unix.Stat_t
	if err := unix.Fstatat(namedFD, leaf, &namedLock, unix.AT_SYMLINK_NOFOLLOW); err != nil ||
		namedLock.Dev != st.Dev || namedLock.Ino != st.Ino {
		return closeFail(Refuse("agent-settings-permissions"))
	}
	return claim, nil
}
