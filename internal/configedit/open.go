package configedit

import (
	"errors"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
)

// openDirNoFollowPrefix walks an absolute directory path from "/" one
// component at a time with O_NOFOLLOW. It permits root-owned ancestors,
// refuses every symlinked component and reports missing paths as (-1, nil).
func openDirNoFollowPrefix(path, prefix string) (int, error) {
	if !filepath.IsAbs(path) {
		abs, err := filepath.Abs(path)
		if err != nil {
			return -1, Refuse(prefix + "-permissions")
		}
		path = abs
	}
	fd, err := unix.Open("/", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if err != nil {
		return -1, Refuse(prefix + "-permissions")
	}
	parts := strings.Split(strings.Trim(path, "/"), "/")
	if len(parts) == 1 && parts[0] == "" {
		return fd, nil
	}
	for _, part := range parts {
		if part == "" {
			continue
		}
		var st unix.Stat_t
		if err := unix.Fstatat(fd, part, &st, unix.AT_SYMLINK_NOFOLLOW); err != nil {
			_ = unix.Close(fd)
			if errors.Is(err, unix.ENOENT) {
				return -1, nil
			}
			return -1, Refuse(prefix + "-permissions")
		}
		if st.Mode&unix.S_IFMT == unix.S_IFLNK {
			_ = unix.Close(fd)
			return -1, Refuse(prefix + "-symlink")
		}
		if st.Mode&unix.S_IFMT != unix.S_IFDIR {
			_ = unix.Close(fd)
			return -1, Refuse(prefix + "-permissions")
		}
		next, err := unix.Openat(fd, part, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
		_ = unix.Close(fd)
		if err != nil {
			if errors.Is(err, unix.ENOENT) {
				return -1, nil
			}
			if errors.Is(err, unix.ELOOP) {
				return -1, Refuse(prefix + "-symlink")
			}
			return -1, Refuse(prefix + "-permissions")
		}
		fd = next
	}
	return fd, nil
}

// OpenFileNoFollowAncestors opens path read-only after refusing every
// symlinked ancestor and the leaf itself. A missing path returns (-1, nil).
func OpenFileNoFollowAncestors(path, prefix string) (int, error) {
	abs := path
	if !filepath.IsAbs(abs) {
		var err error
		abs, err = filepath.Abs(abs)
		if err != nil {
			return -1, Refuse(prefix + "-permissions")
		}
	}
	parentFD, err := openDirNoFollowPrefix(filepath.Dir(abs), prefix)
	if err != nil {
		return -1, err
	}
	if parentFD < 0 {
		return -1, nil
	}
	defer func() { _ = unix.Close(parentFD) }()
	fd, err := unix.Openat(parentFD, filepath.Base(abs), unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		if errors.Is(err, unix.ENOENT) {
			return -1, nil
		}
		if errors.Is(err, unix.ELOOP) {
			return -1, Refuse(prefix + "-symlink")
		}
		return -1, Refuse(prefix + "-permissions")
	}
	return fd, nil
}

// ReadFileNoFollowAncestors reads a regular file through the no-follow
// traversal, returning (nil, nil) when it is absent.
func ReadFileNoFollowAncestors(path string, cap int64, prefix string) ([]byte, error) {
	fd, err := OpenFileNoFollowAncestors(path, prefix)
	if err != nil {
		return nil, err
	}
	if fd < 0 {
		return nil, nil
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

// StatNoFollowAncestors stats a leaf through the no-follow traversal,
// returning (nil, nil) when it is absent.
func StatNoFollowAncestors(path, prefix string) (*unix.Stat_t, error) {
	abs := path
	if !filepath.IsAbs(abs) {
		var err error
		abs, err = filepath.Abs(abs)
		if err != nil {
			return nil, Refuse(prefix + "-permissions")
		}
	}
	parentFD, err := openDirNoFollowPrefix(filepath.Dir(abs), prefix)
	if err != nil {
		return nil, err
	}
	if parentFD < 0 {
		return nil, nil
	}
	defer func() { _ = unix.Close(parentFD) }()
	var st unix.Stat_t
	if err := unix.Fstatat(parentFD, filepath.Base(abs), &st, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		if errors.Is(err, unix.ENOENT) {
			return nil, nil
		}
		return nil, Refuse(prefix + "-permissions")
	}
	if st.Mode&unix.S_IFMT == unix.S_IFLNK {
		return nil, Refuse(prefix + "-symlink")
	}
	return &st, nil
}
