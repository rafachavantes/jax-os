package workflow

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
)

// ErrUnsafePath is returned when a no-follow directory walk or path check
// encounters a relative path, symlink, or non-directory component. Linux
// openat(O_DIRECTORY|O_NOFOLLOW) returns ELOOP or ENOTDIR on symlinks
// depending on the kernel, so both wrap ErrUnsafePath.
var ErrUnsafePath = errors.New("unsafe path")

// OpenDirNoFollow opens dirPath by walking every segment from "/" with
// O_NOFOLLOW|O_DIRECTORY|O_CLOEXEC, rejecting any symlinked ancestor or leaf.
func OpenDirNoFollow(dirPath string) (int, error) {
	return walkDirNoFollow(dirPath, false, 0)
}

// EnsureDirNoFollow walks every segment from "/" with
// O_NOFOLLOW|O_DIRECTORY|O_CLOEXEC, creating missing segments via Mkdirat
// without ever following symlinks.
func EnsureDirNoFollow(dirPath string, perm uint32) (int, error) {
	return walkDirNoFollow(dirPath, true, perm)
}

func walkDirNoFollow(dirPath string, create bool, perm uint32) (int, error) {
	if dirPath == "" || !filepath.IsAbs(dirPath) {
		return -1, fmt.Errorf("%w: path must be absolute", ErrUnsafePath)
	}
	clean := filepath.Clean(dirPath)
	parentFD, err := unix.Open("/", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if err != nil {
		return -1, err
	}
	trimmed := strings.TrimPrefix(clean, "/")
	if trimmed == "" {
		return parentFD, nil
	}
	const openFlags = unix.O_RDONLY | unix.O_NOFOLLOW | unix.O_DIRECTORY | unix.O_CLOEXEC
	for _, seg := range strings.Split(trimmed, "/") {
		if seg == "" || seg == "." {
			continue
		}
		nextFD, openErr := unix.Openat(parentFD, seg, openFlags, 0)
		if openErr != nil && create && errors.Is(openErr, unix.ENOENT) {
			if mkErr := unix.Mkdirat(parentFD, seg, perm); mkErr != nil && !errors.Is(mkErr, unix.EEXIST) {
				_ = unix.Close(parentFD)
				if errors.Is(mkErr, unix.ELOOP) || errors.Is(mkErr, unix.ENOTDIR) {
					return -1, fmt.Errorf("%w: %w", ErrUnsafePath, mkErr)
				}
				return -1, mkErr
			}
			nextFD, openErr = unix.Openat(parentFD, seg, openFlags, 0)
		}
		if openErr != nil {
			_ = unix.Close(parentFD)
			if errors.Is(openErr, unix.ELOOP) || errors.Is(openErr, unix.ENOTDIR) {
				return -1, fmt.Errorf("%w: %w", ErrUnsafePath, openErr)
			}
			return -1, openErr
		}
		_ = unix.Close(parentFD)
		parentFD = nextFD
	}
	return parentFD, nil
}
