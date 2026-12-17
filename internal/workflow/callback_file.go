package workflow

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"golang.org/x/sys/unix"
)

const (
	callbackDirLockTimeout = 1 * time.Second
	callbackDirLockPoll    = 10 * time.Millisecond
)

// WriteCallbackFileAt atomically publishes data as name inside the borrowed
// callback session directory descriptor, creating it with mode 0600 and
// serializing concurrent writers with an exclusive directory lock.
func WriteCallbackFileAt(dirFD int, name string, data []byte, wait time.Duration) error {
	if name == "" || name == "." || name == ".." || strings.ContainsAny(name, "/\\") || strings.IndexByte(name, 0) >= 0 {
		return ErrUnsafePath
	}
	var st unix.Stat_t
	if err := unix.Fstatat(dirFD, name, &st, unix.AT_SYMLINK_NOFOLLOW); err == nil {
		if st.Mode&unix.S_IFMT != unix.S_IFREG {
			return fmt.Errorf("%w: unsafe destination file", ErrUnsafePath)
		}
	} else if !errors.Is(err, unix.ENOENT) {
		return err
	}
	var suffix [8]byte
	if _, err := rand.Read(suffix[:]); err != nil {
		return err
	}
	tmpName := fmt.Sprintf(".%s.%s.tmp", name, hex.EncodeToString(suffix[:]))
	fd, err := unix.Openat(dirFD, tmpName, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return err
	}
	file := os.NewFile(uintptr(fd), tmpName)
	cleanup := func(cause error) error {
		_ = file.Close()
		_ = unix.Unlinkat(dirFD, tmpName, 0)
		return cause
	}
	if _, err := file.Write(data); err != nil {
		return cleanup(err)
	}
	if err := file.Sync(); err != nil {
		return cleanup(err)
	}
	if err := file.Close(); err != nil {
		_ = unix.Unlinkat(dirFD, tmpName, 0)
		return err
	}
	if err := flockDirExclusive(dirFD, wait); err != nil {
		_ = unix.Unlinkat(dirFD, tmpName, 0)
		return err
	}
	defer func() { _ = unix.Flock(dirFD, unix.LOCK_UN) }()
	if err := unix.Renameat(dirFD, tmpName, dirFD, name); err != nil {
		_ = unix.Unlinkat(dirFD, tmpName, 0)
		return err
	}
	return nil
}

func flockDirExclusive(dirFD int, wait time.Duration) error {
	if wait <= 0 {
		wait = callbackDirLockTimeout
	}
	deadline := time.Now().Add(wait)
	for {
		err := unix.Flock(dirFD, unix.LOCK_EX|unix.LOCK_NB)
		if err == nil {
			return nil
		}
		if errors.Is(err, unix.EINTR) {
			if time.Now().After(deadline) {
				return fmt.Errorf("callback directory lock timed out: %w", context.DeadlineExceeded)
			}
			continue
		}
		if !errors.Is(err, unix.EWOULDBLOCK) && !errors.Is(err, unix.EAGAIN) {
			return err
		}
		remaining := time.Until(deadline)
		if remaining <= 0 {
			return fmt.Errorf("callback directory lock timed out: %w", context.DeadlineExceeded)
		}
		sleep := callbackDirLockPoll
		if remaining < sleep {
			sleep = remaining
		}
		time.Sleep(sleep)
	}
}
