package files

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"golang.org/x/sys/unix"
)

// openParentDirFD opens an already canonically-resolved directory without
// following a final symlink.
func openParentDirFD(absDir string) (int, error) {
	return unix.Open(absDir, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW, 0)
}

type fileSnapshot struct {
	stat  unix.Stat_t
	bytes []byte
}

func snapshotAt(parentFd int, name string) (*fileSnapshot, error) {
	fd, err := unix.Openat(parentFd, name, unix.O_RDWR|unix.O_NOFOLLOW|unix.O_NONBLOCK, 0)
	if err != nil {
		return nil, err
	}
	file := os.NewFile(uintptr(fd), name)
	defer func() { _ = file.Close() }()

	var before unix.Stat_t
	if err := unix.Fstat(fd, &before); err != nil {
		return nil, err
	}
	if !isRegularStat(&before) {
		return nil, &RejectedError{Message: "not a regular file"}
	}
	if before.Size > ReadCap {
		return nil, &RejectedError{Message: "file too large"}
	}
	data, err := io.ReadAll(io.LimitReader(file, ReadCap+1))
	if err != nil {
		return nil, err
	}
	var after unix.Stat_t
	if err := unix.Fstat(fd, &after); err != nil {
		return nil, err
	}
	if int64(len(data)) > ReadCap || after.Size > ReadCap {
		return nil, &RejectedError{Message: "file too large"}
	}
	return &fileSnapshot{stat: before, bytes: data}, nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func writeAll(fd int, data []byte) error {
	for len(data) > 0 {
		n, err := unix.Write(fd, data)
		if err != nil {
			if errors.Is(err, unix.EINTR) {
				continue
			}
			return err
		}
		data = data[n:]
	}
	return nil
}

func randomTempName() (string, error) {
	buf := make([]byte, 16)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	return ".jax-save-" + hex.EncodeToString(buf), nil
}

// failAtomic cleans up a temp file created by this call and maps the failure
// to the legacy TS error contract.
func failAtomic(parentFd int, tempName string, tempDev, tempIno uint64, cause error) error {
	cleanupFailed := false
	var listed unix.Stat_t
	if err := unix.Fstatat(parentFd, tempName, &listed, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		cleanupFailed = true
	} else if listed.Dev != tempDev || listed.Ino != tempIno {
		cleanupFailed = true
	} else if err := unix.Unlinkat(parentFd, tempName, 0); err != nil {
		cleanupFailed = true
	}
	if cleanupFailed {
		return &RejectedError{Message: "atomic save failed; original file was not replaced; temporary cleanup failed"}
	}
	var rejected *RejectedError
	if errors.Is(cause, ErrChangedOnDisk) || errors.As(cause, &rejected) {
		return cause
	}
	return &RejectedError{Message: "atomic save failed; original file was not replaced"}
}

func sameFile(stat unix.Stat_t, dev, ino uint64, mode uint32) bool {
	return stat.Dev == dev && stat.Ino == ino && stat.Mode == mode
}

// WriteFileAt performs the dirfd-anchored atomic save: snapshot + hash check,
// temp file, fsync, re-verification and renameat2.
func WriteFileAt(base, rel string, content []byte, baseHash string) (string, error) {
	if len(content) > ReadCap {
		return "", &RejectedError{Message: "file too large"}
	}
	if rel == "" {
		return "", ErrOutsideAllowlist
	}
	if strings.HasSuffix(rel, "/") {
		return "", syscall.ENOTDIR
	}
	clean := filepath.Clean(rel)
	parentRel := filepath.Dir(clean)
	baseName := filepath.Base(clean)
	if clean == "" || clean == "." || clean == ".." || clean == "/" ||
		baseName == "" || baseName == "." || baseName == ".." || baseName == "/" {
		return "", ErrOutsideAllowlist
	}
	parentAbs, err := ResolveWithin(base, parentRel)
	if err != nil {
		return "", err
	}
	parentFd, err := openParentDirFD(parentAbs)
	if err != nil {
		return "", err
	}
	defer func() { _ = unix.Close(parentFd) }()

	var listed unix.Stat_t
	if err := unix.Fstatat(parentFd, baseName, &listed, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		return "", err
	}
	if listed.Mode&unix.S_IFMT == unix.S_IFLNK {
		return "", ErrSymlinkSource
	}
	if listed.Mode&unix.S_IFMT != unix.S_IFREG {
		return "", &RejectedError{Message: "not a regular file"}
	}

	var parentOpened unix.Stat_t
	if err := unix.Fstat(parentFd, &parentOpened); err != nil {
		return "", err
	}
	if parentOpened.Mode&unix.S_IFMT != unix.S_IFDIR {
		return "", ErrChangedOnDisk
	}

	initial, err := snapshotAt(parentFd, baseName)
	if err != nil {
		return "", err
	}
	if initial.stat.Dev != listed.Dev || initial.stat.Ino != listed.Ino {
		return "", ErrChangedOnDisk
	}
	initialHash := sha256Hex(initial.bytes)
	if initialHash != strings.ToLower(baseHash) {
		return "", ErrChangedOnDisk
	}

	tempName, err := randomTempName()
	if err != nil {
		return "", &RejectedError{Message: "atomic save failed; original file was not replaced"}
	}
	tempFd, err := unix.Openat(parentFd, tempName, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW, 0o600)
	if err != nil {
		return "", &RejectedError{Message: "atomic save failed; original file was not replaced"}
	}
	var tempStat unix.Stat_t
	if err := unix.Fstat(tempFd, &tempStat); err != nil {
		_ = unix.Close(tempFd)
		return "", failAtomic(parentFd, tempName, tempStat.Dev, tempStat.Ino, err)
	}
	fail := func(cause error) (string, error) {
		return "", failAtomic(parentFd, tempName, tempStat.Dev, tempStat.Ino, cause)
	}
	if err := writeAll(tempFd, content); err != nil {
		_ = unix.Close(tempFd)
		return fail(err)
	}
	if err := unix.Fchmod(tempFd, listed.Mode&0o7777); err != nil {
		_ = unix.Close(tempFd)
		return fail(err)
	}
	if err := unix.Fsync(tempFd); err != nil {
		_ = unix.Close(tempFd)
		return fail(err)
	}
	if err := unix.Close(tempFd); err != nil {
		return fail(err)
	}

	if resolved, err := filepath.EvalSymlinks(parentAbs); err != nil || resolved != parentAbs {
		return fail(ErrChangedOnDisk)
	}
	var parentNow unix.Stat_t
	if err := unix.Stat(parentAbs, &parentNow); err != nil || parentNow.Dev != parentOpened.Dev || parentNow.Ino != parentOpened.Ino {
		return fail(ErrChangedOnDisk)
	}

	current, err := snapshotAt(parentFd, baseName)
	if err != nil || !sameFile(current.stat, initial.stat.Dev, initial.stat.Ino, initial.stat.Mode) || sha256Hex(current.bytes) != initialHash {
		return fail(ErrChangedOnDisk)
	}
	var destListed unix.Stat_t
	if err := unix.Fstatat(parentFd, baseName, &destListed, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		return fail(ErrChangedOnDisk)
	}
	if destListed.Mode&unix.S_IFMT != unix.S_IFREG || destListed.Dev != initial.stat.Dev || destListed.Ino != initial.stat.Ino {
		return fail(ErrChangedOnDisk)
	}
	if resolved, err := filepath.EvalSymlinks(parentAbs); err != nil || resolved != parentAbs {
		return fail(ErrChangedOnDisk)
	}
	if err := unix.Stat(parentAbs, &parentNow); err != nil || parentNow.Dev != parentOpened.Dev || parentNow.Ino != parentOpened.Ino {
		return fail(ErrChangedOnDisk)
	}
	var tempListed unix.Stat_t
	if err := unix.Fstatat(parentFd, tempName, &tempListed, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		return fail(ErrChangedOnDisk)
	}
	if tempListed.Mode&unix.S_IFMT != unix.S_IFREG || tempListed.Dev != tempStat.Dev || tempListed.Ino != tempStat.Ino {
		return fail(ErrChangedOnDisk)
	}

	if err := unix.Renameat2(parentFd, tempName, parentFd, baseName, 0); err != nil {
		return fail(err)
	}
	return sha256Hex(content), nil
}

// CreateEntryAt creates a new file or folder under an existing directory.
func CreateEntryAt(base, relParent, basename, kind string) error {
	if !ValidBasename(basename) {
		return ErrBadName
	}
	parentAbs, err := ResolveWithin(base, relParent)
	if err != nil {
		return err
	}
	parentFd, err := openParentDirFD(parentAbs)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(parentFd) }()
	if kind == "folder" {
		return unix.Mkdirat(parentFd, basename, 0o777)
	}
	fd, err := unix.Openat(parentFd, basename, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW, 0o666)
	if err != nil {
		return err
	}
	return unix.Close(fd)
}

// UploadFileAt writes a new uploaded file under an existing directory.
func UploadFileAt(base, relParent, basename string, data []byte) error {
	if !ValidBasename(basename) {
		return ErrBadName
	}
	parentAbs, err := ResolveWithin(base, relParent)
	if err != nil {
		return err
	}
	parentFd, err := openParentDirFD(parentAbs)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(parentFd) }()
	fd, err := unix.Openat(parentFd, basename, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW, 0o666)
	if err != nil {
		return err
	}
	if err := writeAll(fd, data); err != nil {
		_ = unix.Close(fd)
		_ = unix.Unlinkat(parentFd, basename, 0)
		return err
	}
	return unix.Close(fd)
}

// RenameEntryAt moves relFrom to relTo, atomically refusing an existing
// destination via renameat2(RENAME_NOREPLACE).
func RenameEntryAt(base, relFrom, relTo string) error {
	slash := strings.LastIndex(relTo, "/")
	toParentRel := ""
	toBase := relTo
	if slash >= 0 {
		toParentRel = relTo[:slash]
		toBase = relTo[slash+1:]
	}
	if !ValidBasename(toBase) {
		return ErrBadName
	}
	absFrom, err := ResolveWithin(base, relFrom)
	if err != nil {
		return err
	}
	canonBase, err := filepath.EvalSymlinks(base)
	if err != nil {
		return err
	}
	if absFrom == canonBase {
		return ErrOutsideAllowlist
	}
	absToParent, err := ResolveWithin(base, toParentRel)
	if err != nil {
		return err
	}
	fromParentFd, err := openParentDirFD(filepath.Dir(absFrom))
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(fromParentFd) }()
	toParentFd, err := openParentDirFD(absToParent)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(toParentFd) }()
	err = unix.Renameat2(fromParentFd, filepath.Base(absFrom), toParentFd, toBase, unix.RENAME_NOREPLACE)
	if errors.Is(err, unix.EEXIST) {
		return ErrDestExists
	}
	return err
}
