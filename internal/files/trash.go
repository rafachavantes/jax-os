package files

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"golang.org/x/sys/unix"
)

const (
	TrashDir            = ".jax-trash"
	TrashTTL            = 7 * 24 * time.Hour
	maxTrashCollisions  = 1000
	trashDirPermissions = 0o755
)

var trashStampRe = regexp.MustCompile(`^\d{8}T\d{6}Z(-[1-9]\d*)?$`)

// TrashResult is returned by TrashEntryAt.
type TrashResult struct {
	TrashRel string `json:"trashRel"`
}

// RestoreResult is returned by RestoreTrashEntryAt.
type RestoreResult struct {
	RestoredRel string `json:"restoredRel"`
}

// ExpiredTrashEntry is one top-level child of an expired trash bucket.
type ExpiredTrashEntry struct {
	TrashRel string
	AbsPath  string
}

// CompactTimestamp renders the trash bucket name.
func CompactTimestamp(t time.Time) string {
	return t.UTC().Format("20060102T150405Z")
}

// ParseTrashRel validates a trash-relative path and splits its timestamp from
// the original relative path.
func ParseTrashRel(trashRel string) (timestamp, origRel string, ok bool) {
	if !StrictRel(trashRel, false) {
		return "", "", false
	}
	segments := strings.Split(trashRel, "/")
	if len(segments) < 3 || segments[0] != TrashDir {
		return "", "", false
	}
	if !trashStampRe.MatchString(segments[1]) {
		return "", "", false
	}
	origRel = strings.Join(segments[2:], "/")
	if !ValidRel(origRel, false) {
		return "", "", false
	}
	return segments[1], origRel, true
}

func parseCompactTimestamp(raw string) (time.Time, bool) {
	if !trashStampRe.MatchString(raw) {
		return time.Time{}, false
	}
	stamp := raw
	if i := strings.Index(raw, "-"); i >= 0 {
		stamp = raw[:i]
	}
	parsed, err := time.Parse("20060102T150405Z", stamp)
	if err != nil {
		return time.Time{}, false
	}
	return parsed, true
}

func splitParentRel(rel string) (parentRel, baseName string) {
	if i := strings.LastIndex(rel, "/"); i >= 0 {
		return rel[:i], rel[i+1:]
	}
	return "", rel
}

func parentSegments(rel string) []string {
	if rel == "" {
		return nil
	}
	return strings.Split(rel, "/")
}

// ensureAnchoredDirChain walks (and creates) segments below rootFd without
// ever following a symlink. A symlink or non-directory surfaces as ELOOP /
// ENOTDIR for the caller to classify.
func ensureAnchoredDirChain(rootFd int, segments []string) (int, error) {
	if len(segments) == 0 {
		return unix.Dup(rootFd)
	}
	current := rootFd
	owned := false
	fail := func(err error) (int, error) {
		if owned {
			_ = unix.Close(current)
		}
		return -1, err
	}
	for _, segment := range segments {
		fd, err := unix.Openat(current, segment, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW, 0)
		if errors.Is(err, unix.ENOENT) {
			if mkErr := unix.Mkdirat(current, segment, trashDirPermissions); mkErr != nil && !errors.Is(mkErr, unix.EEXIST) {
				return fail(mkErr)
			}
			fd, err = unix.Openat(current, segment, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW, 0)
		}
		if err != nil {
			return fail(err)
		}
		if owned {
			_ = unix.Close(current)
		}
		current = fd
		owned = true
	}
	return current, nil
}

// openAnchoredExistingChain walks existing segments below rootFd without
// creating anything or following symlinks.
func openAnchoredExistingChain(rootFd int, segments []string) (int, error) {
	if len(segments) == 0 {
		return unix.Dup(rootFd)
	}
	current := rootFd
	owned := false
	fail := func(err error) (int, error) {
		if owned {
			_ = unix.Close(current)
		}
		return -1, err
	}
	for _, segment := range segments {
		fd, err := unix.Openat(current, segment, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW, 0)
		if err != nil {
			return fail(err)
		}
		if owned {
			_ = unix.Close(current)
		}
		current = fd
		owned = true
	}
	return current, nil
}

func isChainEscape(err error) bool {
	return errors.Is(err, unix.ELOOP) || errors.Is(err, unix.ENOTDIR)
}

// TrashEntryAt moves rel into an anchored trash bucket, retrying `-<n>`
// buckets on collision and refusing symlink or non-directory traps.
func TrashEntryAt(base, rel string, now time.Time) (TrashResult, error) {
	if !StrictRel(rel, false) {
		return TrashResult{}, ErrOutsideAllowlist
	}
	parentRel, baseName := splitParentRel(rel)
	parentAbs, err := ResolveWithin(base, parentRel)
	if err != nil {
		return TrashResult{}, err
	}
	fromParentFd, err := openParentDirFD(parentAbs)
	if err != nil {
		return TrashResult{}, err
	}
	defer func() { _ = unix.Close(fromParentFd) }()

	var source unix.Stat_t
	if err := unix.Fstatat(fromParentFd, baseName, &source, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		if errors.Is(err, unix.ENOENT) {
			return TrashResult{}, ErrOutsideAllowlist
		}
		return TrashResult{}, err
	}
	if source.Mode&unix.S_IFMT == unix.S_IFLNK {
		return TrashResult{}, ErrSymlinkSource
	}

	canonBase, err := ResolveWithin(base, "")
	if err != nil {
		return TrashResult{}, err
	}
	canonBaseFd, err := openParentDirFD(canonBase)
	if err != nil {
		return TrashResult{}, err
	}
	defer func() { _ = unix.Close(canonBaseFd) }()

	trashFd, err := ensureAnchoredDirChain(canonBaseFd, []string{TrashDir})
	if err != nil {
		if isChainEscape(err) {
			return TrashResult{}, ErrOutsideAllowlist
		}
		return TrashResult{}, err
	}
	defer func() { _ = unix.Close(trashFd) }()

	stamp := CompactTimestamp(now)
	for n := 0; n < maxTrashCollisions; n++ {
		bucket := stamp
		if n > 0 {
			bucket = fmt.Sprintf("%s-%d", stamp, n)
		}
		destFd, err := ensureAnchoredDirChain(trashFd, append([]string{bucket}, parentSegments(parentRel)...))
		if err != nil {
			if isChainEscape(err) {
				continue
			}
			return TrashResult{}, err
		}
		moveErr := unix.Renameat2(fromParentFd, baseName, destFd, baseName, unix.RENAME_NOREPLACE)
		_ = unix.Close(destFd)
		if moveErr == nil {
			return TrashResult{TrashRel: TrashDir + "/" + bucket + "/" + rel}, nil
		}
		if errors.Is(moveErr, unix.EEXIST) || isChainEscape(moveErr) {
			continue
		}
		return TrashResult{}, moveErr
	}
	return TrashResult{}, ErrOutsideAllowlist
}

// RestoreTrashEntryAt moves a trashed entry back to its original path.
func RestoreTrashEntryAt(base, trashRel string) (RestoreResult, error) {
	timestamp, origRel, ok := ParseTrashRel(trashRel)
	if !ok {
		return RestoreResult{}, ErrOutsideAllowlist
	}
	destParentRel, baseName := splitParentRel(origRel)

	canonBase, err := ResolveWithin(base, "")
	if err != nil {
		return RestoreResult{}, err
	}
	canonBaseFd, err := openParentDirFD(canonBase)
	if err != nil {
		return RestoreResult{}, err
	}
	defer func() { _ = unix.Close(canonBaseFd) }()

	segments := append([]string{TrashDir, timestamp}, parentSegments(destParentRel)...)
	srcParentFd, err := openAnchoredExistingChain(canonBaseFd, segments)
	if err != nil {
		return RestoreResult{}, ErrOutsideAllowlist
	}
	defer func() { _ = unix.Close(srcParentFd) }()

	var leaf unix.Stat_t
	if err := unix.Fstatat(srcParentFd, baseName, &leaf, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		return RestoreResult{}, ErrOutsideAllowlist
	}
	if leaf.Mode&unix.S_IFMT == unix.S_IFLNK {
		return RestoreResult{}, ErrSymlinkSource
	}

	destParentAbs, err := ResolveWithin(base, destParentRel)
	if err != nil {
		return RestoreResult{}, err
	}
	destParentFd, err := openParentDirFD(destParentAbs)
	if err != nil {
		return RestoreResult{}, err
	}
	defer func() { _ = unix.Close(destParentFd) }()

	moveErr := unix.Renameat2(srcParentFd, baseName, destParentFd, baseName, unix.RENAME_NOREPLACE)
	if errors.Is(moveErr, unix.EEXIST) {
		return RestoreResult{}, ErrDestExists
	}
	if moveErr != nil {
		return RestoreResult{}, moveErr
	}
	return RestoreResult{RestoredRel: origRel}, nil
}

// SweepTrashAt lists entries past the 7-day TTL without mutating anything.
func SweepTrashAt(base string, now time.Time) ([]ExpiredTrashEntry, error) {
	expired := []ExpiredTrashEntry{}
	canonBase, err := ResolveWithin(base, "")
	if err != nil {
		return expired, err
	}
	trashAbs := filepath.Join(canonBase, TrashDir)
	trashFd, err := unix.Open(trashAbs, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW, 0)
	if err != nil {
		return expired, nil
	}
	trashFile := os.NewFile(uintptr(trashFd), trashAbs)
	defer func() { _ = trashFile.Close() }()

	entries, err := trashFile.ReadDir(-1)
	if err != nil {
		return expired, nil
	}
	for _, entry := range entries {
		if entry.Type()&os.ModeSymlink != 0 || !entry.IsDir() {
			continue
		}
		tsTime, ok := parseCompactTimestamp(entry.Name())
		if !ok || now.Sub(tsTime) <= TrashTTL {
			continue
		}
		tsFd, err := unix.Openat(trashFd, entry.Name(), unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW, 0)
		if err != nil {
			continue
		}
		tsAbs := filepath.Join(trashAbs, entry.Name())
		tsFile := os.NewFile(uintptr(tsFd), tsAbs)
		children, err := tsFile.ReadDir(-1)
		_ = tsFile.Close()
		if err != nil {
			continue
		}
		for _, child := range children {
			expired = append(expired, ExpiredTrashEntry{
				TrashRel: TrashDir + "/" + entry.Name() + "/" + child.Name(),
				AbsPath:  filepath.Join(tsAbs, child.Name()),
			})
		}
	}
	return expired, nil
}

// RemoveExpiredTrashEntryAt removes one expired trash entry and best-effort
// removes its now-empty bucket.
func RemoveExpiredTrashEntryAt(absPath string) error {
	if err := os.RemoveAll(absPath); err != nil {
		return err
	}
	_ = os.Remove(filepath.Dir(absPath))
	return nil
}
