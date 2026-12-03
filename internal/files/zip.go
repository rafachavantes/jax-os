package files

import (
	"archive/zip"
	"errors"
	"io"
	"os"
	"path/filepath"
	"time"

	"golang.org/x/sys/unix"
)

const (
	ZipEntryCap  = 5000
	ZipBytesCap  = 200 * 1024 * 1024
	ZipChunkSize = 64 * 1024
)

var (
	ErrZipUnavailable = errors.New("zip unavailable")
	ErrZipTooLarge    = errors.New("zip too large")
)

// ZipEntry is one file scheduled for the archive.
type ZipEntry struct {
	Rel     string
	AbsPath string
	Size    int64
}

// ZipPlan is the validated walk result; SecretsExcluded is metadata-only.
type ZipPlan struct {
	Entries         []ZipEntry
	SecretsExcluded int
}

func countPrunedFiles(absDir string) int {
	entries, err := os.ReadDir(absDir)
	if err != nil {
		return 0
	}
	count := 0
	for _, entry := range entries {
		if entry.Type()&os.ModeSymlink != 0 {
			continue
		}
		childAbs := filepath.Join(absDir, entry.Name())
		if entry.IsDir() {
			count += countPrunedFiles(childAbs)
			continue
		}
		if entry.Type().IsRegular() {
			count++
		}
	}
	return count
}

// PlanZipAt validates the target and walks it, applying the sensitive and
// excluded filters before any ZIP bytes are produced.
func PlanZipAt(base, rel string) (ZipPlan, error) {
	if !StrictRel(rel, true) {
		return ZipPlan{}, ErrOutsideAllowlist
	}
	if HasExcludedOrSensitiveSegment(rel) {
		return ZipPlan{}, ErrZipUnavailable
	}
	rootAbs, err := ResolveWithin(base, rel)
	if err != nil {
		return ZipPlan{}, err
	}
	canonRel, ok := RelativeWithin(base, rootAbs)
	if !ok || HasExcludedOrSensitiveSegment(canonRel) {
		return ZipPlan{}, ErrZipUnavailable
	}
	info, err := os.Stat(rootAbs)
	if err != nil || !info.IsDir() {
		return ZipPlan{}, ErrZipUnavailable
	}

	plan := ZipPlan{Entries: []ZipEntry{}}
	var totalBytes int64
	var walk func(absDir, relDir string) error
	walk = func(absDir, relDir string) error {
		entries, err := os.ReadDir(absDir)
		if err != nil {
			return nil
		}
		for _, entry := range entries {
			if entry.Type()&os.ModeSymlink != 0 {
				continue
			}
			childAbs := filepath.Join(absDir, entry.Name())
			childRel := entry.Name()
			if relDir != "" {
				childRel = relDir + "/" + entry.Name()
			}
			if entry.IsDir() {
				if _, excluded := Excludes[entry.Name()]; excluded {
					continue
				}
				if SensitiveBasenameRe.MatchString(entry.Name()) {
					plan.SecretsExcluded += countPrunedFiles(childAbs)
					continue
				}
				resolved, err := filepath.EvalSymlinks(childAbs)
				if err != nil || resolved != childAbs {
					continue
				}
				if err := walk(resolved, childRel); err != nil {
					return err
				}
				continue
			}
			if !entry.Type().IsRegular() {
				continue
			}
			if SensitiveBasenameRe.MatchString(entry.Name()) {
				plan.SecretsExcluded++
				continue
			}
			childInfo, err := entry.Info()
			if err != nil {
				continue
			}
			plan.Entries = append(plan.Entries, ZipEntry{Rel: childRel, AbsPath: childAbs, Size: childInfo.Size()})
			totalBytes += childInfo.Size()
			if len(plan.Entries) > ZipEntryCap || totalBytes > ZipBytesCap {
				return ErrZipTooLarge
			}
		}
		return nil
	}
	if err := walk(rootAbs, ""); err != nil {
		return ZipPlan{}, err
	}
	return plan, nil
}

// StreamZip writes a STORE-only archive, reading each file in 64 KiB chunks.
func StreamZip(w io.Writer, entries []ZipEntry, now time.Time) error {
	writer := zip.NewWriter(w)
	buf := make([]byte, ZipChunkSize)
	for _, entry := range entries {
		header := &zip.FileHeader{Name: entry.Rel, Method: zip.Store, Modified: now}
		dst, err := writer.CreateHeader(header)
		if err != nil {
			_ = writer.Close()
			return err
		}
		fd, err := unix.Open(entry.AbsPath, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK, 0)
		if err != nil {
			_ = writer.Close()
			return err
		}
		file := os.NewFile(uintptr(fd), entry.AbsPath)
		for {
			n, readErr := file.Read(buf)
			if n > 0 {
				if _, err := dst.Write(buf[:n]); err != nil {
					_ = file.Close()
					_ = writer.Close()
					return err
				}
			}
			if errors.Is(readErr, io.EOF) {
				break
			}
			if readErr != nil {
				_ = file.Close()
				_ = writer.Close()
				return readErr
			}
		}
		if err := file.Close(); err != nil {
			_ = writer.Close()
			return err
		}
	}
	return writer.Close()
}
