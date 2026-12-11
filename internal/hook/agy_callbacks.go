package hook

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/workflow"
)

const (
	maxAgyDirScan         = 256
	maxAgyDrainFiles      = 16
	maxAgyDrainBytes      = 32 * 1024
	agyDeliveredTimeout   = 200 * time.Millisecond
	agyCleanupLockTimeout = 100 * time.Millisecond
	agyCleanupLockPoll    = 10 * time.Millisecond
)

// agyDrainByteCap is the batch byte cap for PreInvocation injection; overridden only in tests.
var agyDrainByteCap = maxAgyDrainBytes

// agyCleanupLockWait bounds flock acquisition during post-stdout cleanup; overridden only in tests.
var agyCleanupLockWait = agyCleanupLockTimeout

// agyAfterDeliveredCheckHook is a test-only seam invoked between the batch
// POST /agy-delivered snapshot and stdout injection; nil in production.
var agyAfterDeliveredCheckHook func()

// agyBeforeCleanupHook is a test-only seam invoked between stdout injection
// and post-stdout .line cleanup; nil in production.
var agyBeforeCleanupHook func()

type agyCandidate struct {
	name    string
	runID   string
	line    string
	modTime time.Time
	dev     uint64
	ino     uint64
	fd      int
}

func drainAgyCallbacks(payload map[string]any, o *options) {
	convID := stringField(payload, "conversationId")
	if !uuidRe().MatchString(convID) || o.home == "" {
		return
	}
	dirFD, ok := openAgyCallbackSessionDir(o.home, convID, o.stderr)
	if !ok {
		return
	}
	defer func() { _ = unix.Close(dirFD) }()

	dupFD, err := unix.FcntlInt(uintptr(dirFD), unix.F_DUPFD_CLOEXEC, 0)
	if err != nil {
		return
	}
	dirFile := os.NewFile(uintptr(dupFD), convID)
	defer func() { _ = dirFile.Close() }()

	lockWait := agyCleanupLockWait
	if lockWait <= 0 {
		lockWait = agyCleanupLockTimeout
	}
	lockDeadline := time.Now().Add(lockWait)

	// Per-invocation scan is intentionally capped at maxAgyDirScan (256) entries so
	// agy PreInvocation never stalls on a polluted directory (spec §3.5/§4): this
	// guarantees monotonic drain whenever <= 255 ignored entries precede valid .line
	// files; beyond 256 ignored entries, `jaxflow wait <run_id>` is the deterministic
	// direct recovery path. Use Readdirnames (never ReadDir/DirEntry.Type) so Go
	// never falls back to relative os.Lstat(convID+"/"+name) on DT_UNKNOWN filesystems.
	candidates := make([]agyCandidate, 0, maxAgyDrainFiles)
	defer func() {
		for _, c := range candidates {
			if c.fd >= 0 {
				_ = unix.Close(c.fd)
			}
		}
	}()
	scanned := 0
	for scanned < maxAgyDirScan && len(candidates) < maxAgyDrainFiles {
		names, readErr := dirFile.Readdirnames(64)
		for _, name := range names {
			if scanned >= maxAgyDirScan || len(candidates) >= maxAgyDrainFiles {
				break
			}
			scanned++
			if !strings.HasSuffix(name, ".line") {
				continue
			}
			runID := strings.TrimSuffix(name, ".line")
			if !runIDRe().MatchString(runID) {
				continue
			}
			cand, valid := readAgyLineCandidate(dirFD, name, runID, lockDeadline)
			if !valid {
				continue
			}
			candidates = append(candidates, cand)
		}
		// Stop on io.EOF (after processing all returned names) or any read error.
		if readErr != nil {
			break
		}
	}
	if len(candidates) == 0 {
		return
	}

	runIDs := make([]string, len(candidates))
	for i, c := range candidates {
		runIDs[i] = c.runID
	}
	// POST /agy-delivered is a point-in-time snapshot without reservation: a
	// concurrent direct Deliver starting after this snapshot can still succeed while
	// this hook injects the .line file, so the same completion may appear once via
	// direct delivery and once via hook injection (explicit at-least-once contract,
	// spec §3.5/§4).
	checkCtx, cancel := context.WithTimeout(context.Background(), agyDeliveredTimeout)
	status, _ := workflow.CheckAgyDeliveredBatch(checkCtx, o.agySocketPath, convID, runIDs)
	cancel()

	if agyAfterDeliveredCheckHook != nil {
		agyAfterDeliveredCheckHook()
	}

	pending := make([]agyCandidate, 0, len(candidates))
	for _, c := range candidates {
		if status.Delivered[c.runID] {
			// Confirmed already delivered: safe to clean up pre-stdout if inode still matches.
			unlinkMatchingInodeLocked(dirFD, c.name, c.dev, c.ino, lockDeadline)
			continue
		}
		if status.InFlight[c.runID] {
			// Delivery currently in flight: defer without unlinking.
			continue
		}
		pending = append(pending, c)
	}
	if len(pending) == 0 {
		return
	}

	sort.Slice(pending, func(i, j int) bool {
		if !pending[i].modTime.Equal(pending[j].modTime) {
			return pending[i].modTime.Before(pending[j].modTime)
		}
		return pending[i].name < pending[j].name
	})

	drainByteCap := agyDrainByteCap
	if drainByteCap <= 0 {
		drainByteCap = maxAgyDrainBytes
	}
	selected := make([]agyCandidate, 0, len(pending))
	lines := make([]string, 0, len(pending))
	totalBytes := 0
	for _, item := range pending {
		addLen := len(item.line)
		if len(lines) > 0 {
			addLen++ // "\n" separator
		}
		if totalBytes+addLen > drainByteCap {
			break
		}
		selected = append(selected, item)
		lines = append(lines, item.line)
		totalBytes += addLen
	}
	if len(selected) == 0 {
		return
	}

	out := map[string]any{
		"injectSteps": []map[string]any{
			{"systemMessage": map[string]any{"systemMessage": strings.Join(lines, "\n")}},
		},
	}
	encoded, err := json.Marshal(out)
	if err != nil {
		return
	}
	encoded = append(encoded, '\n')

	n, writeErr := o.stdout.Write(encoded)
	if n > 0 {
		o.wroteStdout = true
	}
	if writeErr != nil {
		return
	}
	if agyBeforeCleanupHook != nil {
		agyBeforeCleanupHook()
	}
	for _, item := range selected {
		unlinkMatchingInodeLocked(dirFD, item.name, item.dev, item.ino, lockDeadline)
	}
}

func openAgyCallbackSessionDir(home, convID string, stderr io.Writer) (int, bool) {
	homeFD, err := workflow.OpenDirNoFollow(home)
	if err != nil {
		warnUnsafeAgyCallbackDir(err, stderr)
		return -1, false
	}
	var st unix.Stat_t
	if err := unix.Fstat(homeFD, &st); err != nil || st.Mode&unix.S_IFMT != unix.S_IFDIR {
		_ = unix.Close(homeFD)
		return -1, false
	}

	const dirFlags = unix.O_RDONLY | unix.O_NOFOLLOW | unix.O_DIRECTORY | unix.O_CLOEXEC
	cbFD, err := unix.Openat(homeFD, "callbacks", dirFlags, 0)
	_ = unix.Close(homeFD)
	if err != nil {
		warnUnsafeAgyCallbackDir(err, stderr)
		return -1, false
	}
	if err := unix.Fstat(cbFD, &st); err != nil || st.Mode&unix.S_IFMT != unix.S_IFDIR {
		_ = unix.Close(cbFD)
		return -1, false
	}

	dirFD, err := unix.Openat(cbFD, convID, dirFlags, 0)
	_ = unix.Close(cbFD)
	if err != nil {
		warnUnsafeAgyCallbackDir(err, stderr)
		return -1, false
	}
	if err := unix.Fstat(dirFD, &st); err != nil || st.Mode&unix.S_IFMT != unix.S_IFDIR {
		_ = unix.Close(dirFD)
		return -1, false
	}
	return dirFD, true
}

func warnUnsafeAgyCallbackDir(err error, stderr io.Writer) {
	if errors.Is(err, workflow.ErrUnsafePath) || errors.Is(err, unix.ELOOP) || errors.Is(err, unix.ENOTDIR) {
		_, _ = fmt.Fprintln(stderr, "jaxflow-hook: unsafe agy callback directory skipped")
	}
}

// fdReader reads directly from an open Unix file descriptor without wrapping it
// in os.NewFile (avoiding runtime finalizer double-close hazards while the fd
// remains held open through post-stdout cleanup).
type fdReader struct{ fd int }

func (r fdReader) Read(p []byte) (int, error) {
	for {
		n, err := unix.Read(r.fd, p)
		if errors.Is(err, unix.EINTR) {
			continue
		}
		if err != nil {
			return n, err
		}
		if n == 0 && len(p) > 0 {
			return 0, io.EOF
		}
		return n, nil
	}
}

func readAgyLineCandidate(dirFD int, name, runID string, lockDeadline time.Time) (agyCandidate, bool) {
	fileFD, err := unix.Openat(dirFD, name, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return agyCandidate{fd: -1}, false
	}
	keepFD := false
	defer func() {
		if !keepFD {
			_ = unix.Close(fileFD)
		}
	}()

	var st unix.Stat_t
	if err := unix.Fstat(fileFD, &st); err != nil || st.Mode&unix.S_IFMT != unix.S_IFREG {
		return agyCandidate{fd: -1}, false
	}
	raw, readErr := io.ReadAll(io.LimitReader(fdReader{fd: fileFD}, maxDeliveryBytes+2))
	if readErr != nil {
		return agyCandidate{fd: -1}, false
	}
	first, _, hasNL := strings.Cut(string(raw), "\n")
	if hasNL {
		first = strings.TrimSuffix(first, "\r")
	}
	if len(first) > maxDeliveryBytes || (!hasNL && len(raw) > maxDeliveryBytes) {
		// Overlong first line exceeds the 4,096-byte content cap: skip without deleting
		// so the full record remains intact for explicit recovery via jaxflow status/result.
		return agyCandidate{fd: -1}, false
	}
	if strings.TrimSpace(first) == "" {
		// Blank first line / empty file: corrupt .line, clean up while fileFD stays open
		// so the kernel cannot recycle (st.Dev, st.Ino) before unlinkMatchingInodeLocked runs.
		unlinkMatchingInodeLocked(dirFD, name, st.Dev, st.Ino, lockDeadline)
		return agyCandidate{fd: -1}, false
	}
	keepFD = true
	return agyCandidate{
		name:    name,
		runID:   runID,
		line:    first,
		modTime: time.Unix(st.Mtim.Sec, st.Mtim.Nsec),
		dev:     st.Dev,
		ino:     st.Ino,
		fd:      fileFD,
	}, true
}

func unlinkMatchingInodeLocked(dirFD int, name string, dev, ino uint64, deadline time.Time) {
	for {
		err := unix.Flock(dirFD, unix.LOCK_EX|unix.LOCK_NB)
		if err == nil {
			break
		}
		if errors.Is(err, unix.EINTR) {
			if time.Now().After(deadline) {
				return
			}
			continue
		}
		if !errors.Is(err, unix.EWOULDBLOCK) && !errors.Is(err, unix.EAGAIN) {
			return
		}
		remaining := time.Until(deadline)
		if remaining <= 0 {
			return
		}
		sleep := agyCleanupLockPoll
		if remaining < sleep {
			sleep = remaining
		}
		time.Sleep(sleep)
	}
	defer func() { _ = unix.Flock(dirFD, unix.LOCK_UN) }()

	var cur unix.Stat_t
	if err := unix.Fstatat(dirFD, name, &cur, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		return
	}
	if cur.Mode&unix.S_IFMT == unix.S_IFREG && cur.Dev == dev && cur.Ino == ino {
		_ = unix.Unlinkat(dirFD, name, 0)
	}
}
