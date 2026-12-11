package workers

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

// sendCallback delivers the shared [JAXFLOW] completion line via `codex queue`
// for Codex callers, in-process AgyEndpointRegistry for Antigravity callers,
// or an fd-anchored .line fallback write (including after ctx cancellation).
func (w *workflowPoll) sendCallback(ctx context.Context, started map[string]any, runID, role, stage, diagnostic string, ledgerPending bool) {
	if noCallback, _ := started["no_callback"].(bool); noCallback {
		return
	}
	caller, _ := started["caller"].(string)
	session, _ := started["caller_session"].(string)
	kind, _ := started["kind"].(string)
	if kind == "" {
		if role == "builder" {
			kind = "build"
		} else {
			kind = "diff"
		}
	}
	outcome := "no verdict"
	if role == "builder" {
		outcome = "failure"
	}
	line := fmt.Sprintf("[JAXFLOW] %s %s finished — %s · %s — %s — no report", kind, runID, outcome, stage, diagnostic)
	if ledgerPending {
		line += " · ledger pending"
	}
	if caller == "codex" && ctx.Err() == nil {
		if !core.UUIDRe.MatchString(session) {
			w.logger().Warn("workflow poll: callback skipped, invalid codex session", "run_id", runID)
			return
		}
		callCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
		if _, err := w.runner().Run(callCtx, host.Command{
			Name: "codex", Args: []string{"queue", "--thread", session, "--message", line},
			Timeout: 10 * time.Second, MaxBytes: 1 << 20,
		}); err != nil {
			w.logger().Warn("workflow poll: codex callback failed", "run_id", runID, "error", err)
		}
		return
	}
	if caller == "agy" && ctx.Err() == nil && w.opts.AgyEndpoints != nil && core.UUIDRe.MatchString(session) && core.RunIDRe.MatchString(runID) {
		reason, err := w.opts.AgyEndpoints.Deliver(ctx, session, runID, line)
		if err == nil {
			return
		}
		w.logger().Warn("workflow poll: agy direct callback failed, falling back to .line", "run_id", runID, "reason", reason)
	}
	if !core.UUIDRe.MatchString(session) || !core.RunIDRe.MatchString(runID) {
		w.logger().Warn("workflow poll: callback skipped, unsafe callback path", "run_id", runID)
		return
	}
	dirFD, err := ensureCallbackDir(w.opts.JaxosHome, session)
	if err != nil {
		w.logger().Warn("workflow poll: callback directory failed", "run_id", runID, "error", err)
		return
	}
	defer func() { _ = unix.Close(dirFD) }()
	if err := writeAtomicNoFollowAt(dirFD, runID+".line", []byte(line+"\n")); err != nil {
		w.logger().Warn("workflow poll: callback write failed", "run_id", runID, "error", err)
	}
}

func ensureCallbackDir(jaxosHome, session string) (int, error) {
	if jaxosHome == "" || !filepath.IsAbs(jaxosHome) {
		return -1, fmt.Errorf("%w: unsafe jaxos home", workflow.ErrUnsafePath)
	}
	homeFD, err := workflow.OpenDirNoFollow(jaxosHome)
	if err != nil {
		return -1, err
	}
	cbFD, err := openOrMkdirChildNoFollow(homeFD, "callbacks", 0o700)
	_ = unix.Close(homeFD)
	if err != nil {
		return -1, err
	}
	sessionFD, err := openOrMkdirChildNoFollow(cbFD, session, 0o700)
	_ = unix.Close(cbFD)
	if err != nil {
		return -1, err
	}
	return sessionFD, nil
}

func openOrMkdirChildNoFollow(parentFD int, name string, perm uint32) (int, error) {
	const flags = unix.O_RDONLY | unix.O_NOFOLLOW | unix.O_DIRECTORY | unix.O_CLOEXEC
	fd, err := unix.Openat(parentFD, name, flags, 0)
	if errors.Is(err, unix.ENOENT) {
		if mkErr := unix.Mkdirat(parentFD, name, perm); mkErr != nil && !errors.Is(mkErr, unix.EEXIST) {
			if errors.Is(mkErr, unix.ELOOP) || errors.Is(mkErr, unix.ENOTDIR) {
				return -1, fmt.Errorf("%w: %w", workflow.ErrUnsafePath, mkErr)
			}
			return -1, mkErr
		}
		fd, err = unix.Openat(parentFD, name, flags, 0)
	}
	if err != nil && (errors.Is(err, unix.ELOOP) || errors.Is(err, unix.ENOTDIR)) {
		return -1, fmt.Errorf("%w: %w", workflow.ErrUnsafePath, err)
	}
	return fd, err
}

func writeAtomicNoFollowAt(dirFD int, name string, data []byte) error {
	var st unix.Stat_t
	if err := unix.Fstatat(dirFD, name, &st, unix.AT_SYMLINK_NOFOLLOW); err == nil {
		if st.Mode&unix.S_IFMT != unix.S_IFREG {
			return fmt.Errorf("%w: unsafe destination file", workflow.ErrUnsafePath)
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
	if err := flockDirExclusive(dirFD); err != nil {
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

const (
	callbackDirLockTimeout = 1 * time.Second
	callbackDirLockPoll    = 10 * time.Millisecond
)

// callbackDirLockWait bounds exclusive flock acquisition on the callback session
// directory; overridden only in tests.
var callbackDirLockWait = callbackDirLockTimeout

func flockDirExclusive(dirFD int) error {
	wait := callbackDirLockWait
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

// writeSpool atomically writes finished.json before the terminal event is
// ingested, so a later tick can replay it if delivery fails.
func writeSpool(path string, event map[string]any) error {
	raw, err := json.Marshal(event)
	if err != nil {
		return err
	}
	return writeAtomicNoFollow(filepath.Dir(path), filepath.Base(path), raw)
}

func writeAtomicNoFollow(dir, name string, data []byte) error {
	dest := filepath.Join(dir, name)
	if info, err := os.Lstat(dest); err == nil {
		if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
			return errors.New("unsafe destination file")
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	var suffix [8]byte
	if _, err := rand.Read(suffix[:]); err != nil {
		return err
	}
	tmp := filepath.Join(dir, fmt.Sprintf(".%s.%s.tmp", name, hex.EncodeToString(suffix[:])))
	file, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL|unix.O_NOFOLLOW, 0o600)
	if err != nil {
		return err
	}
	cleanup := func(cause error) error {
		_ = file.Close()
		_ = os.Remove(tmp)
		return cause
	}
	if _, err := file.Write(data); err != nil {
		return cleanup(err)
	}
	if err := file.Sync(); err != nil {
		return cleanup(err)
	}
	if err := file.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, dest); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// readTailNoFollow opens path without following symlinks or blocking on FIFOs,
// verifies it is a regular file via Fstat, and reads at most the final capBytes
// bytes. truncated is true when the read started past byte 0.
func readTailNoFollow(path string, capBytes int64) ([]byte, bool, bool) {
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, false, false
	}
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil || st.Mode&unix.S_IFMT != unix.S_IFREG {
		_ = unix.Close(fd)
		return nil, false, false
	}
	file := os.NewFile(uintptr(fd), path)
	defer func() { _ = file.Close() }()
	offset := int64(0)
	if st.Size > capBytes {
		offset = st.Size - capBytes
		if _, err := file.Seek(offset, io.SeekStart); err != nil {
			return nil, false, false
		}
	}
	data, err := io.ReadAll(io.LimitReader(file, capBytes))
	if err != nil {
		return nil, false, false
	}
	return data, offset > 0, true
}
