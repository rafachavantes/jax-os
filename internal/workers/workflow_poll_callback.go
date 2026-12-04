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
)

// sendCallback writes the shared [JAXFLOW] completion line through `codex
// queue` for Codex callers or the callback file drop for everyone else.
func (w *workflowPoll) sendCallback(ctx context.Context, started map[string]any, runID, role, stage, diagnostic string, ledgerPending bool) {
	if ctx.Err() != nil {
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
	if caller == "codex" {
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
	if !core.UUIDRe.MatchString(session) || !core.RunIDRe.MatchString(runID) {
		w.logger().Warn("workflow poll: callback skipped, unsafe callback path", "run_id", runID)
		return
	}
	dir, err := ensureCallbackDir(w.opts.JaxosHome, session)
	if err != nil {
		w.logger().Warn("workflow poll: callback directory failed", "run_id", runID, "error", err)
		return
	}
	if err := writeAtomicNoFollow(dir, runID+".line", []byte(line+"\n")); err != nil {
		w.logger().Warn("workflow poll: callback write failed", "run_id", runID, "error", err)
	}
}

func ensureCallbackDir(jaxosHome, session string) (string, error) {
	if jaxosHome == "" {
		return "", errors.New("empty jaxos home")
	}
	homeRoot, err := filepath.EvalSymlinks(jaxosHome)
	if err != nil {
		return "", err
	}
	callbacksDir, ok := ensureChildDir(homeRoot, homeRoot, "callbacks")
	if !ok {
		return "", errors.New("unsafe callbacks directory")
	}
	sessionDir, ok := ensureChildDir(homeRoot, callbacksDir, session)
	if !ok {
		return "", errors.New("unsafe callback session directory")
	}
	return sessionDir, nil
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
