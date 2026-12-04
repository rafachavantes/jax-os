package workers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

// sendCallback writes the shared [JAXFLOW] completion line through `codex
// queue` for Codex callers or the callback file drop for everyone else.
func (w *workflowPoll) sendCallback(started map[string]any, runID, role, stage, diagnostic string, ledgerPending bool) {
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
		if _, err := w.runner().Run(context.Background(), host.Command{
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
	dir := filepath.Join(w.opts.JaxosHome, "callbacks", session)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		w.logger().Warn("workflow poll: callback directory failed", "run_id", runID, "error", err)
		return
	}
	dest := filepath.Join(dir, runID+".line")
	tmp := dest + ".tmp"
	if err := os.WriteFile(tmp, []byte(line+"\n"), 0o600); err != nil {
		w.logger().Warn("workflow poll: callback write failed", "run_id", runID, "error", err)
		return
	}
	if err := os.Rename(tmp, dest); err != nil {
		_ = os.Remove(tmp)
		w.logger().Warn("workflow poll: callback rename failed", "run_id", runID, "error", err)
	}
}

// writeSpool atomically writes finished.json before the terminal event is
// ingested, so a later tick can replay it if delivery fails.
func writeSpool(path string, event map[string]any) error {
	raw, err := json.Marshal(event)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if info, err := os.Lstat(tmp); err == nil {
		if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
			return errors.New("unsafe spool temp file")
		}
		if err := os.Remove(tmp); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	file, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL|unix.O_NOFOLLOW, 0o600)
	if err != nil {
		return err
	}
	if _, err := file.Write(raw); err != nil {
		_ = file.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := file.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}
