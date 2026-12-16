package flow

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

type childLogCapture struct {
	file         *os.File
	headCap      int
	tailCap      int
	headWriten   int
	postHead     int
	tail         []byte
	finalizeOnce sync.Once
	finalText    string
	finalErr     error
}

func newChildLogCapture(path string, headCap, tailCap int) (*childLogCapture, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	fd, err := unix.Open(path, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return nil, err
	}
	return &childLogCapture{file: os.NewFile(uintptr(fd), path), headCap: headCap, tailCap: tailCap}, nil
}

func (c *childLogCapture) writeChunk(chunk []byte) error {
	if c.headWriten < c.headCap {
		take := len(chunk)
		if remaining := c.headCap - c.headWriten; take > remaining {
			take = remaining
		}
		if _, err := c.file.Write(chunk[:take]); err != nil {
			return err
		}
		c.headWriten += take
		chunk = chunk[take:]
	}
	if len(chunk) > 0 {
		c.postHead += len(chunk)
		c.tail = append(c.tail, chunk...)
		if len(c.tail) > c.tailCap {
			c.tail = c.tail[len(c.tail)-c.tailCap:]
		}
	}
	return nil
}

func (c *childLogCapture) finalize() (string, error) {
	c.finalizeOnce.Do(func() {
		c.finalText, c.finalErr = c.finalizeLocked()
	})
	return c.finalText, c.finalErr
}

func (c *childLogCapture) finalizeLocked() (string, error) {
	if c.postHead > c.tailCap {
		omitted := c.postHead - c.tailCap
		if _, err := fmt.Fprintf(c.file, "[jaxflow: %d bytes omitted]\n", omitted); err != nil {
			_ = c.file.Close()
			return "", err
		}
	}
	if _, err := c.file.Write(c.tail); err != nil {
		_ = c.file.Close()
		return "", err
	}
	path := c.file.Name()
	if err := c.file.Close(); err != nil {
		return "", err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	text := string(raw)
	redacted := core.RedactSecrets(text)
	if redacted != text {
		var random [8]byte
		_, _ = rand.Read(random[:])
		tmp := path + "." + hex.EncodeToString(random[:]) + ".tmp"
		fd, openErr := unix.Open(tmp, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
		if openErr != nil {
			return "", openErr
		}
		file := os.NewFile(uintptr(fd), tmp)
		if _, writeErr := file.WriteString(redacted); writeErr != nil {
			_ = file.Close()
			_ = os.Remove(tmp)
			return "", writeErr
		}
		if syncErr := file.Sync(); syncErr != nil {
			_ = file.Close()
			_ = os.Remove(tmp)
			return "", syncErr
		}
		if closeErr := file.Close(); closeErr != nil {
			_ = os.Remove(tmp)
			return "", closeErr
		}
		if renameErr := os.Rename(tmp, path); renameErr != nil {
			_ = os.Remove(tmp)
			return "", renameErr
		}
	}
	return redacted, nil
}

func publishChildPID(path string, pid int) error {
	var random [8]byte
	_, _ = rand.Read(random[:])
	tmp := path + "." + hex.EncodeToString(random[:]) + ".tmp"
	fd, err := unix.Open(tmp, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return err
	}
	file := os.NewFile(uintptr(fd), tmp)
	removeTmp := true
	defer func() {
		if removeTmp {
			_ = os.Remove(tmp)
		}
	}()
	if _, err := file.WriteString(strconv.Itoa(pid) + "\n"); err != nil {
		_ = file.Close()
		return err
	}
	if err := file.Sync(); err != nil {
		_ = file.Close()
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	removeTmp = false
	return nil
}

func terminateGroup(cmd *exec.Cmd, grace time.Duration) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	pgid := cmd.Process.Pid
	_ = syscall.Kill(-pgid, syscall.SIGTERM)
	done := make(chan struct{})
	go func() {
		for i := 0; i < 100; i++ {
			if syscall.Kill(-pgid, 0) != nil {
				close(done)
				return
			}
			time.Sleep(grace / 100)
		}
		close(done)
	}()
	<-done
	if syscall.Kill(-pgid, 0) == nil {
		_ = syscall.Kill(-pgid, syscall.SIGKILL)
	}
}

func interruptedPayload(e *Env, ctx *workerSignalContext, signalName, lastLine string) map[string]any {
	stage := "worker"
	diagnostic := "worker interrupted by " + signalName
	if message, ok := workflow.RuntimeErrorDiagnostic(lastLine); ok {
		stage, diagnostic = "runtime", message
	}
	payload := map[string]any{
		"phase": ctx.phase, "exit_code": nil, "contract_status": "interrupted",
		"report_path": nil, "stage": stage, "diagnostic": diagnostic,
		"summary": flatBound(diagnostic, 200),
	}
	if ctx.role == "builder" {
		headSHA := ""
		if ctx.worktree != "" {
			if info, err := os.Stat(ctx.worktree); err == nil && info.IsDir() {
				head := e.run([]string{"git", "rev-parse", "--verify", "HEAD^{commit}"}, ctx.worktree)
				candidate := strings.TrimSpace(head.Stdout)
				if head.Code == 0 && isHexSHA(candidate) && isHexSHA(ctx.baseSHA) && candidate != ctx.baseSHA {
					if e.run([]string{"git", "merge-base", "--is-ancestor", ctx.baseSHA, candidate}, ctx.worktree).Code == 0 {
						headSHA = candidate
					}
				}
			}
		}
		payload["head_sha"] = headSHA
		payload["result"] = "failure"
	}
	return payload
}

func handleWorkerSignal(e *Env, ctx *workerSignalContext, signalName, logText string) {
	lastLine := lastNonEmptyLine(core.RedactSecrets(logText))
	if lastLine == "" && logText == "" {
		if raw, err := os.ReadFile(ctx.logPath); err == nil {
			lastLine = lastNonEmptyLine(core.RedactSecrets(string(raw)))
		}
	}
	payload := interruptedPayload(e, ctx, signalName, lastLine)
	if ctx.persist {
		persistResumeCheckpoint(e, ctx.manifest, ctx.spoolRepo, ctx.worktree, payload)
		captureCheckpointBestEffort(e, ctx.manifest, ctx.spoolRepo, ctx.worktree, ctx.claimHeld)
	}
	event := map[string]any{
		"run_id": ctx.runID, "project": ctx.project, "role": ctx.role,
		"type": "run-finished", "source": "deterministic", "emitter": "wrapper",
		"payload": payload,
	}
	delivered := deliverTerminalEvent(e, ctx.spoolRepo, ctx.runID, event)
	stage := strValue(payload, "stage")
	diagnostic := strValue(payload, "diagnostic")
	sendCallback(e, ctx.manifest, ctx.kind, ctx.outcome, nil, &stage, &diagnostic, "interrupted", !delivered)
}

// runChild spawns the child in its own process group, drains child.log, publishes
// child.pid, and coordinates signal teardown through one sync.Once.
func runChild(e *Env, spec childSpec) childResult {
	capture, err := newChildLogCapture(spec.logPath, childLogHead, childLogTailCap)
	if err != nil {
		return childResult{status: "log-failed", exitCode: 1}
	}
	promptFile, promptErr := os.Open(spec.promptPath)
	if promptErr != nil {
		_ = capture.file.Close()
		return childResult{status: "prompt-failed", exitCode: 1}
	}
	defer func() { _ = promptFile.Close() }()

	pr, pw, pipeErr := os.Pipe()
	if pipeErr != nil {
		_ = capture.file.Close()
		return childResult{status: "pipe-failed", exitCode: 1}
	}
	var stdoutSink io.Writer = pw
	var stderrSink io.Writer = pw
	var reportFile *os.File
	if spec.stdoutFile != "" {
		reportFile, err = os.OpenFile(spec.stdoutFile, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
		if err != nil {
			_ = pr.Close()
			_ = pw.Close()
			_ = capture.file.Close()
			return childResult{status: "report-open-failed", exitCode: 1}
		}
		stdoutSink = reportFile
	}

	cmd := exec.Command(spec.argv[0], spec.argv[1:]...)
	cmd.Dir = spec.cwd
	cmd.Env = spec.env
	cmd.Stdin = promptFile
	cmd.Stdout = stdoutSink
	cmd.Stderr = stderrSink
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if startErr := cmd.Start(); startErr != nil {
		_ = pr.Close()
		_ = pw.Close()
		if reportFile != nil {
			_ = reportFile.Close()
		}
		_ = capture.file.Close()
		if os.IsNotExist(startErr) || errors.Is(startErr, exec.ErrNotFound) {
			return childResult{status: "missing-cli", exitCode: 1}
		}
		return childResult{status: "start-failed", exitCode: 1}
	}
	_ = pw.Close()
	if reportFile != nil {
		_ = reportFile.Close()
	}
	pidWriter := e.ChildPIDWrite
	if pidWriter == nil {
		pidWriter = publishChildPID
	}
	if pidErr := pidWriter(spec.pidPath, cmd.Process.Pid); pidErr != nil {
		reaped := make(chan struct{})
		go func() {
			_ = cmd.Wait()
			close(reaped)
		}()
		terminateGroup(cmd, signalGrace(e))
		<-reaped
		_ = pr.Close()
		_ = os.Remove(spec.pidPath)
		_, _ = capture.finalize()
		return childResult{status: "pid-failed", exitCode: 1}
	}
	removePID := func() { _ = os.Remove(spec.pidPath) }

	drainDone := make(chan struct{})
	var capturedText string
	var captureErr error
	go func() {
		buffer := make([]byte, 1<<16)
		for {
			n, readErr := pr.Read(buffer)
			if n > 0 {
				if writeErr := capture.writeChunk(buffer[:n]); writeErr != nil && captureErr == nil {
					captureErr = writeErr
				}
			}
			if readErr != nil {
				break
			}
		}
		_ = pr.Close()
		close(drainDone)
	}()

	waitFinished := make(chan struct{})
	go func() {
		_ = cmd.Wait()
		close(waitFinished)
	}()

	var terminated atomic.Bool
	teardownDone := make(chan struct{})
	var finishOnce sync.Once
	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGTERM, syscall.SIGHUP)
	defer signal.Stop(sigCh)
	go func() {
		select {
		case sig := <-sigCh:
			finishOnce.Do(func() {
				terminated.Store(true)
				terminateGroup(cmd, signalGrace(e))
				<-waitFinished
				<-drainDone
				removePID()
				logText, _ := capture.finalize()
				if spec.signalContext != nil {
					handleWorkerSignal(e, spec.signalContext, sig.String(), logText)
				}
				close(teardownDone)
			})
		case <-waitFinished:
		}
	}()

	<-drainDone
	<-waitFinished
	normalFinish := false
	finishOnce.Do(func() {
		normalFinish = true
	})
	if !normalFinish || terminated.Load() {
		select {
		case <-teardownDone:
		case <-time.After(15 * time.Second):
		}
		return childResult{status: "terminated", exitCode: 0, interrupted: true}
	}
	removePID()
	if e != nil && e.BeforeLogFinalize != nil {
		e.BeforeLogFinalize()
	}
	capturedText, captureErr = capture.finalize()
	if captureErr != nil {
		return childResult{status: "log-failed", exitCode: 1}
	}
	exitCode := cmd.ProcessState.ExitCode()
	if exitCode < 0 || exitCode > 255 {
		exitCode = 1
	}
	return childResult{status: "ok", exitCode: exitCode, logText: capturedText}
}
