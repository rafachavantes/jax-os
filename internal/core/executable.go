package core

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
)

// IsReservedWorkflowBasename reports whether path's basename is routed to a
// dedicated CLI handler by cmd/jaxos/main.go instead of the flow subcommands.
func IsReservedWorkflowBasename(path string) bool {
	base := filepath.Base(path)
	return base == "jax-init" || base == "jaxflow-hook"
}

// AbsPreserveBase makes raw absolute without evaluating the final component's
// symlink, so alias basenames (jaxflow, trailing-space names) survive. Parent
// components, including "symlink/.." sequences, are resolved through the real
// filesystem.
func AbsPreserveBase(raw string) (string, error) {
	dirPart, basePart := ".", raw
	if idx := strings.LastIndexByte(raw, os.PathSeparator); idx >= 0 {
		if idx == 0 {
			dirPart = string(os.PathSeparator)
		} else {
			dirPart = raw[:idx]
		}
		basePart = raw[idx+1:]
	}
	if basePart == "" || basePart == "." || basePart == ".." {
		return "", fmt.Errorf("invalid executable path %q", raw)
	}
	if !filepath.IsAbs(dirPart) {
		wd, err := os.Getwd()
		if err != nil {
			return "", err
		}
		wdReal, err := filepath.EvalSymlinks(wd)
		if err != nil {
			return "", err
		}
		dirPart = wdReal + string(os.PathSeparator) + dirPart
	}
	absDir, err := filepath.EvalSymlinks(dirPart)
	if err != nil {
		return "", err
	}
	return filepath.Join(absDir, basePart), nil
}

// ResolveJaxosExecutable resolves the jaxos/jaxflow binary used by worker
// dispatch, HTTP workflow actions and /proc inspection. A non-empty configured
// path is authoritative: its failure never falls through. Otherwise it tries
// executableFn (os.Executable by default) and then lookPathFn("jaxos").
func ResolveJaxosExecutable(configured string, executableFn func() (string, error), lookPathFn func(string) (string, error)) (string, error) {
	if executableFn == nil {
		executableFn = os.Executable
	}
	if lookPathFn == nil {
		lookPathFn = exec.LookPath
	}
	validateCandidate := func(raw string) (string, error) {
		if raw == "" {
			return "", errors.New("empty executable path")
		}
		absPath, err := AbsPreserveBase(raw)
		if err != nil {
			return "", err
		}
		if IsReservedWorkflowBasename(absPath) {
			return "", fmt.Errorf("reserved executable basename %q", filepath.Base(absPath))
		}
		info, err := os.Stat(absPath)
		if err != nil {
			return "", err
		}
		if !info.Mode().IsRegular() {
			return "", fmt.Errorf("not a regular file: %s", absPath)
		}
		if err := unix.Faccessat(unix.AT_FDCWD, absPath, unix.X_OK, unix.AT_EACCESS); err != nil {
			return "", err
		}
		return absPath, nil
	}
	if strings.TrimSpace(configured) != "" {
		return validateCandidate(configured)
	}
	if p, err := executableFn(); err == nil && p != "" {
		if abs, verr := validateCandidate(p); verr == nil {
			return abs, nil
		}
	}
	if p, err := lookPathFn("jaxos"); err == nil && p != "" {
		if abs, verr := validateCandidate(p); verr == nil {
			return abs, nil
		}
	}
	return "", errors.New("jaxos executable unavailable")
}
