package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/setup"
)

func runUninstallTestCLI(t *testing.T, opts setup.Options, args ...string) (int, string, string) {
	t.Helper()
	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	opts.Stdout = stdout
	opts.Stderr = stderr
	code := runUninstallCLI(args, opts)
	return code, stdout.String(), stderr.String()
}

func installFixtureForUninstall(t *testing.T) setup.Options {
	t.Helper()
	opts := cliOptions(t)
	code, stdout, stderr := runCLI(t, opts, "--non-interactive", "--yes", "--home", opts.JaxosHome)
	if code != 0 {
		t.Fatalf("fixture install failed: code=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	return opts
}

func TestUninstallCLIRefusesNonTTYWithoutYes(t *testing.T) {
	opts := installFixtureForUninstall(t)
	opts.IsTTY = false

	code, _, stderr := runUninstallTestCLI(t, opts)
	if code != 1 {
		t.Fatalf("expected exit 1, got %d", code)
	}
	if !strings.Contains(stderr, "--yes") {
		t.Fatalf("stderr = %q, want hint about --yes", stderr)
	}
	// Verify nothing was removed.
	if _, err := os.Lstat(filepath.Join(opts.UserHome, ".config", "systemd", "user", "jaxos.service")); err != nil {
		t.Fatalf("refused run removed service: %v", err)
	}
	if _, err := os.Stat(opts.JaxosHome); err != nil {
		t.Fatalf("refused run removed state: %v", err)
	}
}

func TestUninstallCLIYesPreservesState(t *testing.T) {
	opts := installFixtureForUninstall(t)
	opts.IsTTY = false

	code, stdout, stderr := runUninstallTestCLI(t, opts, "--yes")
	if code != 0 {
		t.Fatalf("uninstall --yes exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	if _, err := os.Lstat(filepath.Join(opts.UserHome, ".config", "systemd", "user", "jaxos.service")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("jaxos.service still present: %v", err)
	}
	if _, err := os.Stat(filepath.Join(opts.JaxosHome, "jaxos.db")); err != nil {
		t.Fatalf("expected jaxos.db to be preserved: %v", err)
	}
	if !strings.Contains(stdout, "Remove binary manually if desired:") {
		t.Fatalf("missing manual binary removal hint in stdout:\n%s", stdout)
	}
}

func TestUninstallCLIDryRunTouchesNothing(t *testing.T) {
	opts := installFixtureForUninstall(t)
	opts.IsTTY = false

	code, stdout, stderr := runUninstallTestCLI(t, opts, "--dry-run", "--purge")
	if code != 0 {
		t.Fatalf("dry-run exit=%d stderr=%s", code, stderr)
	}
	if !strings.Contains(stdout, "would-") {
		t.Fatalf("expected would-* lines in stdout:\n%s", stdout)
	}
	if _, err := os.Lstat(filepath.Join(opts.UserHome, ".config", "systemd", "user", "jaxos.service")); err != nil {
		t.Fatalf("dry-run removed jaxos.service: %v", err)
	}
	if _, err := os.Stat(filepath.Join(opts.JaxosHome, "jaxos.db")); err != nil {
		t.Fatalf("dry-run removed state: %v", err)
	}
}

func TestUninstallCLIPurgeRemovesJaxosHome(t *testing.T) {
	opts := installFixtureForUninstall(t)
	opts.IsTTY = false

	code, stdout, stderr := runUninstallTestCLI(t, opts, "--yes", "--purge", "--home", opts.JaxosHome)
	if code != 0 {
		t.Fatalf("uninstall --yes --purge exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	if _, err := os.Lstat(opts.JaxosHome); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected %s to be purged, err=%v", opts.JaxosHome, err)
	}
}

func TestUninstallCLIJSON(t *testing.T) {
	opts := installFixtureForUninstall(t)
	opts.IsTTY = false

	// Error JSON when non-TTY without --yes.
	code, stdout, _ := runUninstallTestCLI(t, opts, "--json")
	if code != 1 {
		t.Fatalf("expected exit 1, got %d", code)
	}
	var errEnv struct {
		OK    bool   `json:"ok"`
		Code  string `json:"code"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal([]byte(stdout), &errEnv); err != nil {
		t.Fatalf("invalid error json %q: %v", stdout, err)
	}
	if errEnv.OK || errEnv.Code != "non-interactive" {
		t.Fatalf("unexpected error envelope: %+v", errEnv)
	}

	// Success JSON with --yes.
	code, stdout, stderr := runUninstallTestCLI(t, opts, "--yes", "--json")
	if code != 0 {
		t.Fatalf("uninstall --yes --json exit=%d stderr=%s", code, stderr)
	}
	var okEnv struct {
		OK   bool                  `json:"ok"`
		Data setup.UninstallResult `json:"data"`
	}
	if err := json.Unmarshal([]byte(stdout), &okEnv); err != nil {
		t.Fatalf("invalid ok json %q: %v", stdout, err)
	}
	if !okEnv.OK || !okEnv.Data.StatePreserved || okEnv.Data.Purge || len(okEnv.Data.Plan) == 0 {
		t.Fatalf("unexpected ok envelope: %+v", okEnv)
	}
	if !strings.HasPrefix(okEnv.Data.RemoveBinaryCommand, "rm -- ") {
		t.Fatalf("missing removeBinaryCommand: %+v", okEnv.Data)
	}
}

func TestUninstallCLIInteractiveConfirmAndCancel(t *testing.T) {
	opts := installFixtureForUninstall(t)
	opts.IsTTY = true

	// Decline confirmation -> cancels cleanly without touching anything.
	opts.Stdin = strings.NewReader("n\n")
	code, stdout, stderr := runUninstallTestCLI(t, opts)
	if code != 0 {
		t.Fatalf("cancel exit=%d stderr=%s", code, stderr)
	}
	if !strings.Contains(stdout, "Proceed with uninstall? [y/N]:") || !strings.Contains(stdout, "Cancelled") {
		t.Fatalf("unexpected cancel output:\n%s", stdout)
	}
	if _, err := os.Lstat(filepath.Join(opts.UserHome, ".config", "systemd", "user", "jaxos.service")); err != nil {
		t.Fatalf("cancelled uninstall removed service: %v", err)
	}

	// Accept confirmation -> runs uninstall and renders summary card.
	opts.Stdin = strings.NewReader("y\n")
	code, stdout, stderr = runUninstallTestCLI(t, opts)
	if code != 0 {
		t.Fatalf("confirmed exit=%d stderr=%s", code, stderr)
	}
	if !strings.Contains(stdout, "Uninstall Complete") || !strings.Contains(stdout, "Remove binary manually if desired:") {
		t.Fatalf("unexpected interactive completion output:\n%s", stdout)
	}
	if _, err := os.Lstat(filepath.Join(opts.UserHome, ".config", "systemd", "user", "jaxos.service")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("confirmed uninstall left jaxos.service: %v", err)
	}
	if _, err := os.Stat(filepath.Join(opts.JaxosHome, "jaxos.db")); err != nil {
		t.Fatalf("confirmed uninstall without --purge deleted state: %v", err)
	}
}
