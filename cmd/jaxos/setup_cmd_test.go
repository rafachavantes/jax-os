package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/setup"
)

func cliRunner(overrides map[string]setup.CmdResult) setup.CmdRunner {
	return func(_ context.Context, name string, args ...string) setup.CmdResult {
		key := strings.Join(append([]string{name}, args...), " ")
		if result, ok := overrides[key]; ok {
			return result
		}
		switch {
		case len(args) > 0 && args[len(args)-1] == "--version":
			return setup.CmdResult{Stdout: "v1.0\n"}
		case name == "systemctl" && len(args) > 0 && args[0] == "is-system-running":
			return setup.CmdResult{Stdout: "running\n"}
		case name == "systemctl":
			return setup.CmdResult{Stdout: "inactive\n"}
		case name == "loginctl":
			return setup.CmdResult{Stdout: "Linger=yes\n"}
		}
		return setup.CmdResult{}
	}
}

func cliExecutable(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
}

func cliOptions(t *testing.T) setup.Options {
	t.Helper()
	home := t.TempDir()
	bin := filepath.Join(home, "bin")
	for _, name := range []string{"git", "tmux", "rg", "claude"} {
		cliExecutable(t, filepath.Join(bin, name))
	}
	cliExecutable(t, filepath.Join(home, "jaxos"))
	return setup.Options{
		UserHome:      home,
		JaxosHome:     filepath.Join(home, ".jax-os"),
		PathEnv:       bin,
		UserName:      "tester",
		LookupEnv:     func(string) (string, bool) { return "", false },
		Executable:    func() (string, error) { return filepath.Join(home, "jaxos"), nil },
		Run:           cliRunner(nil),
		PortAvailable: func(string, int) bool { return true },
		Health:        func(string) (int, []byte, error) { return 0, nil, os.ErrNotExist },
		Now:           time.Now,
		Stdin:         bytes.NewReader(nil),
		Stdout:        &bytes.Buffer{},
		Stderr:        &bytes.Buffer{},
		IsTTY:         false,
	}
}

func runCLI(t *testing.T, opts setup.Options, args ...string) (int, string, string) {
	t.Helper()
	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	opts.Stdout = stdout
	opts.Stderr = stderr
	code := runSetupCLI(args, opts)
	return code, stdout.String(), stderr.String()
}

func TestSetupCheckJSONAndExitCodes(t *testing.T) {
	opts := cliOptions(t)
	target := filepath.Join(t.TempDir(), "check-home")

	code, stdout, stderr := runCLI(t, opts, "--check", "--json", "--home", target)
	if code != 0 {
		t.Fatalf("check exit = %d, stderr = %s", code, stderr)
	}
	if !strings.Contains(stdout, `"ok":true`) {
		t.Fatalf("check json = %s", stdout)
	}
	if _, err := os.Lstat(target); !os.IsNotExist(err) {
		t.Fatalf("check wrote the home: %v", err)
	}

	opts.PortAvailable = func(string, int) bool { return false }
	opts.Health = func(string) (int, []byte, error) { return 404, []byte("no"), nil }
	code, stdout, _ = runCLI(t, opts, "--check", "--json", "--home", target)
	if code != 1 || !strings.Contains(stdout, `"ok":false`) {
		t.Fatalf("check exit = %d, stdout = %s", code, stdout)
	}
	if _, err := os.Lstat(target); !os.IsNotExist(err) {
		t.Fatalf("check wrote the home: %v", err)
	}
}

func TestSetupRefusesNonTTYWithoutHeadlessFlags(t *testing.T) {
	opts := cliOptions(t)
	code, _, stderr := runCLI(t, opts)
	if code != 1 {
		t.Fatalf("exit = %d", code)
	}
	if !strings.Contains(stderr, "--non-interactive") {
		t.Fatalf("stderr = %s", stderr)
	}
	if _, err := os.Lstat(opts.JaxosHome); !os.IsNotExist(err) {
		t.Fatalf("refusal wrote the home: %v", err)
	}
}

func TestSetupHeadlessInstallAndIdempotency(t *testing.T) {
	opts := cliOptions(t)
	opts.PortAvailable = func(string, int) bool { return false }
	opts.Health = func(string) (int, []byte, error) {
		return 200, []byte(`{"ok":true,"data":{"version":"test"}}`), nil
	}
	target := filepath.Join(t.TempDir(), "install-home")
	configPath := filepath.Join(t.TempDir(), "answers.json")
	config := `{"ownerName":"CI","port":43123,"agents":["claude"],"integrations":["linear"],"secrets":{"LINEAR_API_KEY":"ci-secret-value"}}`
	if err := os.WriteFile(configPath, []byte(config), 0o600); err != nil {
		t.Fatal(err)
	}
	args := []string{"--non-interactive", "--yes", "--config", configPath, "--home", target}

	code, stdout, stderr := runCLI(t, opts, args...)
	if code != 0 {
		t.Fatalf("install exit = %d\nstdout=%s\nstderr=%s", code, stdout, stderr)
	}
	if !strings.Contains(stdout, "Tailscale connect card") {
		t.Fatalf("missing tailscale card: %s", stdout)
	}
	for _, name := range []string{".env", "settings.json", "jaxos.db"} {
		if _, err := os.Stat(filepath.Join(target, name)); err != nil {
			t.Fatalf("%s missing: %v", name, err)
		}
	}

	backupsBefore, _ := filepath.Glob(filepath.Join(target, "*.bak-*"))
	code, _, stderr = runCLI(t, opts, args...)
	if code != 0 {
		t.Fatalf("second install exit = %d, stderr=%s", code, stderr)
	}
	backupsAfter, _ := filepath.Glob(filepath.Join(target, "*.bak-*"))
	if len(backupsAfter) != len(backupsBefore) {
		t.Fatalf("second run created backups: %v", backupsAfter)
	}
}

func TestSetupHeadlessRefusesUnrelatedPortListener(t *testing.T) {
	opts := cliOptions(t)
	opts.PortAvailable = func(string, int) bool { return false }
	opts.Health = func(string) (int, []byte, error) { return 404, []byte("other"), nil }
	target := filepath.Join(t.TempDir(), "refused-home")
	code, _, stderr := runCLI(t, opts, "--non-interactive", "--yes", "--home", target)
	if code != 1 {
		t.Fatalf("exit = %d, stderr=%s", code, stderr)
	}
	if _, err := os.Lstat(target); !os.IsNotExist(err) {
		t.Fatalf("refused run wrote the home: %v", err)
	}
}

func TestSetupDryRunTouchesNothing(t *testing.T) {
	opts := cliOptions(t)
	target := filepath.Join(t.TempDir(), "dry-home")
	code, stdout, stderr := runCLI(t, opts, "--non-interactive", "--dry-run", "--home", target)
	if code != 0 {
		t.Fatalf("dry-run exit = %d, stderr=%s", code, stderr)
	}
	if !strings.Contains(stdout, "would-") {
		t.Fatalf("dry-run plan missing: %s", stdout)
	}
	if _, err := os.Lstat(target); !os.IsNotExist(err) {
		t.Fatalf("dry-run wrote the home: %v", err)
	}
}

func TestSetupCheckPrintsTailnetAndDynamicPercentCleanly(t *testing.T) {
	opts := cliOptions(t)
	bin := opts.PathEnv
	tsPath := filepath.Join(bin, "tailscale")
	gitPath := filepath.Join(bin, "git")
	cliExecutable(t, tsPath)
	opts.Run = cliRunner(map[string]setup.CmdResult{
		tsPath + " status --json": {Stdout: `{"Self":{"DNSName":"example.ts.net."}}`},
		gitPath + " --version":    {Stdout: "git version 2.45.0 100%s\n"},
	})
	target := filepath.Join(t.TempDir(), "check-home")

	code, stdout, stderr := runCLI(t, opts, "--check", "--home", target)
	if code != 0 {
		t.Fatalf("check exit = %d\nstdout=%s\nstderr=%s", code, stdout, stderr)
	}
	if !strings.Contains(stdout, "tailnet: example.ts.net\n") {
		t.Fatalf("tailnet line malformed:\n%s", stdout)
	}
	if !strings.Contains(stdout, "100%s") {
		t.Fatalf("percent literal mangled:\n%s", stdout)
	}
	if strings.Contains(stdout, "%!(") || strings.Contains(stderr, "%!(") {
		t.Fatalf("format verb artifact in output:\nstdout=%s\nstderr=%s", stdout, stderr)
	}
}

func TestSetupErrorsAndWarningsFormatCleanly(t *testing.T) {
	opts := cliOptions(t)

	// Invalid flag error (exercises flag parse error path with % in input).
	code, stdout, stderr := runCLI(t, opts, "--bad%sflag")
	if code != 2 {
		t.Fatalf("invalid flag exit = %d, stderr=%s", code, stderr)
	}
	if !strings.Contains(stderr, "jaxos setup: ") || strings.Contains(stderr, "%!(") || strings.Contains(stdout, "%!(") {
		t.Fatalf("malformed flag error:\nstdout=%s\nstderr=%s", stdout, stderr)
	}

	// Missing config file whose path contains % (exercises setupFailure).
	missingCfg := filepath.Join(t.TempDir(), "answers-100%s.json")
	code, stdout, stderr = runCLI(t, opts, "--check", "--config", missingCfg)
	if code != 1 {
		t.Fatalf("missing config exit = %d, stderr=%s", code, stderr)
	}
	if !strings.Contains(stderr, "jaxos setup: ") || !strings.Contains(stderr, "answers-100%s.json") || strings.Contains(stderr, "%!(") {
		t.Fatalf("malformed config error:\nstdout=%s\nstderr=%s", stdout, stderr)
	}

	// Warning + apply error + dynamic plan line with % in home path.
	opts.PortAvailable = func(string, int) bool { return false }
	opts.Health = func(string) (int, []byte, error) { return 404, []byte("other"), nil }
	cfgPath := filepath.Join(t.TempDir(), "port3000.json")
	if err := os.WriteFile(cfgPath, []byte(`{"port":3000,"agents":["claude"]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	percentHome := filepath.Join(t.TempDir(), "jaxos-100%s-home")
	code, stdout, stderr = runCLI(t, opts, "--non-interactive", "--yes", "--config", cfgPath, "--home", percentHome)
	if code != 1 {
		t.Fatalf("port 3000 apply exit = %d, stderr=%s", code, stderr)
	}
	if !strings.Contains(stderr, "warning: config: port 3000") || !strings.Contains(stderr, "jaxos setup: ") {
		t.Fatalf("missing warning or error:\nstderr=%s", stderr)
	}
	if strings.Contains(stderr, "%!(") || strings.Contains(stdout, "%!(") {
		t.Fatalf("format verb artifact in apply output:\nstdout=%s\nstderr=%s", stdout, stderr)
	}

	// Dry-run plan lines with % in home path (exercises plan line printing).
	opts.PortAvailable = func(string, int) bool { return true }
	code, stdout, stderr = runCLI(t, opts, "--non-interactive", "--dry-run", "--home", percentHome)
	if code != 0 {
		t.Fatalf("dry-run exit = %d, stderr=%s", code, stderr)
	}
	if !strings.Contains(stdout, "jaxos-100%s-home") || strings.Contains(stdout, "%!(") || strings.Contains(stderr, "%!(") {
		t.Fatalf("format verb artifact in dry-run:\nstdout=%s\nstderr=%s", stdout, stderr)
	}
}
