package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/setup"
	"github.com/rafachavantes/jax-os/internal/update"
)

type fakeUpdateRunner struct {
	result update.UpdateResult
	got    update.RunOptions
}

func (f *fakeUpdateRunner) Run(_ context.Context, opts update.RunOptions) update.UpdateResult {
	f.got = opts
	return f.result
}

func useFakeUpdateRunner(t *testing.T, runner updateRunner) {
	t.Helper()
	original := updateRunnerFactory
	t.Cleanup(func() { updateRunnerFactory = original })
	updateRunnerFactory = func(update.UpdaterOptions) updateRunner { return runner }
}

func updateCLIOptions(t *testing.T) setup.Options {
	t.Helper()
	return setup.Options{
		UserHome:  t.TempDir(),
		JaxosHome: filepath.Join(t.TempDir(), "jaxos-home"),
		Stdin:     bytes.NewReader(nil),
		Stdout:    &bytes.Buffer{},
		Stderr:    &bytes.Buffer{},
		IsTTY:     false,
	}
}

func runUpdateCLIForTest(t *testing.T, opts setup.Options, args ...string) (int, string, string) {
	t.Helper()
	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	opts.Stdout = stdout
	opts.Stderr = stderr
	code := runUpdateCLI("/usr/local/bin/jaxos", args, opts)
	return code, stdout.String(), stderr.String()
}

func TestUpdateCLIFlagErrors(t *testing.T) {
	opts := updateCLIOptions(t)
	if code, _, stderr := runUpdateCLIForTest(t, opts, "--nope"); code != 2 || !strings.Contains(stderr, "jaxos update:") {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	if code, _, stderr := runUpdateCLIForTest(t, opts, "extra"); code != 2 || !strings.Contains(stderr, "unexpected argument") {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
}

func TestUpdateCLIJSONEnvelope(t *testing.T) {
	opts := updateCLIOptions(t)

	useFakeUpdateRunner(t, &fakeUpdateRunner{result: update.UpdateResult{
		Status: update.ResultUpdateAvailable, PreviousVersion: "0.1.0", TargetVersion: "0.2.0", ExitCode: 0,
	}})
	code, stdout, _ := runUpdateCLIForTest(t, opts, "--check", "--json")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	var okEnvelope struct {
		OK   bool            `json:"ok"`
		Data json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal([]byte(stdout), &okEnvelope); err != nil {
		t.Fatalf("json: %v (%s)", err, stdout)
	}
	if !okEnvelope.OK || !strings.Contains(string(okEnvelope.Data), `"status":"update_available"`) {
		t.Fatalf("envelope = %s", stdout)
	}

	useFakeUpdateRunner(t, &fakeUpdateRunner{result: update.UpdateResult{Code: "checksum-mismatch", ExitCode: 1}})
	code, stdout, _ = runUpdateCLIForTest(t, opts, "--json")
	if code != 1 {
		t.Fatalf("exit = %d", code)
	}
	var failEnvelope struct {
		OK    bool   `json:"ok"`
		Code  string `json:"code"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal([]byte(stdout), &failEnvelope); err != nil {
		t.Fatalf("json: %v (%s)", err, stdout)
	}
	if failEnvelope.OK || failEnvelope.Code != "checksum-mismatch" || failEnvelope.Error == "" {
		t.Fatalf("envelope = %s", stdout)
	}
}

func TestUpdateCLIPlainFallback(t *testing.T) {
	opts := updateCLIOptions(t)
	useFakeUpdateRunner(t, &fakeUpdateRunner{result: update.UpdateResult{
		Status: update.ResultUpdateAvailable, PreviousVersion: "0.1.0", TargetVersion: "0.2.0",
	}})
	t.Setenv("NO_COLOR", "1")
	code, stdout, _ := runUpdateCLIForTest(t, opts, "--check")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	if strings.Contains(stdout, "\x1b[") {
		t.Fatalf("plain output contains ANSI: %q", stdout)
	}
	for _, needle := range []string{"status:", "update_available", "previous:", "0.1.0", "target:", "0.2.0"} {
		if !strings.Contains(stdout, needle) {
			t.Fatalf("missing %q in %q", needle, stdout)
		}
	}
}

func TestUpdateCLIRealBinaryCrossDirectorySymlink(t *testing.T) {
	built := filepath.Join(t.TempDir(), "jaxos-v0.1.0")
	build := exec.Command("go", "build", "-o", built, ".")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	dirA := t.TempDir()
	dirB := t.TempDir()
	versioned := filepath.Join(dirB, "jaxos-v0.1.0")
	if err := os.Rename(built, versioned); err != nil {
		t.Fatal(err)
	}
	entry := filepath.Join(dirA, "jaxos")
	if err := os.Symlink(versioned, entry); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(entry, "update")
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("cross-directory symlink was accepted: %s", out)
	}
	if !strings.Contains(string(out), "symlink-escape-refused") {
		t.Fatalf("output = %s", out)
	}
	data, err := os.ReadFile(versioned)
	if err != nil || len(data) == 0 {
		t.Fatalf("original binary touched: %v", err)
	}
}
