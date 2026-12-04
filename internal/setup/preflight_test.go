package setup

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

func preflightOptions(t *testing.T, tools ...string) Options {
	t.Helper()
	opts := testOptions(t)
	bin := filepath.Join(opts.UserHome, "bin")
	for _, name := range tools {
		makeExecutable(t, filepath.Join(bin, name))
	}
	opts.PathEnv = bin
	return opts
}

func findCheck(report Preflight, name string) (Check, bool) {
	for _, check := range report.Checks {
		if check.Name == name {
			return check, true
		}
	}
	return Check{}, false
}

func TestPreflightMatrixAllPass(t *testing.T) {
	opts := preflightOptions(t, "git", "tmux", "rg", "claude", "codex", "opencode", "agy")
	cfg := DefaultConfig(opts.UserHome)
	report := RunPreflight(context.Background(), opts, cfg)
	if report.ExitCode() != 0 {
		t.Fatalf("exit = %d, failures = %v", report.ExitCode(), report.RequiredFailures())
	}
	for _, name := range []string{"os", "systemd-user", "linger", "cli:git", "cli:tmux", "cli:rg", "port", "agent:claude", "agent:codex", "agent:opencode", "agent:agy"} {
		check, ok := findCheck(report, name)
		if !ok {
			t.Fatalf("missing check %s", name)
		}
		if check.Status != StatusPass {
			t.Fatalf("%s = %s (%s)", name, check.Status, check.Detail)
		}
	}
}

func TestPreflightMissingRequiredCLI(t *testing.T) {
	opts := preflightOptions(t, "git", "tmux")
	cfg := DefaultConfig(opts.UserHome)
	report := RunPreflight(context.Background(), opts, cfg)
	check, _ := findCheck(report, "cli:rg")
	if check.Status != StatusFail || !check.Required {
		t.Fatalf("rg check = %+v", check)
	}
	if report.ExitCode() != 1 {
		t.Fatalf("exit = %d", report.ExitCode())
	}
}

func TestPreflightOccupiedPortWithJaxOSHealth(t *testing.T) {
	opts := preflightOptions(t, "git", "tmux", "rg", "claude")
	opts.PortAvailable = func(string, int) bool { return false }
	opts.Health = func(url string) (int, []byte, error) {
		if !strings.HasSuffix(url, "/api/health") {
			t.Fatalf("unexpected url %s", url)
		}
		return 200, []byte(`{"ok":true,"data":{"version":"test"}}`), nil
	}
	cfg := DefaultConfig(opts.UserHome)
	report := RunPreflight(context.Background(), opts, cfg)
	check, _ := findCheck(report, "port")
	if check.Status != StatusPass || !report.ExistingJaxOS {
		t.Fatalf("port = %+v existing=%v", check, report.ExistingJaxOS)
	}
}

func TestPreflightUnrelatedPortListenerRefused(t *testing.T) {
	opts := preflightOptions(t, "git", "tmux", "rg", "claude")
	opts.PortAvailable = func(string, int) bool { return false }
	opts.Health = func(string) (int, []byte, error) { return 404, []byte("nope"), nil }
	cfg := DefaultConfig(opts.UserHome)
	report := RunPreflight(context.Background(), opts, cfg)
	check, _ := findCheck(report, "port")
	if check.Status != StatusFail {
		t.Fatalf("port = %+v", check)
	}
	if report.ExitCode() != 1 {
		t.Fatalf("exit = %d", report.ExitCode())
	}
}

func TestPreflightTailscaleDNS(t *testing.T) {
	opts := preflightOptions(t, "git", "tmux", "rg", "claude")
	makeExecutable(t, filepath.Join(opts.PathEnv, "tailscale"))
	tailscale := filepath.Join(opts.PathEnv, "tailscale")
	opts.Run = fakeRunner(map[string]CmdResult{
		tailscale + " status --json": {Stdout: `{"Self":{"DNSName":"box.tailnet.ts.net."}}`},
	})
	cfg := DefaultConfig(opts.UserHome)
	report := RunPreflight(context.Background(), opts, cfg)
	check, _ := findCheck(report, "tool:tailscale")
	if check.Status != StatusPass || report.TailnetHost != "box.tailnet.ts.net" {
		t.Fatalf("tailscale = %+v host=%q", check, report.TailnetHost)
	}
}

func TestPreflightLingerWarning(t *testing.T) {
	opts := preflightOptions(t, "git", "tmux", "rg", "claude")
	opts.Run = fakeRunner(map[string]CmdResult{
		"loginctl show-user tester -p Linger": {Stdout: "Linger=no\n"},
	})
	cfg := DefaultConfig(opts.UserHome)
	report := RunPreflight(context.Background(), opts, cfg)
	check, _ := findCheck(report, "linger")
	if check.Status != StatusWarn || !strings.Contains(check.Hint, "enable-linger") {
		t.Fatalf("linger = %+v", check)
	}
}

func TestPreflightAgentFallbackPath(t *testing.T) {
	opts := testOptions(t)
	makeExecutable(t, filepath.Join(opts.UserHome, ".opencode", "bin", "opencode"))
	opts.PathEnv = filepath.Join(opts.UserHome, "bin")
	cfg := DefaultConfig(opts.UserHome)
	report := RunPreflight(context.Background(), opts, cfg)
	check, _ := findCheck(report, "agent:opencode")
	if check.Status != StatusPass {
		t.Fatalf("opencode fallback = %+v", check)
	}
}
