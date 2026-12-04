package setup

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// CheckStatus is a preflight outcome.
type CheckStatus string

const (
	StatusPass CheckStatus = "pass"
	StatusWarn CheckStatus = "warn"
	StatusFail CheckStatus = "fail"
)

// Check is one preflight row.
type Check struct {
	Name     string      `json:"name"`
	Status   CheckStatus `json:"status"`
	Detail   string      `json:"detail,omitempty"`
	Hint     string      `json:"hint,omitempty"`
	Required bool        `json:"required"`
}

// Preflight is the full read-only audit.
type Preflight struct {
	Checks        []Check `json:"checks"`
	ExistingJaxOS bool    `json:"existingJaxOS"`
	TailnetHost   string  `json:"tailnetHost,omitempty"`
}

// RequiredFailures returns every required check that did not pass.
func (p Preflight) RequiredFailures() []Check {
	failures := []Check{}
	for _, check := range p.Checks {
		if check.Required && check.Status == StatusFail {
			failures = append(failures, check)
		}
	}
	return failures
}

// HardPrereqFailures returns failed required host prerequisites (OS and CLI
// tools), excluding the non-overridable port-conflict check.
func (p Preflight) HardPrereqFailures() []Check {
	failures := []Check{}
	for _, check := range p.Checks {
		if check.Required && check.Status == StatusFail && check.Name != "port" {
			failures = append(failures, check)
		}
	}
	return failures
}

// PortFailure returns the failed port-conflict check, if any.
func (p Preflight) PortFailure() (Check, bool) {
	for _, check := range p.Checks {
		if check.Name == "port" && check.Status == StatusFail {
			return check, true
		}
	}
	return Check{}, false
}

// ExitCode is 0 iff every required check passed.
func (p Preflight) ExitCode() int {
	if len(p.RequiredFailures()) > 0 {
		return 1
	}
	return 0
}

// ResolveTool finds a CLI on PathEnv, including the opencode/agy installer
// fallbacks.
func ResolveTool(name, pathEnv, userHome string) string {
	for _, dir := range filepath.SplitList(pathEnv) {
		if dir == "" {
			continue
		}
		candidate := filepath.Join(dir, name)
		if executable(candidate) {
			return candidate
		}
	}
	switch name {
	case "opencode":
		candidate := filepath.Join(userHome, ".opencode", "bin", "opencode")
		if executable(candidate) {
			return candidate
		}
	case "agy":
		candidate := filepath.Join(userHome, ".local", "bin", "agy")
		if executable(candidate) {
			return candidate
		}
	}
	return ""
}

func executable(path string) bool {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return false
	}
	return info.Mode().Perm()&0o111 != 0
}

func runner(opts Options) CmdRunner {
	if opts.Run != nil {
		return opts.Run
	}
	return execRunner
}

func firstLine(text string) string {
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line != "" {
			return line
		}
	}
	return ""
}

// RunPreflight executes every read-only check with injected probes.
func RunPreflight(ctx context.Context, opts Options, cfg Config) Preflight {
	result := Preflight{}
	add := func(name string, status CheckStatus, required bool, detail, hint string) {
		result.Checks = append(result.Checks, Check{Name: name, Status: status, Required: required, Detail: detail, Hint: hint})
	}
	run := runner(opts)

	if runtime.GOOS == "linux" {
		add("os", StatusPass, true, "linux", "")
	} else {
		add("os", StatusFail, true, runtime.GOOS, "jaxos setup supports Linux only")
	}

	systemd := run(ctx, "systemctl", "--user", "is-system-running")
	systemdState := strings.TrimSpace(systemd.Stdout)
	if systemdState == "" {
		systemdState = strings.TrimSpace(systemd.Stderr)
	}
	if systemdState == "running" || systemdState == "degraded" || systemd.Err == nil {
		add("systemd-user", StatusPass, false, systemdState, "")
	} else {
		add("systemd-user", StatusWarn, false, firstLine(systemdState), "systemd --user is not reachable; the service unit cannot be enabled")
	}

	if opts.UserName != "" {
		linger := run(ctx, "loginctl", "show-user", opts.UserName, "-p", "Linger")
		if strings.Contains(linger.Stdout, "Linger=yes") {
			add("linger", StatusPass, false, "Linger=yes", "")
		} else {
			add("linger", StatusWarn, false, "Linger=no", "run loginctl enable-linger "+opts.UserName+" so the cockpit survives SSH logout")
		}
	}

	for _, name := range []string{"git", "tmux", "rg"} {
		path := ResolveTool(name, opts.PathEnv, opts.UserHome)
		if path == "" {
			add("cli:"+name, StatusFail, true, "missing", "install "+name)
			continue
		}
		version := run(ctx, path, "--version")
		add("cli:"+name, StatusPass, true, firstLine(version.Stdout), "")
	}

	probe := opts.PortAvailable
	if probe == nil {
		probe = portAvailable
	}
	health := opts.Health
	if health == nil {
		health = httpHealth
	}
	url := fmt.Sprintf("http://127.0.0.1:%d/api/health", cfg.Port)
	if probe("127.0.0.1", cfg.Port) {
		add("port", StatusPass, true, fmt.Sprintf("127.0.0.1:%d available", cfg.Port), "")
	} else if status, body, err := health(url); err == nil && status == 200 && healthEnvelope(body) {
		result.ExistingJaxOS = true
		add("port", StatusPass, true, fmt.Sprintf("127.0.0.1:%d existing Jax OS instance", cfg.Port), "")
	} else {
		add("port", StatusFail, true, fmt.Sprintf("127.0.0.1:%d in use", cfg.Port), "stop the process using the port or choose another --port")
	}

	for _, name := range AgentNames {
		path := ResolveTool(name, opts.PathEnv, opts.UserHome)
		if path == "" {
			add("agent:"+name, StatusWarn, false, "not installed", "install "+name+" or leave it off in settings")
			continue
		}
		version := run(ctx, path, "--version")
		add("agent:"+name, StatusPass, false, firstLine(version.Stdout), "")
	}
	if len(DetectAgents(opts)) == 0 {
		add("agents:any", StatusWarn, false, "none detected", "install at least one coding agent")
	} else {
		add("agents:any", StatusPass, false, strings.Join(DetectAgents(opts), ", "), "")
	}
	hasReviewer := ResolveTool("claude", opts.PathEnv, opts.UserHome) != "" || ResolveTool("codex", opts.PathEnv, opts.UserHome) != ""
	if hasReviewer {
		add("agents:reviewer", StatusPass, false, "", "")
	} else {
		add("agents:reviewer", StatusWarn, false, "neither claude nor codex", "reviews need Claude Code or Codex")
	}

	if path := ResolveTool("gh", opts.PathEnv, opts.UserHome); path == "" {
		add("tool:gh", StatusWarn, false, "not installed (optional)", "")
	} else if auth := run(ctx, path, "auth", "status"); auth.Err == nil {
		add("tool:gh", StatusPass, false, "authenticated", "")
	} else {
		add("tool:gh", StatusWarn, false, "installed, not authenticated", "run gh auth login")
	}

	if path := ResolveTool("tailscale", opts.PathEnv, opts.UserHome); path == "" {
		add("tool:tailscale", StatusWarn, false, "not installed (optional)", "")
	} else {
		status := run(ctx, path, "status", "--json")
		if host := tailnetHost(status.Stdout); host != "" {
			result.TailnetHost = host
			add("tool:tailscale", StatusPass, false, host, "")
		} else {
			add("tool:tailscale", StatusWarn, false, "installed, not connected", "run tailscale up")
		}
	}

	if path := ResolveTool("ttyd", opts.PathEnv, opts.UserHome); path == "" {
		add("tool:ttyd", StatusWarn, false, "not installed (optional)", "")
	} else {
		add("tool:ttyd", StatusPass, false, path, "")
	}

	existing := []string{}
	for _, name := range []string{"settings.json", ".env", "jaxos.db", "agent-settings.json"} {
		if _, err := os.Lstat(filepath.Join(opts.JaxosHome, name)); err == nil {
			existing = append(existing, name)
		}
	}
	if len(existing) == 0 {
		add("existing-install", StatusPass, false, "fresh install", "")
	} else {
		add("existing-install", StatusPass, false, "existing: "+strings.Join(existing, ", "), "")
	}

	active := []string{}
	for _, timer := range []string{"jaxos-metrics.timer", "jaxos-usage.timer", "jaxos-workflow-poll.timer"} {
		state := run(ctx, "systemctl", "--user", "is-active", timer)
		if strings.TrimSpace(state.Stdout) == "active" {
			active = append(active, timer)
		}
	}
	if len(active) == 0 {
		add("legacy-timers", StatusPass, false, "none active", "")
	} else {
		add("legacy-timers", StatusWarn, false, strings.Join(active, ", "), "setup disables these legacy timers")
	}
	return result
}

func healthEnvelope(body []byte) bool {
	var envelope struct {
		OK   bool            `json:"ok"`
		Data json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal(body, &envelope); err != nil {
		return false
	}
	data := strings.TrimSpace(string(envelope.Data))
	return envelope.OK && strings.HasPrefix(data, "{")
}

func tailnetHost(raw string) string {
	var status struct {
		Self struct {
			DNSName string `json:"DNSName"`
		} `json:"Self"`
		MagicDNSSuffix string `json:"MagicDNSSuffix"`
	}
	if err := json.Unmarshal([]byte(raw), &status); err != nil {
		return ""
	}
	host := strings.TrimSuffix(status.Self.DNSName, ".")
	if host != "" && strings.Contains(host, ".") {
		return host
	}
	suffix := strings.TrimSuffix(status.MagicDNSSuffix, ".")
	if suffix != "" {
		if name, err := os.Hostname(); err == nil && name != "" {
			return name + "." + suffix
		}
	}
	return ""
}
