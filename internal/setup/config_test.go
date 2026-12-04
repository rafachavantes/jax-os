package setup

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func testOptions(t *testing.T) Options {
	t.Helper()
	home := t.TempDir()
	return Options{
		UserHome:      home,
		JaxosHome:     filepath.Join(home, ".jax-os"),
		PathEnv:       filepath.Join(home, "bin"),
		UserName:      "tester",
		LookupEnv:     func(string) (string, bool) { return "", false },
		Executable:    func() (string, error) { return filepath.Join(home, "jaxos"), nil },
		Run:           fakeRunner(nil),
		PortAvailable: func(string, int) bool { return true },
		Health:        func(string) (int, []byte, error) { return 0, nil, os.ErrNotExist },
		Now:           fixedNow,
		IsTTY:         false,
	}
}

func fakeRunner(overrides map[string]CmdResult) CmdRunner {
	return func(_ context.Context, name string, args ...string) CmdResult {
		key := strings.Join(append([]string{name}, args...), " ")
		if result, ok := overrides[key]; ok {
			return result
		}
		switch {
		case len(args) > 0 && args[len(args)-1] == "--version":
			return CmdResult{Stdout: "v1.0\n"}
		case name == "systemctl" && len(args) > 0 && args[0] == "is-system-running":
			return CmdResult{Stdout: "running\n"}
		case name == "systemctl":
			return CmdResult{Stdout: "inactive\n"}
		case name == "loginctl":
			return CmdResult{Stdout: "Linger=yes\n"}
		}
		return CmdResult{}
	}
}

func makeExecutable(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
}

func TestDecodeConfigRejectsUnknownFields(t *testing.T) {
	opts := testOptions(t)
	_, err := DecodeConfig([]byte(`{"ownerName":"rafa","bogus":true}`), opts)
	if err == nil || !strings.Contains(err.Error(), "bogus") {
		t.Fatalf("expected unknown field error, got %v", err)
	}
}

func TestDecodeConfigRejectsInvalidAgentSettingsWithZeroWrites(t *testing.T) {
	opts := testOptions(t)
	_, err := DecodeConfig([]byte(`{"agentSettings":{"schema_version":1}}`), opts)
	if err == nil {
		t.Fatal("expected invalid agentSettings error")
	}
	entries, readErr := os.ReadDir(opts.UserHome)
	if readErr != nil {
		t.Fatal(readErr)
	}
	if len(entries) != 0 {
		t.Fatalf("validation wrote files: %v", entries)
	}
}

func TestDecodeConfigAcceptsValidAgentSettings(t *testing.T) {
	opts := testOptions(t)
	opts.UserHome = t.TempDir()
	valid := `{
		"schema_version": 1,
		"revision": "0123456789abcdef0123456789abcdef",
		"reviewers": {
			"claude": {"model": "claude-sonnet-5", "effort": "high"},
			"codex": {"model": "gpt-5.6-luna", "effort": "high"}
		},
		"builders": {
			"default": {"connection": "openrouter", "model": "deepseek-v4", "effort": "high", "credential": {"kind": "native"}, "routing": {"sort": "price", "allow_fallbacks": true}},
			"fallback": {"connection": "openrouter", "model": "deepseek-v4", "effort": null, "credential": {"kind": "native"}, "routing": {"sort": "price", "allow_fallbacks": true}}
		},
		"source_revisions": {"opencode.json": "absent", "opencode.jsonc": "absent"}
	}`
	raw, err := json.Marshal(map[string]any{"agentSettings": json.RawMessage(valid)})
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := DecodeConfig(raw, opts)
	if err != nil {
		t.Fatalf("valid agentSettings rejected: %v", err)
	}
	if cfg.AgentSettings == nil {
		t.Fatal("agentSettings not retained")
	}
}

func TestConfigValidationNeverLeaksSecretValues(t *testing.T) {
	opts := testOptions(t)
	raw := []byte(`{"secrets":{"LINEAR_API_KEY":"lin_supersecret_value\n"}}`)
	_, err := DecodeConfig(raw, opts)
	if err == nil {
		t.Fatal("expected newline refusal")
	}
	if strings.Contains(err.Error(), "lin_supersecret_value") {
		t.Fatalf("error leaked the secret value: %v", err)
	}
	if !strings.Contains(err.Error(), "LINEAR_API_KEY") {
		t.Fatalf("error should name the key: %v", err)
	}
}

func TestConfigRejectsUnknownSecretKey(t *testing.T) {
	opts := testOptions(t)
	_, err := DecodeConfig([]byte(`{"secrets":{"RANDOM_KEY":"value"}}`), opts)
	if err == nil || !strings.Contains(err.Error(), "RANDOM_KEY") {
		t.Fatalf("expected unknown key refusal, got %v", err)
	}
	if strings.Contains(err.Error(), "value") {
		t.Fatalf("error leaked value: %v", err)
	}
}

func TestConfigNormalizeDetectsAgentsAndVault(t *testing.T) {
	opts := testOptions(t)
	makeExecutable(t, filepath.Join(opts.UserHome, ".opencode", "bin", "opencode"))
	cfg := DefaultConfig(opts.UserHome)
	cfg.VaultPath = "~/obsidian-vault"
	if err := cfg.Normalize(opts); err != nil {
		t.Fatal(err)
	}
	if !containsValue(cfg.Agents, "opencode") {
		t.Fatalf("fallback agent not detected: %v", cfg.Agents)
	}
	if cfg.VaultPath != filepath.Join(opts.UserHome, "obsidian-vault") {
		t.Fatalf("vault path not expanded: %s", cfg.VaultPath)
	}
	if !containsValue(cfg.Integrations, "vault") {
		t.Fatal("vault integration not enabled")
	}
}

func TestConfigRejectsOutOfRangePort(t *testing.T) {
	opts := testOptions(t)
	if _, err := DecodeConfig([]byte(`{"port":70000}`), opts); err == nil {
		t.Fatal("expected port refusal")
	}
	if _, err := DecodeConfig([]byte(`{"port":0}`), opts); err == nil {
		t.Fatal("expected port 0 refusal")
	}
}

func TestPlanLinesCarryNoSecretValues(t *testing.T) {
	plan := &Plan{}
	plan.Add("env", "/home/x/.env", "LINEAR_API_KEY add")
	for _, line := range plan.Lines() {
		if strings.Contains(line, "supersecret") {
			t.Fatalf("plan leaked a value: %s", line)
		}
	}
}
