package setup

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeJSON(t *testing.T, path string, value any) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
}

func readJSONFile(t *testing.T, path string) map[string]any {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var value map[string]any
	if err := json.Unmarshal(raw, &value); err != nil {
		t.Fatal(err)
	}
	return value
}

func commandsIn(value any) []string {
	commands := []string{}
	switch typed := value.(type) {
	case map[string]any:
		for key, inner := range typed {
			if key == "command" {
				if text, ok := inner.(string); ok {
					commands = append(commands, text)
					continue
				}
			}
			commands = append(commands, commandsIn(inner)...)
		}
	case []any:
		for _, inner := range typed {
			commands = append(commands, commandsIn(inner)...)
		}
	}
	return commands
}

func hasMode(commands []string, mode string) bool {
	for _, command := range commands {
		if lastField(command) == mode {
			return true
		}
	}
	return false
}

func TestInstallHooksClaudePreservesUserContent(t *testing.T) {
	opts := testOptions(t)
	opts.PathEnv = filepath.Join(opts.UserHome, "empty-bin")
	makeExecutable(t, filepath.Join(opts.UserHome, "jaxos"))
	settingsPath := filepath.Join(opts.UserHome, ".claude", "settings.json")
	writeJSON(t, settingsPath, map[string]any{
		"model":       "opus",
		"permissions": map[string]any{"allow": []any{"Bash"}},
		"hooks": map[string]any{
			"Stop": []any{
				map[string]any{"hooks": []any{
					map[string]any{"type": "command", "command": "my-own-hook stop"},
				}},
			},
		},
	})
	cfg := DefaultConfig(opts.UserHome)
	plan := &Plan{}
	if err := InstallHooks(plan, opts, cfg); err != nil {
		t.Fatal(err)
	}
	settings := readJSONFile(t, settingsPath)
	if settings["model"] != "opus" {
		t.Fatalf("unrelated top-level key lost: %v", settings)
	}
	if settings["permissions"] == nil {
		t.Fatal("permissions key lost")
	}
	commands := commandsIn(settings)
	expect := []string{"claude-pretool", "claude-posttool", "claude-callback", "claude-toolused", "claude-notification", "claude-stop", "claude-userprompt", "claude-subagentstart", "claude-subagentstop"}
	for _, mode := range expect {
		if !hasMode(commands, mode) {
			t.Fatalf("missing %s in %v", mode, commands)
		}
	}
	foundUser := false
	for _, command := range commands {
		if command == "my-own-hook stop" {
			foundUser = true
		}
	}
	if !foundUser {
		t.Fatalf("user hook lost: %v", commands)
	}
	backups, _ := filepath.Glob(settingsPath + ".bak-*")
	if len(backups) != 1 {
		t.Fatalf("expected one backup, found %v", backups)
	}
}

func TestInstallHooksMigratesLegacyPythonCommands(t *testing.T) {
	opts := testOptions(t)
	opts.PathEnv = filepath.Join(opts.UserHome, "empty-bin")
	makeExecutable(t, filepath.Join(opts.UserHome, "jaxos"))
	settingsPath := filepath.Join(opts.UserHome, ".claude", "settings.json")
	writeJSON(t, settingsPath, map[string]any{
		"hooks": map[string]any{
			"PreToolUse": []any{
				map[string]any{"matcher": "AskUserQuestion", "hooks": []any{
					map[string]any{"type": "command", "command": "python3 /old/scripts/jaxflow_hook.py claude-pretool"},
				}},
			},
		},
	})
	cfg := DefaultConfig(opts.UserHome)
	if err := InstallHooks(&Plan{}, opts, cfg); err != nil {
		t.Fatal(err)
	}
	commands := commandsIn(readJSONFile(t, settingsPath))
	for _, command := range commands {
		if strings.Contains(command, "jaxflow_hook.py") {
			t.Fatalf("legacy command survived: %s", command)
		}
	}
	count := 0
	for _, command := range commands {
		if lastField(command) == "claude-pretool" {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("claude-pretool count = %d, commands = %v", count, commands)
	}
	want := filepath.Join(opts.UserHome, ".local", "bin", "jaxflow-hook") + " claude-pretool"
	found := false
	for _, command := range commands {
		if command == want {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected migrated command %q in %v", want, commands)
	}
}

func TestInstallHooksSecondRunIsNoOp(t *testing.T) {
	opts := testOptions(t)
	opts.PathEnv = filepath.Join(opts.UserHome, "empty-bin")
	makeExecutable(t, filepath.Join(opts.UserHome, "jaxos"))
	cfg := DefaultConfig(opts.UserHome)
	settingsPath := filepath.Join(opts.UserHome, ".claude", "settings.json")
	writeJSON(t, settingsPath, map[string]any{"hooks": map[string]any{}})
	if err := InstallHooks(&Plan{}, opts, cfg); err != nil {
		t.Fatal(err)
	}
	before, _ := os.ReadFile(settingsPath)
	backupsBefore, _ := filepath.Glob(settingsPath + ".bak-*")
	plan := &Plan{}
	if err := InstallHooks(plan, opts, cfg); err != nil {
		t.Fatal(err)
	}
	after, _ := os.ReadFile(settingsPath)
	if string(before) != string(after) {
		t.Fatal("second run rewrote the hook file")
	}
	backupsAfter, _ := filepath.Glob(settingsPath + ".bak-*")
	if len(backupsAfter) != len(backupsBefore) {
		t.Fatalf("second run created a backup: %v", backupsAfter)
	}
	for _, action := range plan.Actions {
		if action.Kind == "hooks" && !strings.Contains(action.Detail, "keep") {
			t.Fatalf("second run wrote hooks: %+v", action)
		}
	}
}

func TestHookPrefixSelection(t *testing.T) {
	opts := testOptions(t)
	binDir := filepath.Join(opts.UserHome, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	opts.PathEnv = binDir
	jaxos := filepath.Join(opts.UserHome, "jaxos")
	cfg := DefaultConfig(opts.UserHome)
	cfg.InstallShims = true

	prefix, err := hookPrefix(opts, cfg, jaxos)
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(opts.UserHome, ".local", "bin", "jaxflow-hook"); prefix != want {
		t.Fatalf("shim prefix = %q, want %q", prefix, want)
	}

	cfg.InstallShims = false
	prefix, err = hookPrefix(opts, cfg, jaxos)
	if err != nil {
		t.Fatal(err)
	}
	if want := jaxos + " hook"; prefix != want {
		t.Fatalf("native prefix = %q, want %q", prefix, want)
	}

	makeExecutable(t, filepath.Join(binDir, "jaxflow-hook"))
	prefix, err = hookPrefix(opts, cfg, jaxos)
	if err != nil {
		t.Fatal(err)
	}
	if prefix != "jaxflow-hook" {
		t.Fatalf("PATH prefix = %q", prefix)
	}

	if err := os.Remove(filepath.Join(binDir, "jaxflow-hook")); err != nil {
		t.Fatal(err)
	}
	cfg.InstallShims = true
	opts.PathEnv = string(filepath.ListSeparator) + filepath.Join(opts.UserHome, ".local", "bin")
	prefix, err = hookPrefix(opts, cfg, jaxos)
	if err != nil {
		t.Fatal(err)
	}
	if prefix != "jaxflow-hook" {
		t.Fatalf("shim-dir-on-PATH prefix = %q", prefix)
	}
}

func TestInstallHooksRefusesSymlinkedParent(t *testing.T) {
	opts := testOptions(t)
	external := t.TempDir()
	if err := os.MkdirAll(opts.UserHome, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(external, filepath.Join(opts.UserHome, ".claude")); err != nil {
		t.Fatal(err)
	}
	cfg := DefaultConfig(opts.UserHome)
	if err := InstallHooks(&Plan{}, opts, cfg); err == nil {
		t.Fatal("expected symlinked parent refusal")
	}
	entries, _ := os.ReadDir(external)
	if len(entries) != 0 {
		t.Fatalf("wrote through symlink: %v", entries)
	}
}

func TestInstallHooksRefusesSymlinkedFile(t *testing.T) {
	opts := testOptions(t)
	external := filepath.Join(t.TempDir(), "settings.json")
	if err := os.WriteFile(external, []byte(`{"untouched":true}`), 0o600); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(opts.UserHome, ".claude", "settings.json")
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(external, target); err != nil {
		t.Fatal(err)
	}
	cfg := DefaultConfig(opts.UserHome)
	if err := InstallHooks(&Plan{}, opts, cfg); err == nil {
		t.Fatal("expected symlinked hook file refusal")
	}
	raw, _ := os.ReadFile(external)
	if string(raw) != `{"untouched":true}` {
		t.Fatalf("external changed: %s", raw)
	}
}

func TestInstallHooksAgyPreservesSiblingGroups(t *testing.T) {
	opts := testOptions(t)
	opts.PathEnv = filepath.Join(opts.UserHome, "empty-bin")
	makeExecutable(t, filepath.Join(opts.UserHome, "jaxos"))
	agyPath := filepath.Join(opts.UserHome, ".gemini", "config", "hooks.json")
	writeJSON(t, agyPath, map[string]any{
		"ai-memory": map[string]any{"Stop": []any{map[string]any{"command": "ai-memory stop"}}},
		"jaxflow":   map[string]any{"Stop": []any{map[string]any{"command": "custom-stop"}}},
	})
	cfg := DefaultConfig(opts.UserHome)
	if err := InstallHooks(&Plan{}, opts, cfg); err != nil {
		t.Fatal(err)
	}
	data := readJSONFile(t, agyPath)
	sibling, ok := data["ai-memory"].(map[string]any)
	if !ok || len(commandsIn(sibling)) != 1 {
		t.Fatalf("ai-memory group lost: %v", data["ai-memory"])
	}
	commands := commandsIn(data["jaxflow"])
	if !hasMode(commands, "custom-stop") {
		t.Fatalf("custom jaxflow hook lost: %v", commands)
	}
	for _, mode := range []string{"agy-userprompt", "agy-pretool", "agy-posttool", "agy-toolused", "agy-stop"} {
		if !hasMode(commands, mode) {
			t.Fatalf("missing %s in %v", mode, commands)
		}
	}
}

func TestHookCommandsRejectShellMetacharacters(t *testing.T) {
	operators := []string{";", "&", "|", "<", ">", "$"}
	for _, op := range operators {
		// Native binary command: <jaxos-bin> hook
		opts := testOptions(t)
		opts.PathEnv = filepath.Join(opts.UserHome, "empty-bin")
		badBin := filepath.Join(opts.UserHome, "a"+op+"id", "jaxos")
		opts.Executable = func() (string, error) { return badBin, nil }
		cfg := DefaultConfig(opts.UserHome)
		cfg.InstallShims = false

		if _, err := hookPrefix(opts, cfg, badBin); err == nil {
			t.Fatalf("native hookPrefix accepted operator %q in %q", op, badBin)
		}
		if err := InstallHooks(&Plan{}, opts, cfg); err == nil {
			t.Fatalf("native InstallHooks accepted operator %q in %q", op, badBin)
		}

		// Absolute shim command: <userHome>/.local/bin/jaxflow-hook
		badHome := filepath.Join(t.TempDir(), "home"+op+"id")
		shimOpts := testOptions(t)
		shimOpts.UserHome = badHome
		shimOpts.JaxosHome = filepath.Join(badHome, ".jax-os")
		shimOpts.PathEnv = filepath.Join(t.TempDir(), "empty-bin")
		shimCfg := DefaultConfig(badHome)
		shimCfg.InstallShims = true

		if _, err := hookPrefix(shimOpts, shimCfg, "/usr/local/bin/jaxos"); err == nil {
			t.Fatalf("absolute-shim hookPrefix accepted operator %q in %q", op, badHome)
		}
		if err := InstallHooks(&Plan{}, shimOpts, shimCfg); err == nil {
			t.Fatalf("absolute-shim InstallHooks accepted operator %q in %q", op, badHome)
		}
	}
}

func TestJaxflowHookModeMatching(t *testing.T) {
	cases := []struct {
		command string
		prefix  string
		want    string
		ok      bool
	}{
		{"jaxflow-hook claude-stop", "jaxflow-hook", "claude-stop", true},
		{"/home/rafa/.local/bin/jaxflow-hook codex-stop", "jaxflow-hook", "codex-stop", true},
		{"jaxos hook agy-stop", "jaxflow-hook", "agy-stop", true},
		{"/usr/local/bin/jaxos hook claude-pretool", "jaxflow-hook", "claude-pretool", true},
		{"/opt/jaxos-v1 hook claude-stop", "/opt/jaxos-v1 hook", "claude-stop", true},
		{"python3 /old/scripts/jaxflow_hook.py claude-pretool", "jaxflow-hook", "claude-pretool", true},
		{"scripts/jaxflow_hook.py agy-pretool", "jaxflow-hook", "agy-pretool", true},
		{"my-own-hook stop", "/opt/jaxos-v1 hook", "", false},
		{"echo jaxflow", "/opt/jaxos-v1 hook", "", false},
		{"/usr/bin/other hook claude-stop", "/opt/jaxos-v1 hook", "", false},
	}
	for _, tc := range cases {
		got, ok := jaxflowHookMode(tc.command, tc.prefix)
		if ok != tc.ok || got != tc.want {
			t.Fatalf("jaxflowHookMode(%q, %q) = (%q, %v), want (%q, %v)", tc.command, tc.prefix, got, ok, tc.want, tc.ok)
		}
	}
}

func TestInstallHooksSecondRunWithoutShimsIsIdempotent(t *testing.T) {
	for _, binName := range []string{"jaxos", "jaxos-v1"} {
		t.Run(binName, func(t *testing.T) {
			opts := testOptions(t)
			opts.PathEnv = filepath.Join(opts.UserHome, "empty-bin")
			jaxosBin := filepath.Join(opts.UserHome, binName)
			makeExecutable(t, jaxosBin)
			opts.Executable = func() (string, error) { return jaxosBin, nil }
			cfg := DefaultConfig(opts.UserHome)
			cfg.InstallHooks = true
			cfg.InstallShims = false

			if err := InstallHooks(&Plan{}, opts, cfg); err != nil {
				t.Fatal(err)
			}

			targets := hookFiles(opts)
			beforeBytes := map[string][]byte{}
			beforeBackups := map[string]int{}
			for _, target := range targets {
				raw, err := os.ReadFile(target.path)
				if err != nil {
					t.Fatalf("missing hook file %s after first run: %v", target.path, err)
				}
				if !strings.Contains(string(raw), jaxosBin+" hook ") {
					t.Fatalf("%s did not use native hook command:\n%s", target.path, raw)
				}
				beforeBytes[target.path] = raw
				matches, _ := filepath.Glob(target.path + ".bak-*")
				beforeBackups[target.path] = len(matches)
			}

			second := &Plan{}
			if err := InstallHooks(second, opts, cfg); err != nil {
				t.Fatal(err)
			}

			for _, target := range targets {
				after, err := os.ReadFile(target.path)
				if err != nil {
					t.Fatal(err)
				}
				if string(after) != string(beforeBytes[target.path]) {
					t.Fatalf("second run without shims modified %s:\nbefore:\n%s\nafter:\n%s", target.path, beforeBytes[target.path], after)
				}
				matches, _ := filepath.Glob(target.path + ".bak-*")
				if len(matches) != beforeBackups[target.path] {
					t.Fatalf("second run created extra backups for %s: %v", target.path, matches)
				}
			}
			for _, action := range second.Actions {
				if action.Kind == "hooks" && !strings.Contains(action.Detail, "keep") {
					t.Fatalf("second run expected keep, got %+v", action)
				}
			}
		})
	}
}
