package setup

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	workflowskills "github.com/rafachavantes/jax-os/workflow/skills"
)

func applyOptions(t *testing.T) Options {
	t.Helper()
	opts := testOptions(t)
	bin := filepath.Join(opts.UserHome, "bin")
	for _, name := range []string{"git", "tmux", "rg", "claude"} {
		makeExecutable(t, filepath.Join(bin, name))
	}
	opts.PathEnv = bin
	makeExecutable(t, filepath.Join(opts.UserHome, "jaxos"))
	return opts
}

type recorder struct {
	inner CmdRunner
	calls []string
}

func (r *recorder) run(ctx context.Context, name string, args ...string) CmdResult {
	r.calls = append(r.calls, strings.Join(append([]string{name}, args...), " "))
	return r.inner(ctx, name, args...)
}

func TestApplyEndToEnd(t *testing.T) {
	opts := applyOptions(t)
	rec := &recorder{inner: fakeRunner(map[string]CmdResult{
		"systemctl --user is-active jaxos-metrics.timer": {Stdout: "active\n"},
	})}
	opts.Run = rec.run
	cfg := DefaultConfig(opts.UserHome)
	cfg.OwnerName = "Rafa"
	cfg.Agents = []string{"claude"}
	cfg.Integrations = []string{"linear"}
	cfg.Secrets = map[string]string{
		"LINEAR_API_KEY": "new-linear-value",
		"TYPESAFE_API":   "ts-key-12345678",
	}
	if err := os.MkdirAll(opts.JaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	envPath := filepath.Join(opts.JaxosHome, ".env")
	if err := os.WriteFile(envPath, []byte("UNRELATED=keep\nLINEAR_API_KEY=\"old\"\nLINEAR_API_KEY=\"dup\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	plan := &Plan{}
	if err := Apply(context.Background(), plan, opts, cfg); err != nil {
		t.Fatal(err)
	}

	envInfo, _ := os.Stat(envPath)
	if envInfo.Mode().Perm() != 0o600 {
		t.Fatalf(".env mode = %o", envInfo.Mode().Perm())
	}
	envText, _ := os.ReadFile(envPath)
	if !strings.Contains(string(envText), "UNRELATED=keep") {
		t.Fatalf("unrelated env key lost: %s", envText)
	}
	if got, _ := core.ParseEnvValue(string(envText), "LINEAR_API_KEY"); got != "new-linear-value" {
		t.Fatalf("LINEAR_API_KEY = %q", got)
	}
	if got, _ := core.ParseEnvValue(string(envText), "TYPESAFE_API"); got != "ts-key-12345678" {
		t.Fatalf("TYPESAFE_API = %q", got)
	}
	if count := strings.Count(string(envText), "LINEAR_API_KEY="); count != 1 {
		t.Fatalf("duplicate LINEAR_API_KEY lines: %d", count)
	}

	settingsPath := filepath.Join(opts.JaxosHome, "settings.json")
	settingsInfo, _ := os.Stat(settingsPath)
	if settingsInfo.Mode().Perm() != 0o600 {
		t.Fatalf("settings mode = %o", settingsInfo.Mode().Perm())
	}
	settings, err := core.ReadGeneralSettings(opts.JaxosHome, opts.UserHome)
	if err != nil {
		t.Fatal(err)
	}
	if settings.OwnerName != "Rafa" || !settings.Integrations.Linear || !settings.Integrations.Agents.Claude {
		t.Fatalf("settings = %+v", settings)
	}

	database, err := sql.Open("sqlite", filepath.Join(opts.JaxosHome, "jaxos.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = database.Close() }()
	var version int
	if err := database.QueryRow("PRAGMA user_version").Scan(&version); err != nil {
		t.Fatal(err)
	}
	if version != db.SchemaVersion {
		t.Fatalf("user_version = %d", version)
	}

	for _, root := range skillRoots {
		for _, name := range skillNames {
			dest := filepath.Join(opts.UserHome, root, name, "SKILL.md")
			want, _ := workflowskills.FS.ReadFile(name + "/SKILL.md")
			got, err := os.ReadFile(dest)
			if err != nil || string(got) != string(want) {
				t.Fatalf("skill %s: %v", dest, err)
			}
		}
	}

	jaxos := filepath.Join(opts.UserHome, "jaxos")
	for _, name := range shimNames {
		link := filepath.Join(opts.UserHome, ".local", "bin", name)
		resolved, err := filepath.EvalSymlinks(link)
		if err != nil || resolved != jaxos {
			t.Fatalf("shim %s -> %q, %v", name, resolved, err)
		}
	}

	claudeSettings := readJSONFile(t, filepath.Join(opts.UserHome, ".claude", "settings.json"))
	if !hasMode(commandsIn(claudeSettings), "claude-stop") {
		t.Fatal("claude hooks not installed")
	}
	unit, err := os.ReadFile(filepath.Join(opts.UserHome, ".config", "systemd", "user", "jaxos.service"))
	if err != nil {
		t.Fatal(err)
	}
	for _, needle := range []string{"--workers", "Environment=\"JAXOS_HOME=" + opts.JaxosHome + "\"", "127.0.0.1"} {
		if !strings.Contains(string(unit), needle) {
			t.Fatalf("unit missing %q:\n%s", needle, unit)
		}
	}
	expectedCalls := []string{
		"systemctl --user disable --now jaxos-metrics.timer",
		"systemctl --user daemon-reload",
		"systemctl --user enable jaxos.service",
		"systemctl --user restart jaxos.service",
	}
	for _, call := range expectedCalls {
		found := false
		for _, recorded := range rec.calls {
			if recorded == call {
				found = true
			}
		}
		if !found {
			t.Fatalf("missing command %q in %v", call, rec.calls)
		}
	}

	envBefore, _ := os.ReadFile(envPath)
	backupsBefore, _ := filepath.Glob(filepath.Join(opts.JaxosHome, "*.bak-*"))
	second := &Plan{}
	if err := Apply(context.Background(), second, opts, cfg); err != nil {
		t.Fatal(err)
	}
	envAfter, _ := os.ReadFile(envPath)
	if string(envBefore) != string(envAfter) {
		t.Fatal("second run rewrote .env")
	}
	backupsAfter, _ := filepath.Glob(filepath.Join(opts.JaxosHome, "*.bak-*"))
	if len(backupsAfter) != len(backupsBefore) {
		t.Fatalf("second run created backups: %v", backupsAfter)
	}
	for _, action := range second.Actions {
		if action.Kind == "skill" || action.Kind == "shim" {
			if !strings.Contains(action.Detail, "keep") {
				t.Fatalf("second run rewrote %s: %+v", action.Kind, action)
			}
		}
	}
}

func TestApplyRefusesEnvInjectionBeforeWrites(t *testing.T) {
	opts := applyOptions(t)
	cfg := DefaultConfig(opts.UserHome)
	secret := "leaky\nvalue"
	cfg.Secrets = map[string]string{"LINEAR_API_KEY": secret}
	err := Apply(context.Background(), &Plan{}, opts, cfg)
	if err == nil {
		t.Fatal("expected injection refusal")
	}
	if strings.Contains(err.Error(), secret) {
		t.Fatalf("error leaked the secret: %v", err)
	}
	if !strings.Contains(err.Error(), "LINEAR_API_KEY") {
		t.Fatalf("error should name the key: %v", err)
	}
	if _, statErr := os.Lstat(opts.JaxosHome); !os.IsNotExist(statErr) {
		t.Fatalf("write happened before validation: %v", statErr)
	}
}

func TestMergeEnvTextRoundTrip(t *testing.T) {
	values := map[string]string{
		"LINEAR_API_KEY":              `hash # inside`,
		"NOTIFICATION_WEBHOOK_URL":    `"quoted"`,
		"NOTIFICATION_WEBHOOK_SECRET": `'single'`,
		"TYPESAFE_API":                `back\slash`,
		"TTYD_RO_URL":                 "  spaced  ",
		"TTYD_RW_URL":                 `a=b&c=d`,
	}
	text, actions, changed, err := mergeEnvText("", values)
	if err != nil || !changed {
		t.Fatalf("merge: %v changed=%v", err, changed)
	}
	if len(actions) != len(values) {
		t.Fatalf("actions = %v", actions)
	}
	for key, want := range values {
		got, ok := core.ParseEnvValue(text, key)
		if !ok || got != want {
			t.Fatalf("%s round-trip = %q (ok=%v), want %q", key, got, ok, want)
		}
	}
}

func TestMergeEnvTextUpdatesFirstAndDropsDuplicates(t *testing.T) {
	existing := "OTHER=keep\nLINEAR_API_KEY=\"old\"\n# comment\nLINEAR_API_KEY=\"dup\"\n"
	text, _, changed, err := mergeEnvText(existing, map[string]string{"LINEAR_API_KEY": "new"})
	if err != nil || !changed {
		t.Fatalf("merge: %v changed=%v", err, changed)
	}
	if strings.Count(text, "LINEAR_API_KEY=") != 1 {
		t.Fatalf("duplicates not dropped: %s", text)
	}
	if !strings.Contains(text, "OTHER=keep") || !strings.Contains(text, "# comment") {
		t.Fatalf("unrelated lines lost: %s", text)
	}
	if got, _ := core.ParseEnvValue(text, "LINEAR_API_KEY"); got != "new" {
		t.Fatalf("value = %q", got)
	}
}

func TestMergeEnvTextNoOp(t *testing.T) {
	existing := "LINEAR_API_KEY=\"same\"\n"
	text, actions, changed, err := mergeEnvText(existing, map[string]string{"LINEAR_API_KEY": "same"})
	if err != nil || changed {
		t.Fatalf("no-op failed: %v changed=%v", err, changed)
	}
	if text != existing {
		t.Fatalf("text changed: %q", text)
	}
	if len(actions) != 1 || actions[0].action != "keep" {
		t.Fatalf("actions = %+v", actions)
	}
}

func TestApplyDryRunTouchesNothing(t *testing.T) {
	opts := applyOptions(t)
	rec := &recorder{inner: fakeRunner(nil)}
	opts.Run = rec.run
	cfg := DefaultConfig(opts.UserHome)
	cfg.Secrets = map[string]string{"LINEAR_API_KEY": "dry-secret-value"}
	plan := &Plan{DryRun: true}
	if err := Apply(context.Background(), plan, opts, cfg); err != nil {
		t.Fatal(err)
	}
	if len(rec.calls) != 0 {
		t.Fatalf("dry-run ran commands: %v", rec.calls)
	}
	if _, err := os.Lstat(opts.JaxosHome); !os.IsNotExist(err) {
		t.Fatalf("dry-run created the home: %v", err)
	}
	for _, line := range plan.Lines() {
		if strings.Contains(line, "dry-secret-value") {
			t.Fatalf("dry-run plan leaked a secret: %s", line)
		}
	}
	if len(plan.Actions) == 0 {
		t.Fatal("dry-run produced no plan")
	}
	joined := strings.Join(plan.Lines(), "\n")
	for _, needle := range []string{
		"jaxos.service",
		"systemctl --user daemon-reload",
		"systemctl --user enable jaxos.service",
		"systemctl --user restart jaxos.service",
		"systemctl --user disable --now jaxos-metrics.timer (if active (legacy))",
		"systemctl --user disable --now jaxos-usage.timer (if active (legacy))",
		"systemctl --user disable --now jaxos-workflow-poll.timer (if active (legacy))",
	} {
		if !strings.Contains(joined, needle) {
			t.Fatalf("dry-run plan missing %q:\n%s", needle, joined)
		}
	}
}

func TestApplyRefusesSymlinkedSkillDir(t *testing.T) {
	opts := applyOptions(t)
	external := t.TempDir()
	if err := os.MkdirAll(filepath.Join(opts.UserHome, ".claude"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(external, filepath.Join(opts.UserHome, ".claude", "skills")); err != nil {
		t.Fatal(err)
	}
	cfg := DefaultConfig(opts.UserHome)
	if err := Apply(context.Background(), &Plan{}, opts, cfg); err == nil {
		t.Fatal("expected symlinked skill dir refusal")
	}
	entries, _ := os.ReadDir(external)
	if len(entries) != 0 {
		t.Fatalf("wrote through symlink: %v", entries)
	}
}

func TestApplyRefusesSymlinkedUserHomeLeavesExternalUnchanged(t *testing.T) {
	external := t.TempDir()
	sentinel := filepath.Join(external, "sentinel.txt")
	if err := os.WriteFile(sentinel, []byte("original"), 0o600); err != nil {
		t.Fatal(err)
	}
	symHome := filepath.Join(t.TempDir(), "home")
	if err := os.Symlink(external, symHome); err != nil {
		t.Fatal(err)
	}

	opts := applyOptions(t)
	opts.UserHome = symHome
	opts.JaxosHome = filepath.Join(symHome, ".jax-os")
	cfg := DefaultConfig(opts.UserHome)

	err := Apply(context.Background(), &Plan{}, opts, cfg)
	if !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("Apply on symlinked userHome = %v, want ErrUnsafePath", err)
	}
	entries, readErr := os.ReadDir(external)
	if readErr != nil {
		t.Fatal(readErr)
	}
	if len(entries) != 1 || entries[0].Name() != "sentinel.txt" {
		t.Fatalf("external directory changed through symlinked userHome: %v", entries)
	}
	raw, _ := os.ReadFile(sentinel)
	if string(raw) != "original" {
		t.Fatalf("sentinel changed: %q", raw)
	}
}

func TestBuildDoctorRendersTailscaleCard(t *testing.T) {
	opts := applyOptions(t)
	opts.Health = func(string) (int, []byte, error) {
		return 200, []byte(`{"ok":true,"data":{}}`), nil
	}
	cfg := DefaultConfig(opts.UserHome)
	card := BuildDoctor(opts, cfg, Preflight{TailnetHost: "box.tailnet.ts.net"})
	if len(card.Lines) == 0 {
		t.Fatal("doctor produced no lines")
	}
	if !strings.Contains(card.ServeCommand, "tailscale serve --bg --https=8443 http://127.0.0.1:3100") {
		t.Fatalf("serve command = %q", card.ServeCommand)
	}
	if card.ConnectURL != "https://box.tailnet.ts.net:8443" {
		t.Fatalf("connect url = %q", card.ConnectURL)
	}
	raw, _ := json.Marshal(card)
	if len(raw) == 0 {
		t.Fatal("card not serializable")
	}
}

func TestSystemdUnitEscapesSpecifiersVariablesAndQuotes(t *testing.T) {
	bin := `/opt/%h/%Q/$HOME/"jax\os"`
	home := `/srv/%h/%Q/$HOME/"home"\x`
	raw, err := systemdUnit(bin, 3100, home)
	if err != nil {
		t.Fatalf("systemdUnit failed: %v", err)
	}
	text := string(raw)

	wantExec := `ExecStart="/opt/%%h/%%Q/$HOME/\"jax\\os\"" serve --host 127.0.0.1 --port 3100 --home "/srv/%%h/%%Q/$$HOME/\"home\"\\x" --workers`
	if !strings.Contains(text, wantExec+"\n") {
		t.Fatalf("ExecStart mismatch.\nwant line: %s\ngot unit:\n%s", wantExec, text)
	}

	wantEnv := `Environment="JAXOS_HOME=/srv/%%h/%%Q/$HOME/\"home\"\\x"`
	if !strings.Contains(text, wantEnv+"\n") {
		t.Fatalf("Environment mismatch.\nwant line: %s\ngot unit:\n%s", wantEnv, text)
	}

	for _, bad := range []string{"/tmp/bad\nline", "/tmp/bad\rline", "/tmp/bad\x00nul"} {
		if _, err := systemdUnit(bad, 3100, "/tmp/home"); err == nil {
			t.Fatalf("expected control char refusal for bin %q", bad)
		}
		if _, err := systemdUnit("/usr/bin/jaxos", 3100, bad); err == nil {
			t.Fatalf("expected control char refusal for home %q", bad)
		}
	}
}

func TestApplyValidatesHomeAndWiringBeforeAnyWrite(t *testing.T) {
	t.Run("control char in jaxosHome writes nothing", func(t *testing.T) {
		opts := applyOptions(t)
		opts.JaxosHome = filepath.Join(opts.UserHome, "bad\nhome")
		cfg := DefaultConfig(opts.UserHome)
		if err := Apply(context.Background(), &Plan{}, opts, cfg); err == nil {
			t.Fatal("expected refusal for control char in jaxosHome")
		}
		if _, err := os.Lstat(opts.JaxosHome); !os.IsNotExist(err) {
			t.Fatalf("jaxosHome created despite invalid path: %v", err)
		}
	})

	t.Run("symlinked jaxosHome writes nothing", func(t *testing.T) {
		opts := applyOptions(t)
		external := t.TempDir()
		if err := os.Symlink(external, opts.JaxosHome); err != nil {
			t.Fatal(err)
		}
		cfg := DefaultConfig(opts.UserHome)
		if err := Apply(context.Background(), &Plan{}, opts, cfg); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("expected ErrUnsafePath for symlinked jaxosHome, got %v", err)
		}
		entries, _ := os.ReadDir(external)
		if len(entries) != 0 {
			t.Fatalf("wrote into symlink target: %v", entries)
		}
	})

	t.Run("shell metacharacter in executable with no shims writes nothing", func(t *testing.T) {
		opts := applyOptions(t)
		opts.Executable = func() (string, error) {
			return filepath.Join(opts.UserHome, "a;id;", "jaxos"), nil
		}
		cfg := DefaultConfig(opts.UserHome)
		cfg.InstallShims = false
		cfg.InstallHooks = true
		if err := Apply(context.Background(), &Plan{}, opts, cfg); err == nil {
			t.Fatal("expected refusal for shell metacharacter in executable")
		}
		if _, err := os.Lstat(opts.JaxosHome); !os.IsNotExist(err) {
			t.Fatalf("jaxosHome created before executable validation: %v", err)
		}
		for _, name := range []string{".env", "settings.json", "jaxos.db"} {
			if _, err := os.Lstat(filepath.Join(opts.JaxosHome, name)); !os.IsNotExist(err) {
				t.Fatalf("%s written before executable validation", name)
			}
		}
	})

	t.Run("newline in executable writes nothing", func(t *testing.T) {
		opts := applyOptions(t)
		opts.Executable = func() (string, error) {
			return filepath.Join(opts.UserHome, "bad\nbin", "jaxos"), nil
		}
		cfg := DefaultConfig(opts.UserHome)
		if err := Apply(context.Background(), &Plan{}, opts, cfg); err == nil {
			t.Fatal("expected refusal for newline in executable")
		}
		if _, err := os.Lstat(opts.JaxosHome); !os.IsNotExist(err) {
			t.Fatalf("jaxosHome created before executable validation: %v", err)
		}
	})
}

func TestApplyOverrideFailedHardPrereqsHonorsPortConflict(t *testing.T) {
	missingRGOpts := func(t *testing.T) Options {
		t.Helper()
		opts := testOptions(t)
		bin := filepath.Join(opts.UserHome, "bin")
		for _, name := range []string{"git", "tmux", "claude"} {
			makeExecutable(t, filepath.Join(bin, name))
		}
		opts.PathEnv = bin
		makeExecutable(t, filepath.Join(opts.UserHome, "jaxos"))
		return opts
	}

	t.Run("refuses failed hard prereq without override", func(t *testing.T) {
		opts := missingRGOpts(t)
		cfg := DefaultConfig(opts.UserHome)
		err := Apply(context.Background(), &Plan{}, opts, cfg)
		if err == nil || !strings.Contains(err.Error(), "cli:rg") {
			t.Fatalf("expected cli:rg refusal, got %v", err)
		}
		if _, statErr := os.Lstat(opts.JaxosHome); !os.IsNotExist(statErr) {
			t.Fatalf("wrote home on failed prereq: %v", statErr)
		}
	})

	t.Run("proceeds on failed hard prereq when override is set", func(t *testing.T) {
		opts := missingRGOpts(t)
		opts.OverrideFailedPrereqs = true
		cfg := DefaultConfig(opts.UserHome)
		if err := Apply(context.Background(), &Plan{}, opts, cfg); err != nil {
			t.Fatalf("Apply with OverrideFailedPrereqs failed: %v", err)
		}
	})

	t.Run("still refuses unrelated port conflict even when override is set", func(t *testing.T) {
		opts := missingRGOpts(t)
		opts.OverrideFailedPrereqs = true
		opts.PortAvailable = func(string, int) bool { return false }
		opts.Health = func(string) (int, []byte, error) { return 404, []byte("other"), nil }
		cfg := DefaultConfig(opts.UserHome)
		err := Apply(context.Background(), &Plan{}, opts, cfg)
		if err == nil || !strings.Contains(err.Error(), "port") {
			t.Fatalf("expected port-conflict refusal even with override, got %v", err)
		}
		if _, statErr := os.Lstat(opts.JaxosHome); !os.IsNotExist(statErr) {
			t.Fatalf("wrote home despite port conflict: %v", statErr)
		}
	})
}

func seedApplySettings(t *testing.T, jaxosHome, content string) string {
	t.Helper()
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(jaxosHome, "settings.json")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func assertSettingsPreserved(t *testing.T, path, want string) {
	t.Helper()
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read settings: %v", err)
	}
	if string(got) != want {
		t.Fatalf("settings.json changed: %q", got)
	}
}

func skillsOnlyConfig(userHome string) Config {
	cfg := DefaultConfig(userHome)
	cfg.InstallShims = false
	cfg.InstallHooks = false
	cfg.InstallSystemd = false
	return cfg
}

func TestApplyRefusesLegacySkillSymlinksBeforeWrites(t *testing.T) {
	const seed = `{"ownerName":"keep"}`
	cases := []struct {
		name     string
		dangling bool
		dryRun   bool
	}{
		{"live", false, false},
		{"dangling", true, false},
		{"live-dry-run", false, true},
		{"dangling-dry-run", true, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := testOptions(t)
			cfg := skillsOnlyConfig(opts.UserHome)
			settingsPath := seedApplySettings(t, opts.JaxosHome, seed)
			skillsRoot := filepath.Join(opts.UserHome, ".claude", "skills")
			if err := os.MkdirAll(skillsRoot, 0o755); err != nil {
				t.Fatal(err)
			}
			skillDir := filepath.Join(skillsRoot, "jaxflow")
			target := filepath.Join(t.TempDir(), "legacy-skill")
			if !tc.dangling {
				if err := os.MkdirAll(target, 0o755); err != nil {
					t.Fatal(err)
				}
			}
			if err := os.Symlink(target, skillDir); err != nil {
				t.Fatal(err)
			}
			plan := &Plan{DryRun: tc.dryRun}
			err := Apply(context.Background(), plan, opts, cfg)
			if !errors.Is(err, ErrUnsafePath) {
				t.Fatalf("err = %v, want ErrUnsafePath", err)
			}
			if !strings.Contains(err.Error(), "rm -- "+shellQuote(skillDir)) {
				t.Fatalf("err = %v, want quoted rm hint for %s", err, skillDir)
			}
			assertSettingsPreserved(t, settingsPath, seed)
		})
	}
}

func TestApplyQuotesSymlinkHintWithSpacesAndApostrophe(t *testing.T) {
	home := filepath.Join(t.TempDir(), "rafa's home")
	opts := testOptions(t)
	opts.UserHome = home
	opts.JaxosHome = filepath.Join(home, ".jax-os")
	opts.PathEnv = filepath.Join(home, "bin")
	cfg := skillsOnlyConfig(home)
	settingsPath := seedApplySettings(t, opts.JaxosHome, `{"ownerName":"keep"}`)
	skillsRoot := filepath.Join(home, ".agents", "skills")
	if err := os.MkdirAll(skillsRoot, 0o755); err != nil {
		t.Fatal(err)
	}
	skillDir := filepath.Join(skillsRoot, "jax-init")
	if err := os.Symlink(filepath.Join(t.TempDir(), "legacy"), skillDir); err != nil {
		t.Fatal(err)
	}
	err := Apply(context.Background(), &Plan{}, opts, cfg)
	if !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("err = %v, want ErrUnsafePath", err)
	}
	quoted := "'" + strings.ReplaceAll(skillDir, "'", `'\''`) + "'"
	if !strings.Contains(err.Error(), "rm -- "+quoted) {
		t.Fatalf("err = %v, want rm hint %q", err, quoted)
	}
	assertSettingsPreserved(t, settingsPath, `{"ownerName":"keep"}`)
}

func TestApplyRefusesSymlinkedSkillFileBeforeWrites(t *testing.T) {
	opts := testOptions(t)
	cfg := skillsOnlyConfig(opts.UserHome)
	settingsPath := seedApplySettings(t, opts.JaxosHome, `{"ownerName":"keep"}`)
	skillDir := filepath.Join(opts.UserHome, ".codex", "skills", "jaxflow")
	if err := os.MkdirAll(skillDir, 0o755); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(t.TempDir(), "SKILL.md")
	if err := os.WriteFile(target, []byte("legacy"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, filepath.Join(skillDir, "SKILL.md")); err != nil {
		t.Fatal(err)
	}
	if err := Apply(context.Background(), &Plan{}, opts, cfg); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("err = %v, want ErrUnsafePath", err)
	}
	assertSettingsPreserved(t, settingsPath, `{"ownerName":"keep"}`)
}

func TestApplyRefusesNonDirectorySkillLeavesBeforeWrites(t *testing.T) {
	cases := []struct {
		name     string
		setup    func(t *testing.T, opts Options) string
		wantPath func(opts Options) string
	}{
		{
			name: "skill-dir-file",
			setup: func(t *testing.T, opts Options) string {
				path := filepath.Join(opts.UserHome, ".claude", "skills", "jaxflow")
				if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte("not a dir"), 0o600); err != nil {
					t.Fatal(err)
				}
				return path
			},
		},
		{
			name: "skills-root-file",
			setup: func(t *testing.T, opts Options) string {
				path := filepath.Join(opts.UserHome, ".agents", "skills")
				if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte("not a dir"), 0o600); err != nil {
					t.Fatal(err)
				}
				return path
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := testOptions(t)
			cfg := skillsOnlyConfig(opts.UserHome)
			settingsPath := seedApplySettings(t, opts.JaxosHome, `{"ownerName":"keep"}`)
			tc.setup(t, opts)
			if err := Apply(context.Background(), &Plan{}, opts, cfg); !errors.Is(err, ErrUnsafePath) {
				t.Fatalf("err = %v, want ErrUnsafePath", err)
			}
			assertSettingsPreserved(t, settingsPath, `{"ownerName":"keep"}`)
		})
	}
}

func TestApplyRefusesUnreadableSkillFileBeforeWrites(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can read 0o000 files")
	}
	opts := testOptions(t)
	cfg := skillsOnlyConfig(opts.UserHome)
	settingsPath := seedApplySettings(t, opts.JaxosHome, `{"ownerName":"keep"}`)
	skillDir := filepath.Join(opts.UserHome, ".claude", "skills", "jaxflow")
	if err := os.MkdirAll(skillDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"), []byte("secret"), 0o000); err != nil {
		t.Fatal(err)
	}
	if err := Apply(context.Background(), &Plan{}, opts, cfg); err == nil {
		t.Fatal("expected unreadable SKILL.md refusal")
	}
	assertSettingsPreserved(t, settingsPath, `{"ownerName":"keep"}`)
}

func TestApplyCleanInstallWritesAllSkillsIdempotently(t *testing.T) {
	opts := applyOptions(t)
	cfg := DefaultConfig(opts.UserHome)
	cfg.InstallShims = false
	cfg.InstallHooks = false
	cfg.InstallSystemd = false
	if err := Apply(context.Background(), &Plan{}, opts, cfg); err != nil {
		t.Fatal(err)
	}
	for _, root := range skillRoots {
		for _, name := range skillNames {
			dest := filepath.Join(opts.UserHome, root, name, "SKILL.md")
			want, _ := workflowskills.FS.ReadFile(name + "/SKILL.md")
			got, err := os.ReadFile(dest)
			if err != nil || string(got) != string(want) {
				t.Fatalf("skill %s: %v", dest, err)
			}
		}
	}
	plan := &Plan{}
	if err := Apply(context.Background(), plan, opts, cfg); err != nil {
		t.Fatal(err)
	}
	kept := 0
	for _, line := range plan.Lines() {
		if strings.HasPrefix(line, "skill: ") && strings.HasSuffix(line, "(keep)") {
			kept++
		}
	}
	if kept != len(skillRoots)*len(skillNames) {
		t.Fatalf("kept %d skill entries, want %d:\n%s", kept, len(skillRoots)*len(skillNames), strings.Join(plan.Lines(), "\n"))
	}
}
