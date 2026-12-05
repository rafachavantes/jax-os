package setup

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestUninstallFullRoundTripPreservesStateAndUserHooks(t *testing.T) {
	opts := applyOptions(t)
	rec := &recorder{inner: fakeRunner(nil)}
	opts.Run = rec.run

	// Seed pre-existing user content in Claude, Codex, and AGY hook files.
	claudePath := filepath.Join(opts.UserHome, ".claude", "settings.json")
	writeJSON(t, claudePath, map[string]any{
		"model":       "opus",
		"permissions": map[string]any{"allow": []any{"Bash"}},
		"mcpServers":  map[string]any{"linear": map[string]any{"url": "https://mcp.linear.app"}},
		"hooks": map[string]any{
			"Stop": []any{
				map[string]any{"hooks": []any{
					map[string]any{"type": "command", "command": "my-own-hook stop"},
				}},
			},
			"PostToolUse": []any{
				map[string]any{"matcher": "Bash", "hooks": []any{
					map[string]any{"type": "command", "command": "my-audit-hook bash"},
				}},
			},
		},
	})
	codexPath := filepath.Join(opts.UserHome, ".codex", "hooks.json")
	writeJSON(t, codexPath, map[string]any{
		"customTopKey": "keep-me",
		"hooks": map[string]any{
			"Stop": []any{
				map[string]any{"hooks": []any{
					map[string]any{"type": "command", "command": "codex-custom-stop"},
				}},
			},
		},
	})
	agyPath := filepath.Join(opts.UserHome, ".gemini", "config", "hooks.json")
	writeJSON(t, agyPath, map[string]any{
		"ai-memory": map[string]any{
			"Stop": []any{map[string]any{"command": "ai-memory stop"}},
		},
		"jaxflow": map[string]any{
			"Stop": []any{map[string]any{"command": "custom-agy-stop"}},
		},
	})

	// Install everything via Apply.
	cfg := DefaultConfig(opts.UserHome)
	cfg.OwnerName = "Rafa"
	cfg.Agents = []string{"claude"}
	cfg.Secrets = map[string]string{"LINEAR_API_KEY": "secret-val"}
	if err := Apply(context.Background(), &Plan{}, opts, cfg); err != nil {
		t.Fatalf("Apply failed: %v", err)
	}

	// Also plant a legacy timer + service to verify cleanup.
	systemdDir := filepath.Join(opts.UserHome, ".config", "systemd", "user")
	legacyTimer := filepath.Join(systemdDir, "jaxos-metrics.timer")
	legacySvc := filepath.Join(systemdDir, "jaxos-metrics.service")
	if err := os.WriteFile(legacyTimer, []byte("[Timer]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(legacySvc, []byte("[Service]\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Snapshot backup counts before uninstall.
	claudeBackupsBefore, _ := filepath.Glob(claudePath + ".bak-*")
	codexBackupsBefore, _ := filepath.Glob(codexPath + ".bak-*")
	agyBackupsBefore, _ := filepath.Glob(agyPath + ".bak-*")

	// Reset recorder and advance clock so uninstall backup timestamp differs from install.
	rec.calls = nil
	baseNow := opts.Now()
	opts.Now = func() time.Time { return baseNow.Add(time.Second) }
	plan := &Plan{}
	if err := Uninstall(context.Background(), plan, opts, UninstallOptions{Purge: false}); err != nil {
		t.Fatalf("Uninstall failed: %v", err)
	}

	// 1. Systemd unit + legacy timer/service removed, systemctl calls ran.
	servicePath := filepath.Join(systemdDir, "jaxos.service")
	for _, removed := range []string{servicePath, legacyTimer, legacySvc} {
		if _, err := os.Lstat(removed); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected %s to be removed, err=%v", removed, err)
		}
	}
	for _, wantCall := range []string{
		"systemctl --user disable --now jaxos.service",
		"systemctl --user disable --now jaxos-metrics.timer",
		"systemctl --user daemon-reload",
	} {
		if !slices.Contains(rec.calls, wantCall) {
			t.Fatalf("missing systemctl call %q in %v", wantCall, rec.calls)
		}
	}

	// 2. All 3 shims removed.
	for _, name := range shimNames {
		p := filepath.Join(opts.UserHome, ".local", "bin", name)
		if _, err := os.Lstat(p); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("shim %s still exists: %v", p, err)
		}
	}

	// 3. All 9 skill dirs removed.
	for _, root := range skillRoots {
		for _, name := range skillNames {
			p := filepath.Join(opts.UserHome, root, name)
			if _, err := os.Lstat(p); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("skill dir %s still exists: %v", p, err)
			}
		}
	}

	// 4. Hooks stripped of Jax OS entries while user hooks & top-level keys remain,
	//    and new .bak-* backup files were written before rewriting.
	claudeAfter := readJSONFile(t, claudePath)
	if claudeAfter["model"] != "opus" || claudeAfter["permissions"] == nil || claudeAfter["mcpServers"] == nil {
		t.Fatalf("claude top-level keys damaged: %v", claudeAfter)
	}
	claudeCmds := commandsIn(claudeAfter)
	if !slices.Contains(claudeCmds, "my-own-hook stop") || !slices.Contains(claudeCmds, "my-audit-hook bash") {
		t.Fatalf("claude user hooks lost: %v", claudeCmds)
	}
	for _, cmd := range claudeCmds {
		if _, matched := jaxflowHookMode(cmd, ""); matched {
			t.Fatalf("jax hook survived in claude: %s", cmd)
		}
	}
	if claudeBackupsAfter, _ := filepath.Glob(claudePath + ".bak-*"); len(claudeBackupsAfter) != len(claudeBackupsBefore)+1 {
		t.Fatalf("expected new claude backup, before=%d after=%d", len(claudeBackupsBefore), len(claudeBackupsAfter))
	}

	codexAfter := readJSONFile(t, codexPath)
	if codexAfter["customTopKey"] != "keep-me" {
		t.Fatalf("codex customTopKey lost: %v", codexAfter)
	}
	codexCmds := commandsIn(codexAfter)
	if !slices.Contains(codexCmds, "codex-custom-stop") {
		t.Fatalf("codex user hook lost: %v", codexCmds)
	}
	for _, cmd := range codexCmds {
		if _, matched := jaxflowHookMode(cmd, ""); matched {
			t.Fatalf("jax hook survived in codex: %s", cmd)
		}
	}
	if codexBackupsAfter, _ := filepath.Glob(codexPath + ".bak-*"); len(codexBackupsAfter) != len(codexBackupsBefore)+1 {
		t.Fatalf("expected new codex backup, before=%d after=%d", len(codexBackupsBefore), len(codexBackupsAfter))
	}

	agyAfter := readJSONFile(t, agyPath)
	if agyAfter["ai-memory"] == nil {
		t.Fatalf("agy ai-memory group lost: %v", agyAfter)
	}
	agyJaxCmds := commandsIn(agyAfter["jaxflow"])
	if !slices.Contains(agyJaxCmds, "custom-agy-stop") {
		t.Fatalf("agy custom hook lost: %v", agyJaxCmds)
	}
	for _, cmd := range agyJaxCmds {
		if _, matched := jaxflowHookMode(cmd, ""); matched {
			t.Fatalf("jax hook survived in agy: %s", cmd)
		}
	}
	if agyBackupsAfter, _ := filepath.Glob(agyPath + ".bak-*"); len(agyBackupsAfter) != len(agyBackupsBefore)+1 {
		t.Fatalf("expected new agy backup, before=%d after=%d", len(agyBackupsBefore), len(agyBackupsAfter))
	}

	// 5. $JAXOS_HOME preserved intact.
	for _, name := range []string{"jaxos.db", ".env", "settings.json"} {
		if _, err := os.Stat(filepath.Join(opts.JaxosHome, name)); err != nil {
			t.Fatalf("state file %s was not preserved: %v", name, err)
		}
	}

	// 6. Second Uninstall is idempotent (no new backups, hooks report keep).
	claudeBackupsMid, _ := filepath.Glob(claudePath + ".bak-*")
	secondPlan := &Plan{}
	if err := Uninstall(context.Background(), secondPlan, opts, UninstallOptions{Purge: false}); err != nil {
		t.Fatalf("second Uninstall failed: %v", err)
	}
	if claudeBackupsEnd, _ := filepath.Glob(claudePath + ".bak-*"); len(claudeBackupsEnd) != len(claudeBackupsMid) {
		t.Fatalf("second uninstall created extra backups: %v", claudeBackupsEnd)
	}
	for _, action := range secondPlan.Actions {
		if action.Kind == "hooks" && !strings.Contains(action.Detail, "keep") {
			t.Fatalf("second uninstall modified hooks: %+v", action)
		}
	}
}

func TestUninstallHooksRemovesEmptyContainersAndAgyDirect(t *testing.T) {
	opts := applyOptions(t)
	claudePath := filepath.Join(opts.UserHome, ".claude", "settings.json")
	writeJSON(t, claudePath, map[string]any{
		"permissions": map[string]any{"allow": []any{"Read"}},
	})
	agyPath := filepath.Join(opts.UserHome, ".gemini", "config", "hooks.json")
	writeJSON(t, agyPath, map[string]any{
		"ai-memory": map[string]any{"Stop": []any{map[string]any{"command": "ai-memory stop"}}},
	})
	cfg := DefaultConfig(opts.UserHome)
	if err := InstallHooks(&Plan{}, opts, cfg); err != nil {
		t.Fatal(err)
	}

	baseNow := opts.Now()
	opts.Now = func() time.Time { return baseNow.Add(time.Second) }
	if err := UninstallHooks(&Plan{}, opts); err != nil {
		t.Fatal(err)
	}

	claudeAfter := readJSONFile(t, claudePath)
	if _, hasHooks := claudeAfter["hooks"]; hasHooks {
		t.Fatalf("empty hooks key should be dropped from claude settings: %v", claudeAfter)
	}
	if claudeAfter["permissions"] == nil {
		t.Fatalf("permissions key lost: %v", claudeAfter)
	}

	agyAfter := readJSONFile(t, agyPath)
	if _, hasJaxflow := agyAfter["jaxflow"]; hasJaxflow {
		t.Fatalf("empty jaxflow key should be dropped from agy hooks: %v", agyAfter)
	}
	if agyAfter["ai-memory"] == nil {
		t.Fatalf("ai-memory key lost: %v", agyAfter)
	}

	// Direct unit check on removeAgyHooks with mixed nested group.
	mixed := []byte(`{
  "other": {"Stop": [{"command": "keep"}]},
  "jaxflow": {
    "PreInvocation": [{"type": "command", "command": "jaxflow-hook agy-userprompt"}],
    "PostToolUse": [
      {"matcher": "*", "hooks": [
        {"type": "command", "command": "jaxflow-hook agy-toolused"},
        {"type": "command", "command": "user-posttool"}
      ]}
    ],
    "Stop": [{"type": "command", "command": "/usr/local/bin/jaxos hook agy-stop"}]
  }
}`)
	cleaned, changed, err := removeAgyHooks(mixed)
	if err != nil || !changed {
		t.Fatalf("removeAgyHooks changed=%v err=%v", changed, err)
	}
	if strings.Contains(string(cleaned), "jaxflow-hook") || strings.Contains(string(cleaned), "agy-stop") {
		t.Fatalf("jax hooks remained: %s", cleaned)
	}
	if !strings.Contains(string(cleaned), "user-posttool") || !strings.Contains(string(cleaned), `"other"`) {
		t.Fatalf("user hooks lost: %s", cleaned)
	}
	// Running removeAgyHooks again is a no-op.
	if _, changedAgain, err := removeAgyHooks(cleaned); err != nil || changedAgain {
		t.Fatalf("second removeAgyHooks changed=%v err=%v", changedAgain, err)
	}
}

func TestUninstallPurgeAndSafetyRefusals(t *testing.T) {
	opts := applyOptions(t)
	opts.Run = fakeRunner(nil)
	cfg := DefaultConfig(opts.UserHome)
	if err := Apply(context.Background(), &Plan{}, opts, cfg); err != nil {
		t.Fatal(err)
	}

	// Refuse Purge when JaxosHome == UserHome.
	badOpts := opts
	badOpts.JaxosHome = opts.UserHome
	if err := Uninstall(context.Background(), &Plan{}, badOpts, UninstallOptions{Purge: true}); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("expected ErrUnsafePath for JaxosHome==UserHome, got %v", err)
	}

	// Refuse Purge when JaxosHome == "/".
	badOpts = opts
	badOpts.JaxosHome = "/"
	if err := Uninstall(context.Background(), &Plan{}, badOpts, UninstallOptions{Purge: true}); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("expected ErrUnsafePath for JaxosHome==/, got %v", err)
	}

	// Refuse Purge when JaxosHome is a symlink.
	external := t.TempDir()
	symlinkHome := filepath.Join(opts.UserHome, "linked-jaxos")
	if err := os.Symlink(external, symlinkHome); err != nil {
		t.Fatal(err)
	}
	badOpts = opts
	badOpts.JaxosHome = symlinkHome
	if err := Uninstall(context.Background(), &Plan{}, badOpts, UninstallOptions{Purge: true}); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("expected ErrUnsafePath for symlinked JaxosHome, got %v", err)
	}
	if _, err := os.Stat(external); err != nil {
		t.Fatalf("external target was touched: %v", err)
	}

	// Valid Purge removes $JAXOS_HOME cleanly.
	if err := Uninstall(context.Background(), &Plan{}, opts, UninstallOptions{Purge: true}); err != nil {
		t.Fatalf("valid Purge failed: %v", err)
	}
	if _, err := os.Lstat(opts.JaxosHome); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected JaxosHome to be purged, err=%v", err)
	}
}

func TestUninstallPreservesUnrelatedShims(t *testing.T) {
	opts := applyOptions(t)
	opts.Run = fakeRunner(nil)
	shimDir := filepath.Join(opts.UserHome, ".local", "bin")
	if err := os.MkdirAll(shimDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Regular file (not a symlink) -> MUST NOT be deleted.
	regularShim := filepath.Join(shimDir, "jaxflow")
	if err := os.WriteFile(regularShim, []byte("#!/bin/sh\necho custom\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	// Symlink to an unrelated binary -> MUST NOT be deleted.
	otherBin := filepath.Join(opts.UserHome, "other-tool")
	makeExecutable(t, otherBin)
	unrelatedLink := filepath.Join(shimDir, "jax-init")
	if err := os.Symlink(otherBin, unrelatedLink); err != nil {
		t.Fatal(err)
	}
	// Valid jaxos symlink -> MUST be deleted.
	jaxosLink := filepath.Join(shimDir, "jaxflow-hook")
	if err := os.Symlink(filepath.Join(opts.UserHome, "jaxos"), jaxosLink); err != nil {
		t.Fatal(err)
	}

	plan := &Plan{}
	if err := Uninstall(context.Background(), plan, opts, UninstallOptions{}); err != nil {
		t.Fatal(err)
	}

	if _, err := os.Lstat(regularShim); err != nil {
		t.Fatalf("regular file shim was deleted: %v", err)
	}
	if _, err := os.Lstat(unrelatedLink); err != nil {
		t.Fatalf("unrelated symlink shim was deleted: %v", err)
	}
	if _, err := os.Lstat(jaxosLink); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("jaxos symlink shim was not deleted: %v", err)
	}
	if len(plan.Warnings) < 2 {
		t.Fatalf("expected warnings for skipped shims, got %v", plan.Warnings)
	}
}

func TestUninstallPreservesSymlinkedAndUnrelatedSkills(t *testing.T) {
	opts := applyOptions(t)
	opts.Run = fakeRunner(nil)

	// 1. Symlinked skill directory pointing outside -> MUST NOT be deleted.
	externalDir := t.TempDir()
	keepFile := filepath.Join(externalDir, "SKILL.md")
	if err := os.WriteFile(keepFile, []byte("precious"), 0o600); err != nil {
		t.Fatal(err)
	}
	claudeSkills := filepath.Join(opts.UserHome, ".claude", "skills")
	if err := os.MkdirAll(claudeSkills, 0o755); err != nil {
		t.Fatal(err)
	}
	symlinkSkill := filepath.Join(claudeSkills, "jaxflow")
	if err := os.Symlink(externalDir, symlinkSkill); err != nil {
		t.Fatal(err)
	}

	// 2. Real directory without SKILL.md -> MUST NOT be deleted.
	codexDir := filepath.Join(opts.UserHome, ".codex", "skills", "jax-init")
	if err := os.MkdirAll(codexDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(codexDir, "notes.txt"), []byte("mine"), 0o600); err != nil {
		t.Fatal(err)
	}

	// 3. Real directory with symlinked SKILL.md -> MUST NOT be deleted.
	agentsDir := filepath.Join(opts.UserHome, ".agents", "skills", "jaxflow-mission")
	if err := os.MkdirAll(agentsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(keepFile, filepath.Join(agentsDir, "SKILL.md")); err != nil {
		t.Fatal(err)
	}

	plan := &Plan{}
	if err := Uninstall(context.Background(), plan, opts, UninstallOptions{}); err != nil {
		t.Fatal(err)
	}

	if _, err := os.Lstat(symlinkSkill); err != nil {
		t.Fatalf("symlinked skill was removed: %v", err)
	}
	if _, err := os.Stat(keepFile); err != nil {
		t.Fatalf("external skill target was deleted: %v", err)
	}
	if _, err := os.Stat(filepath.Join(codexDir, "notes.txt")); err != nil {
		t.Fatalf("unrelated dir without SKILL.md was deleted: %v", err)
	}
	if _, err := os.Lstat(agentsDir); err != nil {
		t.Fatalf("dir with symlinked SKILL.md was deleted: %v", err)
	}
	if len(plan.Warnings) < 3 {
		t.Fatalf("expected 3 skill warnings, got %v", plan.Warnings)
	}
}

func TestUninstallDryRunMutatesNothing(t *testing.T) {
	opts := applyOptions(t)
	rec := &recorder{inner: fakeRunner(nil)}
	opts.Run = rec.run
	cfg := DefaultConfig(opts.UserHome)
	if err := Apply(context.Background(), &Plan{}, opts, cfg); err != nil {
		t.Fatal(err)
	}

	claudePath := filepath.Join(opts.UserHome, ".claude", "settings.json")
	claudeBefore, _ := os.ReadFile(claudePath)
	backupsBefore, _ := filepath.Glob(claudePath + ".bak-*")

	rec.calls = nil
	plan := &Plan{DryRun: true}
	if err := Uninstall(context.Background(), plan, opts, UninstallOptions{Purge: true}); err != nil {
		t.Fatalf("dry-run uninstall failed: %v", err)
	}

	if len(rec.calls) != 0 {
		t.Fatalf("dry-run invoked external commands: %v", rec.calls)
	}
	if _, err := os.Lstat(filepath.Join(opts.UserHome, ".config", "systemd", "user", "jaxos.service")); err != nil {
		t.Fatalf("dry-run removed jaxos.service: %v", err)
	}
	for _, name := range shimNames {
		if _, err := os.Lstat(filepath.Join(opts.UserHome, ".local", "bin", name)); err != nil {
			t.Fatalf("dry-run removed shim %s: %v", name, err)
		}
	}
	for _, root := range skillRoots {
		for _, name := range skillNames {
			if _, err := os.Lstat(filepath.Join(opts.UserHome, root, name, "SKILL.md")); err != nil {
				t.Fatalf("dry-run removed skill %s/%s: %v", root, name, err)
			}
		}
	}
	if claudeAfter, _ := os.ReadFile(claudePath); string(claudeAfter) != string(claudeBefore) {
		t.Fatal("dry-run modified claude hooks")
	}
	if backupsAfter, _ := filepath.Glob(claudePath + ".bak-*"); len(backupsAfter) != len(backupsBefore) {
		t.Fatal("dry-run created backup files")
	}
	if _, err := os.Stat(opts.JaxosHome); err != nil {
		t.Fatalf("dry-run removed JaxosHome: %v", err)
	}
	lines := strings.Join(plan.Lines(), "\n")
	if !strings.Contains(lines, "would-systemd:") || !strings.Contains(lines, "would-hooks:") || !strings.Contains(lines, "would-shim:") || !strings.Contains(lines, "would-skill:") || !strings.Contains(lines, "would-state:") {
		t.Fatalf("dry-run plan missing expected entries:\n%s", lines)
	}
}

func TestUninstallRefusesSymlinkedParentsAndWarnsOnUnexpectedSystemctlErr(t *testing.T) {
	// 1. Symlinked ~/.local/bin parent refused with ErrUnsafePath.
	opts := applyOptions(t)
	opts.Run = fakeRunner(nil)
	external := t.TempDir()
	if err := os.MkdirAll(filepath.Join(opts.UserHome, ".local"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(external, filepath.Join(opts.UserHome, ".local", "bin")); err != nil {
		t.Fatal(err)
	}
	if err := Uninstall(context.Background(), &Plan{}, opts, UninstallOptions{}); !errors.Is(err, ErrUnsafePath) {
		t.Fatalf("expected ErrUnsafePath for symlinked ~/.local/bin, got %v", err)
	}

	// 2. Unexpected systemctl error records warning without aborting unit removal.
	opts2 := applyOptions(t)
	opts2.Run = fakeRunner(map[string]CmdResult{
		"systemctl --user disable --now jaxos.service": {Stderr: "unexpected dbus failure", Err: errors.New("exit status 1")},
		"systemctl --user daemon-reload":               {Stderr: "unexpected reload failure", Err: errors.New("exit status 1")},
	})
	svcPath := filepath.Join(opts2.UserHome, ".config", "systemd", "user", "jaxos.service")
	if err := os.MkdirAll(filepath.Dir(svcPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(svcPath, []byte("[Unit]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	plan := &Plan{}
	if err := Uninstall(context.Background(), plan, opts2, UninstallOptions{}); err != nil {
		t.Fatalf("unexpected systemctl error should warn, not fail uninstall: %v", err)
	}
	if _, err := os.Lstat(svcPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("jaxos.service was not removed after systemctl warning: %v", err)
	}
	if len(plan.Warnings) < 2 {
		t.Fatalf("expected warnings for unexpected systemctl errors, got %v", plan.Warnings)
	}
}
