package setup

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/db"
	workflowskills "github.com/rafachavantes/jax-os/workflow/skills"
)

var (
	skillNames = []string{"jaxflow", "jax-init", "jaxflow-mission"}
	skillRoots = []string{".claude/skills", ".codex/skills", ".agents/skills"}
	shimNames  = []string{"jaxflow", "jaxflow-hook", "jax-init"}
)

// Apply performs the installation (or records the redacted plan in dry-run).
// Config, environment, home and wiring input validation all run before any write.
func Apply(ctx context.Context, plan *Plan, opts Options, cfg Config) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	if err := validateEnvValues(cfg.Secrets); err != nil {
		return err
	}
	guard := newGuard(opts)
	if err := validateApplyInputs(guard, opts, cfg); err != nil {
		return err
	}
	for _, warning := range cfg.Warnings() {
		plan.Warn(warning)
	}
	if !plan.DryRun {
		report := RunPreflight(ctx, opts, cfg)
		if portFail, failed := report.PortFailure(); failed {
			return fmt.Errorf("setup-refused: preflight %s failed: %s", portFail.Name, portFail.Detail)
		}
		if !opts.OverrideFailedPrereqs {
			if failures := report.HardPrereqFailures(); len(failures) > 0 {
				failure := failures[0]
				return fmt.Errorf("setup-refused: preflight %s failed: %s", failure.Name, failure.Detail)
			}
		}
	}

	progress := func(stage, status, detail string) {
		if !plan.DryRun {
			opts.emitProgress(stage, status, detail)
		}
	}

	progress("state", "running", "Initializing ~/.jax-os state & settings")
	if plan.DryRun {
		plan.Add("state", opts.JaxosHome, "0700")
	} else if err := guard.ensureDir(opts.JaxosHome, 0o700); err != nil {
		progress("state", "error", err.Error())
		return err
	}
	if err := applyEnvFile(plan, guard, opts, cfg); err != nil {
		progress("state", "error", err.Error())
		return err
	}
	if err := applyState(ctx, plan, guard, opts, cfg); err != nil {
		progress("state", "error", err.Error())
		return err
	}
	if err := applyAgentSettings(plan, guard, opts, cfg); err != nil {
		progress("state", "error", err.Error())
		return err
	}
	progress("state", "done", "Database & settings ready")

	if cfg.InstallSkills {
		progress("skills", "running", "Installing agent skills")
		if err := applySkills(plan, guard, opts); err != nil {
			progress("skills", "error", err.Error())
			return err
		}
		progress("skills", "done", "3 skills across claude, codex & agents")
	} else {
		progress("skills", "skipped", "Skipped")
	}
	if cfg.InstallShims {
		progress("shims", "running", "Installing CLI shims")
		if err := applyShims(plan, guard, opts); err != nil {
			progress("shims", "error", err.Error())
			return err
		}
		progress("shims", "done", "~/.local/bin/{jaxflow, jaxflow-hook, jax-init}")
	} else {
		progress("shims", "skipped", "Skipped")
	}
	if cfg.InstallHooks {
		progress("hooks", "running", "Wiring harness hooks")
		if err := InstallHooks(plan, opts, cfg); err != nil {
			progress("hooks", "error", err.Error())
			return err
		}
		progress("hooks", "done", "Claude, Codex & AGY hooks wired")
	} else {
		progress("hooks", "skipped", "Skipped")
	}
	if cfg.InstallSystemd {
		progress("systemd", "running", "Configuring jaxos.service")
		if err := applySystemd(ctx, plan, guard, opts, cfg); err != nil {
			progress("systemd", "error", err.Error())
			return err
		}
		progress("systemd", "done", fmt.Sprintf("jaxos.service on 127.0.0.1:%d", cfg.Port))
	} else {
		progress("systemd", "skipped", "Skipped")
	}
	return nil
}

// SyncSkills writes only the embedded workflow skills into the three agent
// skill trees. It never touches systemd, hooks, shims, .env, settings.json, or
// agent-settings.json, and is designed to run from the newly installed binary
// after a self-update.
func SyncSkills(plan *Plan, opts Options) error {
	if opts.UserHome == "" {
		return errors.New("setup-refused: userHome is empty")
	}
	if err := checkText("userHome", opts.UserHome); err != nil {
		return fmt.Errorf("setup-refused: %w", err)
	}
	guard := newGuard(opts)
	if err := guard.checkComponents(opts.UserHome); err != nil {
		return err
	}
	if err := validateSkillDestinations(guard, opts); err != nil {
		return err
	}
	return applySkills(plan, guard, opts)
}

func validateApplyInputs(guard *guard, opts Options, cfg Config) error {
	if opts.UserHome == "" {
		return errors.New("setup-refused: userHome is empty")
	}
	if err := checkText("userHome", opts.UserHome); err != nil {
		return fmt.Errorf("setup-refused: %w", err)
	}
	if opts.JaxosHome == "" {
		return errors.New("setup-refused: jaxosHome is empty")
	}
	if err := checkText("jaxosHome", opts.JaxosHome); err != nil {
		return fmt.Errorf("setup-refused: %w", err)
	}
	if err := guard.checkComponents(opts.UserHome); err != nil {
		return err
	}
	if err := guard.checkComponents(opts.JaxosHome); err != nil {
		return err
	}
	if cfg.InstallSkills {
		if err := validateSkillDestinations(guard, opts); err != nil {
			return err
		}
	}
	if !cfg.InstallShims && !cfg.InstallHooks && !cfg.InstallSystemd {
		return nil
	}
	bin, err := guard.jaxosBinary(opts)
	if err != nil {
		return err
	}
	if err := checkText("jaxos binary", bin); err != nil {
		return fmt.Errorf("setup-refused: %w", err)
	}
	if cfg.InstallHooks {
		if _, err := hookPrefix(opts, cfg, bin); err != nil {
			return err
		}
	}
	if cfg.InstallSystemd {
		if _, err := systemdUnit(bin, cfg.Port, opts.JaxosHome); err != nil {
			return err
		}
	}
	return nil
}

func shellQuote(p string) string {
	return "'" + strings.ReplaceAll(p, "'", `'\''`) + "'"
}

// validateSkillDestinations rejects legacy skill symlinks and non-directory
// leaves before Apply writes any state, so a refusal leaves no partial files.
func validateSkillDestinations(guard *guard, opts Options) error {
	for _, root := range skillRoots {
		skillsRoot := filepath.Join(opts.UserHome, root)
		if err := guard.checkComponents(skillsRoot); err != nil {
			return err
		}
		fi, err := os.Lstat(skillsRoot)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if !fi.IsDir() {
			return fmt.Errorf("%w: %s is not a directory", ErrUnsafePath, skillsRoot)
		}
		for _, name := range skillNames {
			skillDir := filepath.Join(skillsRoot, name)
			fi, err := os.Lstat(skillDir)
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				return err
			}
			if fi.Mode()&os.ModeSymlink != 0 {
				return fmt.Errorf("%w: %s is a symlink — remove legacy skill symlinks first (e.g. rm -- %s)", ErrUnsafePath, skillDir, shellQuote(skillDir))
			}
			if !fi.IsDir() {
				return fmt.Errorf("%w: %s is not a directory", ErrUnsafePath, skillDir)
			}
			skillFile := filepath.Join(skillDir, "SKILL.md")
			sfi, err := os.Lstat(skillFile)
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				return err
			}
			if sfi.Mode()&os.ModeSymlink != 0 || !sfi.Mode().IsRegular() {
				return fmt.Errorf("%w: %s is not a regular file", ErrUnsafePath, skillFile)
			}
			if _, err := guard.readNoSymlink(skillFile); err != nil {
				return err
			}
		}
	}
	return nil
}

func settingsPlanDetail(cfg Config) string {
	detail := "0600 repos=" + cfg.ReposRoot
	if cfg.VaultPath != "" {
		detail += " vault=" + cfg.VaultPath
	}
	return detail
}

func applyState(ctx context.Context, plan *Plan, guard *guard, opts Options, cfg Config) error {
	settingsPath := filepath.Join(opts.JaxosHome, "settings.json")
	dbPath := filepath.Join(opts.JaxosHome, "jaxos.db")
	if plan.DryRun {
		plan.Add("database", dbPath, "user_version=19 + rule_docs seed")
		plan.Add("settings", settingsPath, settingsPlanDetail(cfg))
		return nil
	}
	handle, err := db.OpenHome(ctx, opts.JaxosHome, opts.UserHome, "")
	if err != nil {
		return fmt.Errorf("setup: open database: %w", err)
	}
	defer func() { _ = handle.Close() }()
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	if err := db.WriteGeneralSettings(ctx, handle.Writer(), opts.JaxosHome, cfg.GeneralSettings(), now()); err != nil {
		return fmt.Errorf("setup: write settings: %w", err)
	}
	plan.Add("database", dbPath, fmt.Sprintf("user_version=%d + rule_docs seed", db.SchemaVersion))
	plan.Add("settings", settingsPath, settingsPlanDetail(cfg))
	return nil
}

func applyAgentSettings(plan *Plan, guard *guard, opts Options, cfg Config) error {
	path := filepath.Join(opts.JaxosHome, "agent-settings.json")
	if cfg.AgentSettings == nil {
		plan.Add("agent-settings", path, "untouched")
		return nil
	}
	raw := bytes.TrimSpace(*cfg.AgentSettings)
	if plan.DryRun {
		plan.Add("agent-settings", path, "write 0600")
		return nil
	}
	if err := guard.ensureDir(opts.JaxosHome, 0o700); err != nil {
		return err
	}
	if backup, err := guard.backupFile(path); err != nil {
		return err
	} else if backup != "" {
		plan.Add("backup", backup, "agent-settings")
	}
	if err := guard.atomicReplace(path, append(raw, '\n'), 0o600); err != nil {
		return err
	}
	plan.Add("agent-settings", path, "write 0600")
	return nil
}

func applySkills(plan *Plan, guard *guard, opts Options) error {
	for _, root := range skillRoots {
		for _, name := range skillNames {
			source, err := workflowskills.FS.ReadFile(name + "/SKILL.md")
			if err != nil {
				return err
			}
			dest := filepath.Join(opts.UserHome, root, name, "SKILL.md")
			existing, readErr := guard.readNoSymlink(dest)
			switch {
			case readErr == nil && bytes.Equal(existing, source):
				plan.Add("skill", dest, "keep")
				continue
			case readErr != nil && !errors.Is(readErr, os.ErrNotExist):
				return readErr
			}
			action := "create"
			if readErr == nil {
				action = "update"
			}
			if plan.DryRun {
				plan.Add("skill", dest, action)
				continue
			}
			if err := guard.ensureDir(filepath.Dir(dest), 0o755); err != nil {
				return err
			}
			if readErr == nil {
				if backup, err := guard.backupFile(dest); err != nil {
					return err
				} else if backup != "" {
					plan.Add("backup", backup, "skill")
				}
			}
			if err := guard.atomicReplace(dest, source, 0o600); err != nil {
				return err
			}
			plan.Add("skill", dest, action)
		}
	}
	return nil
}

func applyShims(plan *Plan, guard *guard, opts Options) error {
	bin, err := guard.jaxosBinary(opts)
	if err != nil {
		return err
	}
	for _, name := range shimNames {
		path := filepath.Join(opts.UserHome, ".local", "bin", name)
		if plan.DryRun {
			plan.Add("shim", path, "-> "+bin)
			continue
		}
		action, err := guard.installShim(path, bin)
		if err != nil {
			return err
		}
		plan.Add("shim", path, action+" -> "+bin)
	}
	return nil
}
