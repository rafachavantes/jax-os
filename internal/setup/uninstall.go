package setup

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// UninstallOptions configures what jaxos uninstall removes.
type UninstallOptions struct {
	Purge bool
}

// UninstallResult summarizes an uninstall run for JSON and CLI output.
type UninstallResult struct {
	Purge               bool     `json:"purge"`
	DryRun              bool     `json:"dryRun"`
	JaxosHome           string   `json:"jaxosHome"`
	StatePreserved      bool     `json:"statePreserved"`
	JaxosBin            string   `json:"jaxosBin,omitempty"`
	RemoveBinaryCommand string   `json:"removeBinaryCommand,omitempty"`
	Plan                []string `json:"plan"`
	Warnings            []string `json:"warnings,omitempty"`
}

// BuildUninstallResult constructs a structured summary from an uninstall plan.
func BuildUninstallResult(plan *Plan, opts Options, uopts UninstallOptions) UninstallResult {
	var lines []string
	var warnings []string
	dryRun := false
	if plan != nil {
		lines = plan.Lines()
		warnings = append([]string(nil), plan.Warnings...)
		dryRun = plan.DryRun
	}
	res := UninstallResult{
		Purge:          uopts.Purge,
		DryRun:         dryRun,
		JaxosHome:      opts.JaxosHome,
		StatePreserved: !uopts.Purge,
		Plan:           lines,
		Warnings:       warnings,
	}
	if bin, err := newGuard(opts).jaxosBinary(opts); err == nil && bin != "" {
		res.JaxosBin = bin
		res.RemoveBinaryCommand = "rm -- " + shellQuote(bin)
	}
	return res
}

// Uninstall removes the Jax OS systemd units, harness hooks, CLI shims, and
// managed skills. $JAXOS_HOME is preserved unless uopts.Purge is true.
func Uninstall(ctx context.Context, plan *Plan, opts Options, uopts UninstallOptions) error {
	if plan == nil {
		plan = &Plan{}
	}
	guard := newGuard(opts)
	if err := validateUninstallInputs(guard, opts, uopts); err != nil {
		return err
	}
	if err := uninstallSystemd(ctx, plan, guard, opts); err != nil {
		return err
	}
	if err := UninstallHooks(plan, opts); err != nil {
		return err
	}
	if err := uninstallShims(plan, guard, opts); err != nil {
		return err
	}
	if err := uninstallSkills(plan, guard, opts); err != nil {
		return err
	}
	return uninstallState(plan, guard, opts, uopts)
}

func validateUninstallInputs(guard *guard, opts Options, uopts UninstallOptions) error {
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
	if uopts.Purge {
		if err := validatePurgeTarget(guard, opts); err != nil {
			return err
		}
	}
	return nil
}

func validatePurgeTarget(guard *guard, opts Options) error {
	jaxosHome := filepath.Clean(opts.JaxosHome)
	userHome := filepath.Clean(opts.UserHome)
	if !filepath.IsAbs(jaxosHome) || jaxosHome == string(filepath.Separator) || jaxosHome == "/" || jaxosHome == "." {
		return fmt.Errorf("%w: refusing to purge %s", ErrUnsafePath, opts.JaxosHome)
	}
	if jaxosHome == userHome || containsPath(userHome, jaxosHome) {
		return fmt.Errorf("%w: refusing to purge user home or ancestor %s", ErrUnsafePath, opts.JaxosHome)
	}
	if err := guard.checkComponents(jaxosHome); err != nil {
		return err
	}
	info, err := os.Lstat(jaxosHome)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("%w: symlinked state directory %s", ErrUnsafePath, jaxosHome)
	}
	if !info.IsDir() {
		return fmt.Errorf("%w: state path is not a directory %s", ErrUnsafePath, jaxosHome)
	}
	return nil
}

func uninstallSystemd(ctx context.Context, plan *Plan, guard *guard, opts Options) error {
	systemdDir := filepath.Join(opts.UserHome, ".config", "systemd", "user")
	if err := guard.checkComponents(systemdDir); err != nil {
		return err
	}

	run := runner(opts)
	removedAny := false

	servicePath := filepath.Join(systemdDir, "jaxos.service")
	if ok, err := removeSystemdUnit(ctx, plan, run, servicePath, "jaxos.service", true); err != nil {
		return err
	} else if ok {
		removedAny = true
	}

	for _, timer := range legacyTimers {
		timerPath := filepath.Join(systemdDir, timer)
		if ok, err := removeSystemdUnit(ctx, plan, run, timerPath, timer, true); err != nil {
			return err
		} else if ok {
			removedAny = true
		}
		svcName := strings.TrimSuffix(timer, ".timer") + ".service"
		svcPath := filepath.Join(systemdDir, svcName)
		if ok, err := removeSystemdUnit(ctx, plan, run, svcPath, svcName, false); err != nil {
			return err
		} else if ok {
			removedAny = true
		}
	}

	if !removedAny {
		return nil
	}
	if plan.DryRun {
		plan.Add("systemd", "systemctl --user daemon-reload", "would-run")
		return nil
	}
	res := run(ctx, "systemctl", "--user", "daemon-reload")
	if res.Err != nil && !isExpectedSystemctlErr(res) {
		plan.Warn(fmt.Sprintf("systemd: daemon-reload failed: %v", res.Err))
	}
	plan.Add("systemd", "systemctl --user daemon-reload", "ran")
	return nil
}

func removeSystemdUnit(ctx context.Context, plan *Plan, run CmdRunner, path, unitName string, disable bool) (bool, error) {
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		plan.Warn(fmt.Sprintf("systemd: %s is not a regular file; leaving untouched", path))
		plan.Add("systemd", path, "keep (not a regular file)")
		return false, nil
	}
	if plan.DryRun {
		if disable {
			plan.Add("systemd", "systemctl --user disable --now "+unitName, "would-run")
		}
		plan.Add("systemd", path, "remove")
		return true, nil
	}
	if disable {
		res := run(ctx, "systemctl", "--user", "disable", "--now", unitName)
		if res.Err != nil && !isExpectedSystemctlErr(res) {
			plan.Warn(fmt.Sprintf("systemd: disable %s failed: %v", unitName, res.Err))
		}
		plan.Add("systemd", "systemctl --user disable --now "+unitName, "ran")
	}
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return false, err
	}
	plan.Add("systemd", path, "remove")
	return true, nil
}

func isExpectedSystemctlErr(res CmdResult) bool {
	if res.Err == nil {
		return true
	}
	msg := strings.ToLower(res.Stderr + " " + res.Stdout + " " + res.Err.Error())
	for _, needle := range []string{
		"not loaded",
		"does not exist",
		"no such file",
		"failed to connect to bus",
		"could not connect to bus",
		"not been booted with systemd",
		"inactive",
		"executable file not found",
	} {
		if strings.Contains(msg, needle) {
			return true
		}
	}
	return false
}

func uninstallShims(plan *Plan, guard *guard, opts Options) error {
	shimDir := filepath.Join(opts.UserHome, ".local", "bin")
	if err := guard.checkComponents(shimDir); err != nil {
		return err
	}
	resolvedJaxosBin := ""
	if bin, err := guard.jaxosBinary(opts); err == nil && bin != "" {
		resolvedJaxosBin = filepath.Clean(bin)
	}
	for _, name := range shimNames {
		path := filepath.Join(shimDir, name)
		info, err := os.Lstat(path)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if info.Mode()&os.ModeSymlink == 0 {
			plan.Warn(fmt.Sprintf("shim: %s is not a symlink; leaving untouched", path))
			plan.Add("shim", path, "keep (not a symlink)")
			continue
		}
		target, err := os.Readlink(path)
		if err != nil {
			return err
		}
		var resolved string
		if r, resolveErr := filepath.EvalSymlinks(path); resolveErr == nil {
			resolved = filepath.Clean(r)
		} else if !filepath.IsAbs(target) {
			resolved = filepath.Clean(filepath.Join(shimDir, target))
		} else {
			resolved = filepath.Clean(target)
		}
		isJaxos := filepath.Base(target) == "jaxos" ||
			filepath.Base(resolved) == "jaxos" ||
			(resolvedJaxosBin != "" && resolved == resolvedJaxosBin)
		if !isJaxos {
			plan.Warn(fmt.Sprintf("shim: %s points to %s (not jaxos); leaving untouched", path, target))
			plan.Add("shim", path, "keep (unrelated symlink)")
			continue
		}
		if plan.DryRun {
			plan.Add("shim", path, "remove")
			continue
		}
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		plan.Add("shim", path, "remove")
	}
	return nil
}

func uninstallSkills(plan *Plan, guard *guard, opts Options) error {
	for _, root := range skillRoots {
		skillsRoot := filepath.Join(opts.UserHome, root)
		if err := guard.checkComponents(skillsRoot); err != nil {
			return err
		}
		rootInfo, err := os.Lstat(skillsRoot)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if !rootInfo.IsDir() {
			plan.Warn(fmt.Sprintf("skill: %s is not a directory; leaving untouched", skillsRoot))
			continue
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
				plan.Warn(fmt.Sprintf("skill: %s is a symlink; leaving untouched", skillDir))
				plan.Add("skill", skillDir, "keep (symlink)")
				continue
			}
			if !fi.IsDir() {
				plan.Warn(fmt.Sprintf("skill: %s is not a directory; leaving untouched", skillDir))
				plan.Add("skill", skillDir, "keep (not a directory)")
				continue
			}
			skillFile := filepath.Join(skillDir, "SKILL.md")
			sfi, err := os.Lstat(skillFile)
			if errors.Is(err, os.ErrNotExist) {
				plan.Warn(fmt.Sprintf("skill: %s has no SKILL.md; leaving untouched", skillDir))
				plan.Add("skill", skillDir, "keep (missing SKILL.md)")
				continue
			}
			if err != nil {
				return err
			}
			if sfi.Mode()&os.ModeSymlink != 0 || !sfi.Mode().IsRegular() {
				plan.Warn(fmt.Sprintf("skill: %s is not a regular file; leaving untouched", skillFile))
				plan.Add("skill", skillDir, "keep (unsafe SKILL.md)")
				continue
			}
			if plan.DryRun {
				plan.Add("skill", skillDir, "remove")
				continue
			}
			if err := os.RemoveAll(skillDir); err != nil {
				return err
			}
			plan.Add("skill", skillDir, "remove")
		}
	}
	return nil
}

func uninstallState(plan *Plan, guard *guard, opts Options, uopts UninstallOptions) error {
	if !uopts.Purge {
		plan.Add("state", opts.JaxosHome, "preserved (pass --purge to delete)")
		return nil
	}
	if err := validatePurgeTarget(guard, opts); err != nil {
		return err
	}
	if _, err := os.Lstat(opts.JaxosHome); errors.Is(err, os.ErrNotExist) {
		plan.Add("state", opts.JaxosHome, "not found")
		return nil
	} else if err != nil {
		return err
	}
	if plan.DryRun {
		plan.Add("state", opts.JaxosHome, "purge")
		return nil
	}
	if err := os.RemoveAll(opts.JaxosHome); err != nil {
		return err
	}
	plan.Add("state", opts.JaxosHome, "purged")
	return nil
}
