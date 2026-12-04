package setup

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unicode"
)

var legacyTimers = []string{"jaxos-metrics.timer", "jaxos-usage.timer", "jaxos-workflow-poll.timer"}

func systemdUnit(bin string, port int, home string) ([]byte, error) {
	if err := unitValue("jaxos binary", bin); err != nil {
		return nil, err
	}
	if err := unitValue("jaxos home", home); err != nil {
		return nil, err
	}
	execBin := escapeSystemdQuoted(bin)
	execHome := escapeSystemdExecArg(home)
	envHome := escapeSystemdQuoted(home)
	unit := "[Unit]\n" +
		"Description=Jax OS cockpit\n" +
		"After=network-online.target\n" +
		"\n" +
		"[Service]\n" +
		"Type=simple\n" +
		"ExecStart=\"" + execBin + "\" serve --host 127.0.0.1 --port " + strconv.Itoa(port) + " --home \"" + execHome + "\" --workers\n" +
		"Environment=\"PORT=" + strconv.Itoa(port) + "\"\n" +
		"Environment=\"JAXOS_HOME=" + envHome + "\"\n" +
		"Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin:/snap/bin\n" +
		"Restart=always\n" +
		"RestartSec=3\n" +
		"\n" +
		"[Install]\n" +
		"WantedBy=default.target\n"
	return []byte(unit), nil
}

func unitValue(name, value string) error {
	if value == "" {
		return fmt.Errorf("setup-refused: %s is empty", name)
	}
	for _, r := range value {
		if unicode.IsControl(r) {
			return fmt.Errorf("setup-refused: %s contains a control character", name)
		}
	}
	return nil
}

func escapeSystemdQuoted(value string) string {
	return strings.NewReplacer(
		`\`, `\\`,
		`"`, `\"`,
		`%`, `%%`,
	).Replace(value)
}

func escapeSystemdExecArg(value string) string {
	return strings.NewReplacer(
		`\`, `\\`,
		`"`, `\"`,
		`%`, `%%`,
		`$`, `$$`,
	).Replace(value)
}

func applySystemd(ctx context.Context, plan *Plan, guard *guard, opts Options, cfg Config) error {
	bin, err := guard.jaxosBinary(opts)
	if err != nil {
		return err
	}
	unit, err := systemdUnit(bin, cfg.Port, opts.JaxosHome)
	if err != nil {
		return err
	}
	path := filepath.Join(opts.UserHome, ".config", "systemd", "user", "jaxos.service")
	existing, err := guard.readNoSymlink(path)
	existed := true
	if errors.Is(err, os.ErrNotExist) {
		existed = false
	} else if err != nil {
		return err
	}
	if existed && string(existing) == string(unit) {
		plan.Add("systemd", path, "keep")
	} else if plan.DryRun {
		if existed {
			plan.Add("systemd", path, "update")
		} else {
			plan.Add("systemd", path, "create")
		}
	} else {
		if err := guard.ensureDir(filepath.Dir(path), 0o755); err != nil {
			return err
		}
		if existed {
			if backup, err := guard.backupFile(path); err != nil {
				return err
			} else if backup != "" {
				plan.Add("backup", backup, "systemd")
			}
		}
		if err := guard.atomicReplace(path, unit, 0o644); err != nil {
			return err
		}
		if existed {
			plan.Add("systemd", path, "update")
		} else {
			plan.Add("systemd", path, "create")
		}
	}
	if plan.DryRun {
		for _, timer := range legacyTimers {
			plan.Add("systemd", "systemctl --user disable --now "+timer, "if active (legacy)")
		}
		plan.Add("systemd", "systemctl --user daemon-reload", "would-run")
		plan.Add("systemd", "systemctl --user enable jaxos.service", "would-run")
		plan.Add("systemd", "systemctl --user restart jaxos.service", "would-run")
		return nil
	}

	run := runner(opts)
	for _, timer := range legacyTimers {
		state := run(ctx, "systemctl", "--user", "is-active", timer)
		if strings.TrimSpace(state.Stdout) != "active" {
			continue
		}
		if result := run(ctx, "systemctl", "--user", "disable", "--now", timer); result.Err != nil {
			return fmt.Errorf("setup: disable %s: %w", timer, result.Err)
		}
		plan.Add("systemd", "systemctl --user disable --now "+timer, "legacy")
	}
	if result := run(ctx, "systemctl", "--user", "daemon-reload"); result.Err != nil {
		return fmt.Errorf("setup: daemon-reload: %w", result.Err)
	}
	plan.Add("systemd", "systemctl --user daemon-reload", "ran")
	if result := run(ctx, "systemctl", "--user", "enable", "jaxos.service"); result.Err != nil {
		return fmt.Errorf("setup: enable jaxos.service: %w", result.Err)
	}
	plan.Add("systemd", "systemctl --user enable jaxos.service", "ran")
	if result := run(ctx, "systemctl", "--user", "restart", "jaxos.service"); result.Err != nil {
		return fmt.Errorf("setup: restart jaxos.service: %w", result.Err)
	}
	plan.Add("systemd", "systemctl --user restart jaxos.service", "ran")
	return nil
}
