package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/rafachavantes/jax-os/internal/setup"
)

type uninstallStyles struct {
	card    lipgloss.Style
	title   lipgloss.Style
	ink     lipgloss.Style
	muted   lipgloss.Style
	warning lipgloss.Style
	accent  lipgloss.Style
}

func newUninstallStyles(colorize bool) uninstallStyles {
	if !colorize || os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb" {
		plain := lipgloss.NewStyle()
		bold := lipgloss.NewStyle().Bold(true)
		return uninstallStyles{
			card:    lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).Padding(1, 2),
			title:   bold,
			ink:     plain,
			muted:   plain,
			warning: bold,
			accent:  bold,
		}
	}
	terracotta := lipgloss.Color("#E46C54")
	warmInk := lipgloss.Color("#F7F1EA")
	muted := lipgloss.Color("#8A7B6F")
	warning := lipgloss.Color("#E0A458")
	return uninstallStyles{
		card:    lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(terracotta).Padding(1, 2),
		title:   lipgloss.NewStyle().Bold(true).Foreground(terracotta),
		ink:     lipgloss.NewStyle().Foreground(warmInk),
		muted:   lipgloss.NewStyle().Foreground(muted),
		warning: lipgloss.NewStyle().Bold(true).Foreground(warning),
		accent:  lipgloss.NewStyle().Bold(true).Foreground(terracotta),
	}
}

func runUninstallCLI(args []string, opts setup.Options) int {
	fs := flag.NewFlagSet("uninstall", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	yes := fs.Bool("yes", false, "skip interactive confirmation")
	nonInteractive := fs.Bool("non-interactive", false, "skip interactive confirmation")
	purge := fs.Bool("purge", false, "also delete $JAXOS_HOME (database, .env, settings)")
	dryRun := fs.Bool("dry-run", false, "show planned removals without modifying anything")
	home := fs.String("home", "", "override $JAXOS_HOME")
	jsonOut := fs.Bool("json", false, "machine-readable JSON output")
	if err := fs.Parse(args); err != nil {
		cliLine(opts.Stderr, "jaxos uninstall: %v", err)
		return 2
	}
	if fs.NArg() > 0 {
		cliLine(opts.Stderr, "jaxos uninstall: unexpected argument %q", fs.Arg(0))
		return 2
	}
	if *home != "" {
		opts.JaxosHome = *home
	}

	headless := *nonInteractive || *yes || *dryRun
	if !headless && !opts.IsTTY {
		msg := "stdin is not a TTY; pass --yes, --non-interactive or --dry-run"
		if *jsonOut {
			writeUninstallJSON(opts.Stdout, setupJSONEnvelope{OK: false, Code: "non-interactive", Error: msg})
		} else {
			cliLine(opts.Stderr, "jaxos uninstall: %s", msg)
		}
		return 1
	}

	uopts := setup.UninstallOptions{Purge: *purge}
	styles := newUninstallStyles(opts.IsTTY)

	if opts.IsTTY && !headless {
		cliLine(opts.Stdout, "%s", renderUninstallPreviewCard(styles, opts, uopts))
		if !confirmUninstall(opts.Stdin, opts.Stdout, styles) {
			if *jsonOut {
				writeUninstallJSON(opts.Stdout, setupJSONEnvelope{OK: false, Code: "cancelled", Error: "uninstall cancelled"})
			} else {
				cliLine(opts.Stdout, "%s", styles.muted.Render("Cancelled — nothing was removed."))
			}
			return 0
		}
	}

	plan := &setup.Plan{DryRun: *dryRun}
	err := setup.Uninstall(context.Background(), plan, opts, uopts)
	if !*jsonOut {
		for _, warning := range plan.Warnings {
			cliLine(opts.Stderr, "warning: %s", warning)
		}
	}
	if err != nil {
		if *jsonOut {
			writeUninstallJSON(opts.Stdout, setupJSONEnvelope{OK: false, Code: "uninstall-failed", Error: err.Error()})
		} else {
			cliLine(opts.Stderr, "jaxos uninstall: %v", err)
		}
		return 1
	}

	result := setup.BuildUninstallResult(plan, opts, uopts)
	if *jsonOut {
		writeUninstallJSON(opts.Stdout, setupJSONEnvelope{OK: true, Data: result})
		return 0
	}
	if *dryRun {
		for _, line := range plan.Lines() {
			cliLine(opts.Stdout, "%s", line)
		}
		return 0
	}
	if opts.IsTTY {
		cliLine(opts.Stdout, "%s", renderUninstallSummaryCard(styles, plan, result))
		return 0
	}
	for _, line := range plan.Lines() {
		cliLine(opts.Stdout, "%s", line)
	}
	if result.RemoveBinaryCommand != "" {
		cliLine(opts.Stdout, "Remove binary manually if desired: %s", result.RemoveBinaryCommand)
	}
	return 0
}

func renderUninstallPreviewCard(styles uninstallStyles, opts setup.Options, uopts setup.UninstallOptions) string {
	var b strings.Builder
	b.WriteString(styles.title.Render("JAX OS  ·  Uninstall"))
	b.WriteString("\n\n")
	b.WriteString(styles.ink.Render("The following Jax OS components will be removed:"))
	b.WriteString("\n")
	items := []string{
		"Systemd user service (jaxos.service) & legacy timers",
		"CLI shims (~/.local/bin/{jaxflow, jaxflow-hook, jax-init})",
		"Jax OS harness hooks (Claude, Codex, Antigravity — user hooks preserved, .bak-* saved)",
		"Managed skills (9 directories in ~/.claude, ~/.codex, ~/.agents)",
	}
	for _, item := range items {
		b.WriteString("  " + styles.accent.Render("•") + " " + styles.ink.Render(item) + "\n")
	}
	b.WriteString("\n")
	if uopts.Purge {
		b.WriteString(styles.warning.Render("State directory WILL BE PURGED: ") + styles.ink.Render(opts.JaxosHome))
		b.WriteString("\n")
		b.WriteString(styles.muted.Render("  Database (jaxos.db), .env secrets, and settings.json will be permanently deleted."))
	} else {
		b.WriteString(styles.warning.Render("State directory preserved: ") + styles.ink.Render(opts.JaxosHome))
		b.WriteString("\n")
		b.WriteString(styles.muted.Render("  Pass --purge to also delete jaxos.db, .env, and settings.json."))
	}
	return styles.card.Render(b.String())
}

func renderUninstallSummaryCard(styles uninstallStyles, plan *setup.Plan, result setup.UninstallResult) string {
	var b strings.Builder
	b.WriteString(styles.title.Render("JAX OS  ·  Uninstall Complete"))
	b.WriteString("\n\n")
	if plan != nil && len(plan.Actions) > 0 {
		for _, action := range plan.Actions {
			if action.Kind == "state" {
				continue
			}
			line := action.Kind + ": " + action.Path
			if action.Detail != "" {
				line += " (" + action.Detail + ")"
			}
			b.WriteString("  " + styles.accent.Render("✓") + " " + styles.ink.Render(line) + "\n")
		}
		b.WriteString("\n")
	}
	if result.Purge {
		b.WriteString(styles.warning.Render("State purged: ") + styles.ink.Render(result.JaxosHome) + "\n")
	} else {
		b.WriteString(styles.warning.Render("State preserved: ") + styles.ink.Render(result.JaxosHome) + "\n")
		b.WriteString(styles.muted.Render("  Re-run with --purge to remove database, .env, and settings.") + "\n")
	}
	if result.RemoveBinaryCommand != "" {
		b.WriteString("\n")
		b.WriteString(styles.muted.Render("Remove binary manually if desired: ") + styles.ink.Render(result.RemoveBinaryCommand))
	}
	return styles.card.Render(b.String())
}

func confirmUninstall(in io.Reader, out io.Writer, styles uninstallStyles) bool {
	if out != nil {
		_, _ = fmt.Fprint(out, styles.warning.Render("Proceed with uninstall? [y/N]: "))
	}
	if in == nil {
		return false
	}
	scanner := bufio.NewScanner(in)
	if !scanner.Scan() {
		return false
	}
	answer := strings.ToLower(strings.TrimSpace(scanner.Text()))
	return answer == "y" || answer == "yes"
}

func writeUninstallJSON(w io.Writer, envelope setupJSONEnvelope) {
	if w == nil {
		return
	}
	writeSetupJSON(w, envelope)
}
