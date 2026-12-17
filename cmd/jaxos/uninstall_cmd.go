package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"io"
	"strings"

	"github.com/rafachavantes/jax-os/internal/setup"
)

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
	styles := setup.NewCommandStyles(opts.IsTTY)

	if opts.IsTTY && !headless {
		cliLine(opts.Stdout, "%s", renderUninstallPreviewCard(styles, opts, uopts))
		if !confirmUninstall(opts.Stdin, opts.Stdout, styles) {
			if *jsonOut {
				writeUninstallJSON(opts.Stdout, setupJSONEnvelope{OK: false, Code: "cancelled", Error: "uninstall cancelled"})
			} else {
				cliLine(opts.Stdout, "%s", styles.Muted.Render("Cancelled — nothing was removed."))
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

func renderUninstallPreviewCard(styles setup.CommandStyles, opts setup.Options, uopts setup.UninstallOptions) string {
	var b strings.Builder
	b.WriteString(styles.Title.Render("JAX OS  ·  Uninstall"))
	b.WriteString("\n\n")
	b.WriteString(styles.Ink.Render("The following Jax OS components will be removed:"))
	b.WriteString("\n")
	items := []string{
		"Systemd user service (jaxos.service) & legacy timers",
		"CLI shims (~/.local/bin/{jaxflow, jaxflow-hook, jax-init})",
		"Jax OS harness hooks (Claude, Codex, Antigravity — user hooks preserved, .bak-* saved)",
		"Managed skills (9 directories in ~/.claude, ~/.codex, ~/.agents)",
	}
	for _, item := range items {
		b.WriteString("  " + styles.Accent.Render("•") + " " + styles.Ink.Render(item) + "\n")
	}
	b.WriteString("\n")
	if uopts.Purge {
		b.WriteString(styles.Warning.Render("State directory WILL BE PURGED: ") + styles.Ink.Render(opts.JaxosHome))
		b.WriteString("\n")
		b.WriteString(styles.Muted.Render("  Database (jaxos.db), .env secrets, and settings.json will be permanently deleted."))
	} else {
		b.WriteString(styles.Warning.Render("State directory preserved: ") + styles.Ink.Render(opts.JaxosHome))
		b.WriteString("\n")
		b.WriteString(styles.Muted.Render("  Pass --purge to also delete jaxos.db, .env, and settings.json."))
	}
	return styles.Card.Render(b.String())
}

func renderUninstallSummaryCard(styles setup.CommandStyles, plan *setup.Plan, result setup.UninstallResult) string {
	var b strings.Builder
	b.WriteString(styles.Title.Render("JAX OS  ·  Uninstall Complete"))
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
			b.WriteString("  " + styles.Accent.Render("✓") + " " + styles.Ink.Render(line) + "\n")
		}
		b.WriteString("\n")
	}
	if result.Purge {
		b.WriteString(styles.Warning.Render("State purged: ") + styles.Ink.Render(result.JaxosHome) + "\n")
	} else {
		b.WriteString(styles.Warning.Render("State preserved: ") + styles.Ink.Render(result.JaxosHome) + "\n")
		b.WriteString(styles.Muted.Render("  Re-run with --purge to remove database, .env, and settings.") + "\n")
	}
	if result.RemoveBinaryCommand != "" {
		b.WriteString("\n")
		b.WriteString(styles.Muted.Render("Remove binary manually if desired: ") + styles.Ink.Render(result.RemoveBinaryCommand))
	}
	return styles.Card.Render(b.String())
}

func confirmUninstall(in io.Reader, out io.Writer, styles setup.CommandStyles) bool {
	if out != nil {
		_, _ = fmt.Fprint(out, styles.Warning.Render("Proceed with uninstall? [y/N]: "))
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
