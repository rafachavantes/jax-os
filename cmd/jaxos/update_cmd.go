package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/rafachavantes/jax-os/internal/setup"
	"github.com/rafachavantes/jax-os/internal/update"
)

type updateStyles struct {
	card    lipgloss.Style
	title   lipgloss.Style
	ink     lipgloss.Style
	muted   lipgloss.Style
	warning lipgloss.Style
	accent  lipgloss.Style
}

func newUpdateStyles(colorize bool) updateStyles {
	if !colorize || os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb" {
		plain := lipgloss.NewStyle()
		bold := lipgloss.NewStyle().Bold(true)
		return updateStyles{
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
	return updateStyles{
		card:    lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(terracotta).Padding(1, 2),
		title:   lipgloss.NewStyle().Bold(true).Foreground(terracotta),
		ink:     lipgloss.NewStyle().Foreground(warmInk),
		muted:   lipgloss.NewStyle().Foreground(muted),
		warning: lipgloss.NewStyle().Bold(true).Foreground(warning),
		accent:  lipgloss.NewStyle().Bold(true).Foreground(terracotta),
	}
}

type updateRunner interface {
	Run(ctx context.Context, opts update.RunOptions) update.UpdateResult
}

var updateRunnerFactory = func(opts update.UpdaterOptions) updateRunner {
	return update.NewUpdater(opts)
}

func runUpdateCLI(argv0 string, args []string, opts setup.Options) int {
	fs := flag.NewFlagSet("update", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	check := fs.Bool("check", false, "check for a newer release without installing")
	noRestart := fs.Bool("no-restart", false, "skip jaxos.service restart")
	force := fs.Bool("force", false, "reinstall the same version or overwrite a dev build")
	home := fs.String("home", "", "override $JAXOS_HOME")
	jsonOut := fs.Bool("json", false, "machine-readable output")
	if err := fs.Parse(args); err != nil {
		cliLine(opts.Stderr, "jaxos update: %v", err)
		return 2
	}
	if fs.NArg() > 0 {
		cliLine(opts.Stderr, "jaxos update: unexpected argument %q", fs.Arg(0))
		return 2
	}
	jaxosHome := opts.JaxosHome
	if *home != "" {
		jaxosHome = *home
	}

	runner := updateRunnerFactory(update.UpdaterOptions{
		GOOS:           runtime.GOOS,
		GOARCH:         runtime.GOARCH,
		Argv0:          argv0,
		CurrentVersion: version,
		JaxosHome:      jaxosHome,
	})
	result := runner.Run(context.Background(), update.RunOptions{
		Check:     *check,
		Force:     *force,
		NoRestart: *noRestart,
	})

	if *jsonOut {
		if result.ExitCode != 0 {
			message := result.Code
			if message == "" {
				message = "update-failed"
			}
			writeSetupJSON(opts.Stdout, setupJSONEnvelope{OK: false, Code: message, Error: message, Data: result})
		} else {
			writeSetupJSON(opts.Stdout, setupJSONEnvelope{OK: true, Data: result})
		}
		return result.ExitCode
	}
	printUpdateCard(opts.Stdout, newUpdateStyles(opts.IsTTY), result)
	return result.ExitCode
}

func printUpdateCard(w io.Writer, styles updateStyles, result update.UpdateResult) {
	if w == nil {
		return
	}
	var b strings.Builder
	b.WriteString(styles.title.Render("JAX OS  ·  Update"))
	b.WriteString("\n\n")
	if result.Status != "" {
		b.WriteString("  " + styles.ink.Render("status: ") + styles.accent.Render(result.Status) + "\n")
	}
	if result.Code != "" {
		b.WriteString("  " + styles.warning.Render("error: ") + styles.ink.Render(result.Code) + "\n")
	}
	if result.PreviousVersion != "" {
		b.WriteString("  " + styles.muted.Render("previous: ") + styles.ink.Render(result.PreviousVersion) + "\n")
	}
	if result.TargetVersion != "" {
		b.WriteString("  " + styles.muted.Render("target:   ") + styles.ink.Render(result.TargetVersion) + "\n")
	}
	if result.SHA256 != "" {
		b.WriteString("  " + styles.muted.Render("sha256:   ") + styles.ink.Render(result.SHA256+"…") + "\n")
	}
	if result.SkillsSync != "" {
		b.WriteString("  " + styles.muted.Render("skills:   ") + styles.ink.Render(result.SkillsSync) + "\n")
	}
	if result.ServiceRestart != "" {
		b.WriteString("  " + styles.muted.Render("service:  ") + styles.ink.Render(result.ServiceRestart) + "\n")
	}
	if result.ServiceExecPath != "" {
		b.WriteString("  " + styles.muted.Render("exec:     ") + styles.ink.Render(result.ServiceExecPath) + "\n")
	}
	for _, hint := range result.Hints {
		b.WriteString("  " + styles.warning.Render("hint: ") + styles.ink.Render(hint) + "\n")
	}
	_, _ = fmt.Fprintln(w, styles.card.Render(b.String()))
}
