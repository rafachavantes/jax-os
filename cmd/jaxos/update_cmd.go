package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"runtime"
	"strings"

	"github.com/rafachavantes/jax-os/internal/setup"
	"github.com/rafachavantes/jax-os/internal/update"
)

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
	printUpdateCard(opts.Stdout, setup.NewCommandStyles(opts.IsTTY), result)
	return result.ExitCode
}

func printUpdateCard(w io.Writer, styles setup.CommandStyles, result update.UpdateResult) {
	if w == nil {
		return
	}
	var b strings.Builder
	b.WriteString(styles.Title.Render("JAX OS  ·  Update"))
	b.WriteString("\n\n")
	if result.Status != "" {
		b.WriteString("  " + styles.Ink.Render("status: ") + styles.Accent.Render(result.Status) + "\n")
	}
	if result.Code != "" {
		b.WriteString("  " + styles.Warning.Render("error: ") + styles.Ink.Render(result.Code) + "\n")
	}
	if result.PreviousVersion != "" {
		b.WriteString("  " + styles.Muted.Render("previous: ") + styles.Ink.Render(result.PreviousVersion) + "\n")
	}
	if result.TargetVersion != "" {
		b.WriteString("  " + styles.Muted.Render("target:   ") + styles.Ink.Render(result.TargetVersion) + "\n")
	}
	if result.SHA256 != "" {
		b.WriteString("  " + styles.Muted.Render("sha256:   ") + styles.Ink.Render(result.SHA256+"…") + "\n")
	}
	if result.SkillsSync != "" {
		b.WriteString("  " + styles.Muted.Render("skills:   ") + styles.Ink.Render(result.SkillsSync) + "\n")
	}
	if result.ServiceRestart != "" {
		b.WriteString("  " + styles.Muted.Render("service:  ") + styles.Ink.Render(result.ServiceRestart) + "\n")
	}
	if result.ServiceExecPath != "" {
		b.WriteString("  " + styles.Muted.Render("exec:     ") + styles.Ink.Render(result.ServiceExecPath) + "\n")
	}
	for _, hint := range result.Hints {
		b.WriteString("  " + styles.Warning.Render("hint: ") + styles.Ink.Render(hint) + "\n")
	}
	_, _ = fmt.Fprintln(w, styles.Card.Render(b.String()))
}
