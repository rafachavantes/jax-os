package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/rafachavantes/jax-os/internal/setup"
)

type setupJSONEnvelope struct {
	OK    bool   `json:"ok"`
	Data  any    `json:"data,omitempty"`
	Error string `json:"error,omitempty"`
	Code  string `json:"code,omitempty"`
}

func cliLine(w io.Writer, format string, args ...any) {
	if w == nil {
		return
	}
	_, _ = fmt.Fprintf(w, format+"\n", args...)
}

func runSetupCLI(args []string, opts setup.Options) int {
	fs := flag.NewFlagSet("setup", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	check := fs.Bool("check", false, "read-only preflight audit")
	nonInteractive := fs.Bool("non-interactive", false, "headless install")
	yes := fs.Bool("yes", false, "assume yes for a headless install")
	configPath := fs.String("config", "", "strict JSON answers file")
	dryRun := fs.Bool("dry-run", false, "print the plan without writing")
	home := fs.String("home", "", "override $JAXOS_HOME")
	jsonOut := fs.Bool("json", false, "machine-readable output")
	syncSkills := fs.Bool("sync-skills", false, "sync embedded workflow skills only")
	if err := fs.Parse(args); err != nil {
		cliLine(opts.Stderr, "jaxos setup: %v", err)
		return 2
	}
	if fs.NArg() > 0 {
		cliLine(opts.Stderr, "jaxos setup: unexpected argument %q", fs.Arg(0))
		return 2
	}
	if *home != "" {
		opts.JaxosHome = *home
	}
	if *syncSkills {
		if *check {
			cliLine(opts.Stderr, "jaxos setup: --check cannot be combined with --sync-skills")
			return 2
		}
		plan := &setup.Plan{DryRun: *dryRun}
		if err := setup.SyncSkills(plan, opts); err != nil {
			if *jsonOut {
				writeSetupJSON(opts.Stdout, setupJSONEnvelope{OK: false, Code: "setup-failed", Error: err.Error()})
			} else {
				cliLine(opts.Stderr, "jaxos setup: %v", err)
			}
			return 1
		}
		for _, warning := range plan.Warnings {
			cliLine(opts.Stderr, "warning: %s", warning)
		}
		if *jsonOut {
			writeSetupJSON(opts.Stdout, setupJSONEnvelope{OK: true, Data: map[string]any{"plan": plan.Lines()}})
			return 0
		}
		for _, line := range plan.Lines() {
			cliLine(opts.Stdout, "%s", line)
		}
		return 0
	}
	headless := *nonInteractive || *yes || *check || *dryRun
	if !headless && !opts.IsTTY {
		cliLine(opts.Stderr, "jaxos setup: stdin is not a TTY; pass --non-interactive, --yes, --check or --dry-run")
		return 1
	}

	cfg, err := loadSetupConfig(*configPath, opts)
	if err != nil {
		return setupFailure(opts, *jsonOut, err)
	}

	if *check {
		preflight := setup.RunPreflight(context.Background(), opts, cfg)
		if *jsonOut {
			writeSetupJSON(opts.Stdout, setupJSONEnvelope{OK: preflight.ExitCode() == 0, Data: preflight})
		} else {
			printPreflight(opts.Stdout, preflight)
		}
		return preflight.ExitCode()
	}

	if !headless {
		code, err := setup.RunWizard(opts, cfg)
		if err != nil {
			cliLine(opts.Stderr, "jaxos setup: %v", err)
		}
		return code
	}

	plan := &setup.Plan{DryRun: *dryRun}
	applyErr := setup.Apply(context.Background(), plan, opts, cfg)
	for _, warning := range plan.Warnings {
		cliLine(opts.Stderr, "warning: %s", warning)
	}
	if applyErr != nil {
		if *jsonOut {
			writeSetupJSON(opts.Stdout, setupJSONEnvelope{OK: false, Code: "setup-failed", Error: applyErr.Error()})
		} else {
			cliLine(opts.Stderr, "jaxos setup: %v", applyErr)
		}
		return 1
	}

	var card setup.DoctorCard
	if !*dryRun {
		preflight := setup.RunPreflight(context.Background(), opts, cfg)
		card = setup.BuildDoctor(opts, cfg, preflight)
	}
	if *jsonOut {
		writeSetupJSON(opts.Stdout, setupJSONEnvelope{OK: true, Data: map[string]any{
			"plan":      plan.Lines(),
			"doctor":    card.Lines,
			"tailscale": card,
		}})
		return 0
	}
	for _, line := range plan.Lines() {
		cliLine(opts.Stdout, "%s", line)
	}
	if *dryRun {
		return 0
	}
	cliLine(opts.Stdout, "\nDoctor:")
	for _, line := range card.Lines {
		cliLine(opts.Stdout, "%s", line)
	}
	cliLine(opts.Stdout, "\nTailscale connect card:")
	cliLine(opts.Stdout, "%s", card.ServeCommand)
	cliLine(opts.Stdout, "%s", card.ConnectURL)
	return 0
}

func setupFailure(opts setup.Options, jsonOut bool, err error) int {
	if jsonOut {
		writeSetupJSON(opts.Stdout, setupJSONEnvelope{OK: false, Code: "invalid-config", Error: err.Error()})
	} else {
		cliLine(opts.Stderr, "jaxos setup: %v", err)
	}
	return 1
}

func loadSetupConfig(path string, opts setup.Options) (setup.Config, error) {
	if path == "" {
		cfg := setup.DefaultConfig(opts.UserHome)
		if err := cfg.Normalize(opts); err != nil {
			return setup.Config{}, err
		}
		return cfg, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return setup.Config{}, fmt.Errorf("config: %w", err)
	}
	return setup.DecodeConfig(raw, opts)
}

func printPreflight(w io.Writer, preflight setup.Preflight) {
	for _, check := range preflight.Checks {
		line := fmt.Sprintf("[%s] %s", check.Status, check.Name)
		if check.Detail != "" {
			line += " — " + check.Detail
		}
		if check.Status != setup.StatusPass && check.Hint != "" {
			line += " (" + check.Hint + ")"
		}
		cliLine(w, "%s", line)
	}
	if preflight.TailnetHost != "" {
		cliLine(w, "tailnet: %s", preflight.TailnetHost)
	}
}

func writeSetupJSON(w io.Writer, envelope setupJSONEnvelope) {
	encoder := json.NewEncoder(w)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(envelope)
}
