package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

func parseRebuildWorkflowConfig(args []string) (string, error) {
	fs := flag.NewFlagSet("rebuild-workflow", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	home := fs.String("home", "", "Jax OS state directory")
	if err := fs.Parse(args); err != nil {
		return "", err
	}
	if fs.NArg() != 0 {
		return "", fmt.Errorf("unexpected argument %q", fs.Arg(0))
	}
	return *home, nil
}

func runRebuildWorkflowCLI(args []string) int {
	home, err := parseRebuildWorkflowConfig(args)
	if err != nil {
		fmt.Fprintln(os.Stderr, "jaxos rebuild-workflow:", err)
		return 2
	}
	userHome, err := os.UserHomeDir()
	if err != nil {
		fmt.Fprintln(os.Stderr, "jaxos rebuild-workflow:", db.ErrRebuildFailed)
		return 1
	}
	jaxosHome := core.JaxosHome(home, envValue(os.LookupEnv, "JAXOS_HOME"), userHome)
	path := filepath.Join(jaxosHome, "jaxos.db")
	counts, err := db.RebuildWorkflowState(context.Background(), path, time.Now())
	if err != nil {
		fmt.Fprintln(os.Stderr, "jaxos rebuild-workflow:", err)
		return 1
	}
	fmt.Printf("rebuilt workflow state: runs=%d sessions=%d\n", counts.Runs, counts.Sessions)
	return 0
}
