package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"

	"github.com/rafachavantes/jax-os/internal/setup"
)

var version = "dev"

func usage() {
	fmt.Fprintln(os.Stderr, `usage: jaxos <command> [flags]

Commands:
  serve      Start the loopback HTTP API server
  hook       Translate harness hook events
  init       Bootstrap a project baseline
  flow       Dispatch and inspect jaxflow runs
  setup      Install Jax OS interactively or headless
  uninstall  Remove Jax OS service, hooks, shims and skills
  update           Update jaxos to the latest GitHub release
  rebuild-workflow Rebuild workflow state offline from retained evidence
  version          Print the jaxos version`)
}

func main() {
	os.Exit(runMain(os.Args))
}

func runMain(argv []string) int {
	switch filepath.Base(argv[0]) {
	case "jaxflow-hook":
		return runHookCLI(argv[1:])
	case "jax-init":
		return runInitCLI(argv[1:])
	case "jaxflow":
		return runFlowCLI(argv[1:])
	}
	if len(argv) < 2 {
		usage()
		return 2
	}
	switch argv[1] {
	case "serve":
		ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
		defer stop()
		if err := runServeCLI(ctx, argv[2:]); err != nil {
			fmt.Fprintln(os.Stderr, "jaxos:", err)
			return 1
		}
		return 0
	case "hook":
		return runHookCLI(argv[2:])
	case "init":
		return runInitCLI(argv[2:])
	case "flow":
		return runFlowCLI(argv[2:])
	case "setup":
		return runSetupCLI(argv[2:], setup.DefaultOptions())
	case "uninstall":
		return runUninstallCLI(argv[2:], setup.DefaultOptions())
	case "update":
		return runUpdateCLI(argv[0], argv[2:], setup.DefaultOptions())
	case "rebuild-workflow":
		return runRebuildWorkflowCLI(argv[2:])
	case "version", "--version":
		fmt.Println("jaxos " + version)
		return 0
	default:
		usage()
		return 2
	}
}
