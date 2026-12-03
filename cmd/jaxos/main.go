package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"syscall"
)

func usage() {
	fmt.Fprintln(os.Stderr, `usage: jaxos <command> [flags]

Commands:
  serve    Start the loopback HTTP API server`)
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "serve":
		ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
		defer stop()
		if err := runServeCLI(ctx, os.Args[2:]); err != nil {
			fmt.Fprintln(os.Stderr, "jaxos:", err)
			os.Exit(1)
		}
	default:
		usage()
		os.Exit(2)
	}
}
