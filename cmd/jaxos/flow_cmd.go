package main

import "github.com/rafachavantes/jax-os/internal/flow"

func runFlowCLI(argv []string) int {
	return flow.RunCLI(argv, flow.DefaultEnv())
}
