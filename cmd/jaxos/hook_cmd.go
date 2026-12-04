package main

import (
	"github.com/rafachavantes/jax-os/internal/hook"
)

func runHookCLI(args []string) int {
	return hook.Run(args, hook.Options{})
}
