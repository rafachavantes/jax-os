package main

import (
	"github.com/rafachavantes/jax-os/internal/jinit"
)

func runInitCLI(args []string) int {
	return jinit.Run(args, jinit.Options{})
}
