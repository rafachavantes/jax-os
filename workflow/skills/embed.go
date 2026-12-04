package skills

import "embed"

// FS embeds the workflow skills so the jaxos binary can install them without
// a git checkout.
//
//go:embed */SKILL.md
var FS embed.FS
