package hooks

import "embed"

// FS embeds the canonical harness hook definitions used by `jaxos setup`.
//
//go:embed *.example.json
var FS embed.FS
