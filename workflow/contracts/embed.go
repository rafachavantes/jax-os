package contracts

import "embed"

// Files embeds workflow/contracts/*.md so standalone jaxos binaries can
// assemble reviewer and builder prompts without a source checkout on disk.
//
//go:embed *.md
var Files embed.FS
