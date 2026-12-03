package templates

import "embed"

// GlobalRulesFS embeds the bundled starter templates for global rules so
// the jaxos binary stays self-contained and single-source with workflow/templates.
//
//go:embed global-rules/*.md
var GlobalRulesFS embed.FS
