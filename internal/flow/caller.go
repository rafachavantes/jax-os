package flow

import (
	"fmt"

	"github.com/rafachavantes/jax-os/internal/core"
)

// HubCaps mirrors scripts/jaxflow_common.py HUB_CAPS (drift-checked against
// src/lib/workflow.ts LIMITS).
var HubCaps = map[string]int{
	"verify": 500, "build": 500, "phase": 64, "target": 512,
	"callerSession": 128, "callerPane": 128, "model": 384, "effort": 64,
	"session": 80, "repo": 200,
}

var capLabels = map[string]string{"callerSession": "caller-session", "callerPane": "caller-pane"}

const longCmdHint = "hint: move long commands into a package.json script and pass the script (e.g. pnpm run verify)"

var callerSessionVar = map[string]string{
	"claude": "CLAUDE_CODE_SESSION_ID",
	"codex":  "CODEX_THREAD_ID",
	"agy":    "ANTIGRAVITY_CONVERSATION_ID",
	"jaxos":  "JAXOS_CALLER_SESSION",
}

func ResolveCaller(lookup func(string) string, fromFlag string) (string, error) {
	if fromFlag != "" {
		return fromFlag, nil
	}
	var present []string
	if lookup("CLAUDECODE") != "" {
		present = append(present, "claude")
	}
	if lookup("CODEX_THREAD_ID") != "" {
		present = append(present, "codex")
	}
	if lookup("ANTIGRAVITY_AGENT") != "" || lookup("ANTIGRAVITY_CONVERSATION_ID") != "" {
		present = append(present, "agy")
	}
	if len(present) == 1 {
		return present[0], nil
	}
	return "", Refuse("caller-unknown")
}

func RequireCallerSession(lookup func(string) string, caller string) (string, error) {
	variable, ok := callerSessionVar[caller]
	if !ok {
		return "", Refuse("caller-unknown")
	}
	session := lookup(variable)
	if session == "" {
		return "", Refuse("caller-session-missing", "hint: set "+variable)
	}
	if caller == "agy" && !core.UUIDRe.MatchString(session) {
		return "", Refuse("caller-session-invalid", "hint: "+variable+" must be a UUID")
	}
	return session, nil
}

func CheckHubCaps(fields map[string]any) error {
	for name, value := range fields {
		cap, ok := HubCaps[name]
		if !ok {
			continue
		}
		s, isString := value.(string)
		if !isString {
			continue
		}
		if n := core.UTF16Len(s); n > cap {
			label := capLabels[name]
			if label == "" {
				label = name
			}
			hint := ""
			if name == "verify" || name == "build" {
				hint = longCmdHint
			}
			return Refuse(fmt.Sprintf("%s-too-long (%d > %d)", label, n, cap), hint)
		}
	}
	return nil
}
