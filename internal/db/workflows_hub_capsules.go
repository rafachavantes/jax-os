package db

import "strings"

func paneAgentFilterFor(alias string) string {
	columns := []string{"codex-stop", "codex-permission", "codex-userprompt", "codex-toolused", "codex-subagentstart", "codex-subagentstop"}
	quoted := make([]string, 0, len(columns))
	for _, value := range columns {
		quoted = append(quoted, "'"+value+"'")
	}
	return alias + "emitter NOT IN ('jaxos', " + strings.Join(quoted, ", ") + ")"
}
