package flow

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeClaudeSettings(t *testing.T, dir, command string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	raw := fmt.Sprintf(`{"hooks":{"PostToolUse":[{"matcher":"Bash","hooks":[{"type":"command","command":%q,"asyncRewake":true}]}]}}`, command)
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestWarnIfClaudeCallbackHookMissing(t *testing.T) {
	manifest := map[string]any{"caller": "claude", "run_id": "r1"}
	cases := []struct {
		name      string
		configDir string // "" = default ~/.claude, otherwise CLAUDE_CONFIG_DIR
		command   string
		wantWarn  bool
	}{
		{"go wrapper", "", "jaxflow-hook claude-callback", false},
		{"jaxos hook", "", "/home/x/.local/bin/jaxos hook claude-callback", false},
		{"legacy python", "", "python3 /x/scripts/jaxflow_hook.py claude-callback", false},
		{"other hook", "", "jaxflow-hook claude-stop", true},
		{"CLAUDE_CONFIG_DIR honored", "profile", "jaxflow-hook claude-callback", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, _, errb := testEnv(t)
			dir := filepath.Join(e.UserHome, ".claude")
			if tc.configDir != "" {
				dir = filepath.Join(e.UserHome, tc.configDir)
				e.LookupEnv = func(k string) string {
					if k == "CLAUDE_CONFIG_DIR" {
						return dir
					}
					return ""
				}
			}
			writeClaudeSettings(t, dir, tc.command)
			warnIfClaudeCallbackHookMissing(e, manifest)
			if got := strings.Contains(errb.String(), "no claude-callback hook"); got != tc.wantWarn {
				t.Fatalf("warned=%v want %v (stderr=%q)", got, tc.wantWarn, errb.String())
			}
		})
	}
}
