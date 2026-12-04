package hooks

import "testing"

func TestFSContainsAllHookExamples(t *testing.T) {
	for _, name := range []string{"claude-hooks.example.json", "codex-hooks.example.json", "agy-hooks.example.json"} {
		raw, err := FS.ReadFile(name)
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		if len(raw) == 0 {
			t.Fatalf("%s is empty", name)
		}
	}
}
