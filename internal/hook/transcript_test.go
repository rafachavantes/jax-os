package hook

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestTranscriptTurnTextResetsAtUserPrompt(t *testing.T) {
	path := filepath.Join(t.TempDir(), "transcript.jsonl")
	lines := []string{
		`{"type":"user","message":{"content":"first"}}`,
		`{"type":"assistant","message":{"content":[{"type":"text","text":"first answer"}]}}`,
		`{"type":"user","message":{"content":"second"}}`,
		`{"type":"assistant","message":{"content":[{"type":"text","text":"second answer"},{"type":"text","text":"more"}]}}`,
	}
	writeFile(t, path, strings.Join(lines, "\n")+"\n")
	got, ok := transcriptTurnText(path)
	if !ok || got != "second answer\nmore" {
		t.Fatalf("got %q, %v", got, ok)
	}
}

func TestTranscriptTurnTextMalformedLineAborts(t *testing.T) {
	path := filepath.Join(t.TempDir(), "transcript.jsonl")
	writeFile(t, path, "{\"type\":\"assistant\",\"message\":{\"content\":[]}}\nnot json\n")
	if _, ok := transcriptTurnText(path); ok {
		t.Fatal("expected malformed transcript to abort")
	}
}

func TestTranscriptTurnTextIgnoresToolResultsAndSidechains(t *testing.T) {
	path := filepath.Join(t.TempDir(), "transcript.jsonl")
	lines := []string{
		`{"type":"user","message":{"content":[{"type":"tool_result"}]}}`,
		`{"type":"assistant","isSidechain":true,"message":{"content":[{"type":"text","text":"side"}]}}`,
		`{"type":"assistant","message":{"content":[{"type":"text","text":"real"}]}}`,
	}
	writeFile(t, path, strings.Join(lines, "\n"))
	got, ok := transcriptTurnText(path)
	if !ok || got != "real" {
		t.Fatalf("got %q, %v", got, ok)
	}
}

func TestAgyTranscriptReadsCurrentTurn(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "conversation", "log.jsonl")
	writeFile(t, path, strings.Join([]string{
		`{"type":"user","content":"old"}`,
		`{"type":"assistant","content":[{"type":"text","text":"old answer"}]}`,
		`{"role":"user","content":"new"}`,
		`{"role":"assistant","content":"new answer"}`,
	}, "\n"))
	got, ok := agyLastAssistantText(path, root, agyTranscriptMaxBytes)
	if !ok || got != "new answer" {
		t.Fatalf("got %q, %v", got, ok)
	}
}

func TestAgyTranscriptRejectsSymlinkEscape(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	writeFile(t, filepath.Join(outside, "log.jsonl"), `{"type":"assistant","content":"secret"}`)
	link := filepath.Join(root, "link.jsonl")
	if err := os.Symlink(filepath.Join(outside, "log.jsonl"), link); err != nil {
		t.Fatal(err)
	}
	if _, ok := agyLastAssistantText(link, root, agyTranscriptMaxBytes); ok {
		t.Fatal("symlinked transcript must be refused")
	}
	if _, ok := agyLastAssistantText(filepath.Join(outside, "log.jsonl"), root, agyTranscriptMaxBytes); ok {
		t.Fatal("outside transcript must be refused")
	}
}

func TestAgyTranscriptRejectsOversize(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "log.jsonl")
	writeFile(t, path, `{"type":"assistant","content":"`+strings.Repeat("a", 100)+`"}`)
	if _, ok := agyLastAssistantText(path, root, 32); ok {
		t.Fatal("oversize transcript must be refused")
	}
}

func TestAgyTranscriptMalformedLineAborts(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "log.jsonl")
	writeFile(t, path, "{\"type\":\"assistant\",\"content\":\"ok\"}\nnope\n")
	if _, ok := agyLastAssistantText(path, root, agyTranscriptMaxBytes); ok {
		t.Fatal("malformed JSONL must abort")
	}
}

func TestAgyTranscriptNonAbsolutePathRefused(t *testing.T) {
	root := t.TempDir()
	if _, ok := agyLastAssistantText("relative.jsonl", root, agyTranscriptMaxBytes); ok {
		t.Fatal("relative path must be refused")
	}
}

func TestIsTruthyMatrix(t *testing.T) {
	cases := map[string]bool{"0": false, "false": false, "NO": false, "off": false, "": true, "1": true, "yes": true}
	for input, want := range cases {
		if got := isTruthy(input); got != want {
			t.Fatalf("%q = %v, want %v", input, got, want)
		}
	}
}
