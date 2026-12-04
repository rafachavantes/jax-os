package workflow

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRollingTailWriterRetainsTailAndFirstLine(t *testing.T) {
	w := newRollingTailWriter(16, true)
	chunks := []string{"\n", "  \r\n", "first-", "refusal\n", "0123456789abcdef", "TAIL_BYTES_12345"}
	for _, chunk := range chunks {
		n, err := w.Write([]byte(chunk))
		if err != nil || n != len(chunk) {
			t.Fatalf("Write(%q) = %d, %v", chunk, n, err)
		}
	}
	if got := w.FirstNonEmptyLine(); got != "first-refusal" {
		t.Fatalf("FirstNonEmptyLine = %q, want first-refusal", got)
	}
	if got := w.String(); got != "TAIL_BYTES_12345" {
		t.Fatalf("tail = %q, want TAIL_BYTES_12345", got)
	}
}

func TestRunJaxflowDispatchLargeStdoutAndExit2Stderr(t *testing.T) {
	repo := t.TempDir()
	projectDir := t.TempDir()
	scriptsDir := filepath.Join(repo, "scripts")
	if err := os.MkdirAll(scriptsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	script := `import sys
mode = sys.argv[1] if len(sys.argv) > 1 else ""
if mode == "ok-large":
    sys.stdout.write(("x" * 1023 + "\n") * 100)
    sys.stdout.write("abcdef012345\n")
    sys.exit(0)
if mode == "reject-large":
    sys.stderr.write("\n   \nrefused: worktree-busy\n")
    sys.stderr.write(("y" * 1023 + "\n") * 100)
    sys.stderr.write("final-stderr-marker\n")
    sys.exit(2)
sys.exit(1)
`
	if err := os.WriteFile(filepath.Join(scriptsDir, "jaxflow.py"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	result, err := RunJaxflowDispatch(context.Background(), ExecChildRunner, repo, projectDir, []string{"ok-large"})
	if err != nil || !result.OK {
		t.Fatalf("ok-large result=%#v err=%v", result, err)
	}
	if got := LastLine(result.StdoutTail); got != "abcdef012345" {
		t.Fatalf("LastLine(StdoutTail) = %q, want abcdef012345", got)
	}

	rejRes, err := RunJaxflowDispatch(context.Background(), ExecChildRunner, repo, projectDir, []string{"reject-large"})
	var rejected *RejectedError
	if !errors.As(err, &rejected) {
		t.Fatalf("expected RejectedError, got err=%v result=%#v", err, rejRes)
	}
	if rejected.Message != "refused: worktree-busy" {
		t.Fatalf("rejected.Message = %q, want refused: worktree-busy", rejected.Message)
	}
	if !strings.Contains(rejRes.StderrTail, "final-stderr-marker") {
		t.Fatalf("StderrTail did not retain trailing output: %q", rejRes.StderrTail)
	}
}
