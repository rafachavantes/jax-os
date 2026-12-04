package workflow

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeJaxflowExecutable(t *testing.T, path, body string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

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
	exe := writeJaxflowExecutable(t, filepath.Join(t.TempDir(), "jaxos"), `#!/bin/sh
if [ "$1" = "flow" ]; then shift; fi
case "$1" in
ok-large)
  printf '%s' '`+strings.Repeat(strings.Repeat("x", 1023)+"\n", 100)+`'
  printf 'abcdef012345\n'
  exit 0
  ;;
reject-large)
  printf '\n   \nrefused: worktree-busy\n' >&2
  printf '%s' '`+strings.Repeat(strings.Repeat("y", 1023)+"\n", 100)+`' >&2
  printf 'final-stderr-marker\n' >&2
  exit 2
  ;;
esac
exit 1
`)
	projectDir := t.TempDir()
	result, err := RunJaxflowDispatch(context.Background(), ExecChildRunner, exe, projectDir, []string{"ok-large"})
	if err != nil || !result.OK {
		t.Fatalf("ok-large result=%#v err=%v", result, err)
	}
	if got := LastLine(result.StdoutTail); got != "abcdef012345" {
		t.Fatalf("LastLine(StdoutTail) = %q, want abcdef012345", got)
	}

	rejRes, err := RunJaxflowDispatch(context.Background(), ExecChildRunner, exe, projectDir, []string{"reject-large"})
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

func TestRunJaxflowNilRunnerUsesExecChildRunner(t *testing.T) {
	exe := writeJaxflowExecutable(t, filepath.Join(t.TempDir(), "jaxos"), "#!/bin/sh\nexit 0\n")
	result, err := RunJaxflowCancel(context.Background(), nil, exe, "aaaaaaaaaaaa")
	if err != nil || !result.OK {
		t.Fatalf("cancel with nil runner = %#v, %v", result, err)
	}
}
