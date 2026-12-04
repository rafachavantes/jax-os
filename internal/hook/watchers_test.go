package hook

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func writeCallbackPointer(t *testing.T, home, sessionID string, runID string, body string) string {
	t.Helper()
	dir := filepath.Join(home, "callbacks", sessionID)
	writeFile(t, filepath.Join(dir, runID+".json"), body)
	return dir
}

func TestClaudeCallbackDeliversPendingLine(t *testing.T) {
	opts := baseOptions(t, envMap{})
	runID := "abcdef012345"
	dir := writeCallbackPointer(t, opts.Home, testUUID, runID, `{"run_id":"`+runID+`","kind":"build"}`)
	writeFile(t, filepath.Join(dir, runID+".line"), "[JAXFLOW] build done\n")
	code, _, stderr := runHook(t, opts, `{"session_id":"`+testUUID+`"}`, "claude-callback")
	if code != 2 {
		t.Fatalf("exit = %d", code)
	}
	if strings.TrimSpace(stderr.String()) != "[JAXFLOW] build done" {
		t.Fatalf("stderr = %q", stderr.String())
	}
	for _, name := range []string{runID + ".claimed", runID + ".line"} {
		if _, err := os.Stat(filepath.Join(dir, name)); !os.IsNotExist(err) {
			t.Fatalf("%s still exists", name)
		}
	}
}

func TestClaudeCallbackDropsMalformedPointer(t *testing.T) {
	opts := baseOptions(t, envMap{})
	runID := "abcdef012345"
	dir := writeCallbackPointer(t, opts.Home, testUUID, runID, `{"run_id":"wrong","kind":"build"}`)
	code, _, stderr := runHook(t, opts, `{"session_id":"`+testUUID+`"}`, "claude-callback")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	if !strings.Contains(stderr.String(), "dropped malformed callback pointer") {
		t.Fatalf("stderr = %q", stderr.String())
	}
	if _, err := os.Stat(filepath.Join(dir, runID+".claimed")); !os.IsNotExist(err) {
		t.Fatal("claimed pointer not removed")
	}
}

func TestClaudeCallbackExpires(t *testing.T) {
	opts := baseOptions(t, envMap{})
	opts.WatchDeadline = 5 * time.Millisecond
	runID := "abcdef012345"
	dir := writeCallbackPointer(t, opts.Home, testUUID, runID, `{"run_id":"`+runID+`","kind":"diff"}`)
	code, _, stderr := runHook(t, opts, `{"session_id":"`+testUUID+`"}`, "claude-callback")
	if code != 2 {
		t.Fatalf("exit = %d", code)
	}
	if !strings.Contains(stderr.String(), "callback watcher expired") {
		t.Fatalf("stderr = %q", stderr.String())
	}
	if _, err := os.Stat(filepath.Join(dir, runID+".claimed")); !os.IsNotExist(err) {
		t.Fatal("claimed pointer not removed")
	}
}

func TestClaudeCallbackConcurrentClaimOnlyOneWins(t *testing.T) {
	base := baseOptions(t, envMap{})
	runID := "abcdef012345"
	dir := writeCallbackPointer(t, base.Home, testUUID, runID, `{"run_id":"`+runID+`","kind":"spec"}`)
	writeFile(t, filepath.Join(dir, runID+".line"), "[JAXFLOW] spec ready\n")
	var wg sync.WaitGroup
	codes := make(chan int, 2)
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			opts := base
			opts.Stdin = strings.NewReader(`{"session_id":"` + testUUID + `"}`)
			opts.Stdout = &bytes.Buffer{}
			opts.Stderr = &bytes.Buffer{}
			codes <- Run([]string{"claude-callback"}, opts)
		}()
	}
	wg.Wait()
	close(codes)
	counts := map[int]int{}
	for code := range codes {
		counts[code]++
	}
	if counts[2] != 1 || counts[0] != 1 {
		t.Fatalf("codes = %v", counts)
	}
}

func stopPayloadBody(extra string) string {
	return `{"cwd":"/repos/app","session_id":"` + testUUID + `","last_assistant_message":"please answer"` + extra + `}`
}

func armedFiles(t *testing.T, home string) []string {
	t.Helper()
	matches, err := filepath.Glob(filepath.Join(home, "callbacks", testUUID, "answer-*.armed"))
	if err != nil {
		t.Fatal(err)
	}
	return matches
}

func TestClaudeStopArmsAndDeliversAnswer(t *testing.T) {
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1"})
	runner, _ := testRunner(t, "/repos/app", "sess")
	opts.Run = runner
	poster, _ := testPoster(map[string]any{"ok": true, "data": map[string]any{"id": 42}})
	opts.Post = poster
	dir := filepath.Join(opts.Home, "callbacks", testUUID)
	writeFile(t, filepath.Join(dir, "answer-42.answer"), "go ahead\n")
	code, _, stderr := runHook(t, opts, stopPayloadBody(""), "claude-stop")
	if code != 2 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr.String())
	}
	if strings.TrimSpace(stderr.String()) != "go ahead" {
		t.Fatalf("stderr = %q", stderr.String())
	}
	if len(armedFiles(t, opts.Home)) != 0 {
		t.Fatal("armed file left behind")
	}
}

func TestClaudeStopSupersessionExitsSilently(t *testing.T) {
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1"})
	runner, _ := testRunner(t, "/repos/app", "sess")
	opts.Run = runner
	poster, _ := testPoster(map[string]any{"ok": true, "data": map[string]any{"id": 42}})
	opts.Post = poster
	dir := filepath.Join(opts.Home, "callbacks", testUUID)
	writeFile(t, filepath.Join(dir, "answer-43.armed"), "")
	writeFile(t, filepath.Join(dir, "answer-42.answer"), "stale")
	code, _, stderr := runHook(t, opts, stopPayloadBody(""), "claude-stop")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	if stderr.String() != "" {
		t.Fatalf("stderr = %q", stderr.String())
	}
	if _, err := os.Stat(filepath.Join(dir, "answer-43.armed")); err != nil {
		t.Fatal("newer marker removed")
	}
	if _, err := os.Stat(filepath.Join(dir, "answer-42.answer")); !os.IsNotExist(err) {
		t.Fatal("stale answer not discarded")
	}
}

func TestClaudeStopAnswerWatcherExpiresSilently(t *testing.T) {
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1"})
	opts.WatchDeadline = 5 * time.Millisecond
	runner, _ := testRunner(t, "/repos/app", "sess")
	opts.Run = runner
	poster, _ := testPoster(map[string]any{"ok": true, "data": map[string]any{"id": 42}})
	opts.Post = poster
	code, _, stderr := runHook(t, opts, stopPayloadBody(""), "claude-stop")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	if stderr.String() != "" {
		t.Fatalf("stderr = %q", stderr.String())
	}
	if len(armedFiles(t, opts.Home)) != 0 {
		t.Fatal("armed file left behind")
	}
}

func TestClaudeStopDoesNotArmOnWaitingTag(t *testing.T) {
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1"})
	runner, _ := testRunner(t, "/repos/app", "sess")
	opts.Run = runner
	poster, _ := testPoster(map[string]any{"ok": true, "data": map[string]any{"id": 42}})
	opts.Post = poster
	code, _, _ := runHook(t, opts, `{"cwd":"/repos/app","session_id":"`+testUUID+`","last_assistant_message":"[JAXFLOW: waiting ~5m] napping"}`, "claude-stop")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	if len(armedFiles(t, opts.Home)) != 0 {
		t.Fatal("waiting tag must not arm")
	}
}

func TestClaudeStopDoesNotArmWhenPostFails(t *testing.T) {
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1"})
	runner, _ := testRunner(t, "/repos/app", "sess")
	opts.Run = runner
	opts.Post = func(string, map[string]any) (map[string]any, error) { return nil, errors.New("down") }
	code, _, _ := runHook(t, opts, stopPayloadBody(""), "claude-stop")
	if code != 0 {
		t.Fatalf("exit = %d", code)
	}
	if len(armedFiles(t, opts.Home)) != 0 {
		t.Fatal("failed post must not arm")
	}
}

func TestClaudeCallbackBoundsOversizedLineFile(t *testing.T) {
	opts := baseOptions(t, envMap{})
	runID := "abcdef012345"
	dir := writeCallbackPointer(t, opts.Home, testUUID, runID, `{"run_id":"`+runID+`","kind":"build"}`)
	oversized := strings.Repeat("A", 70*1024) + "\nsecond line\n"
	writeFile(t, filepath.Join(dir, runID+".line"), oversized)

	code, _, stderr := runHook(t, opts, `{"session_id":"`+testUUID+`"}`, "claude-callback")
	if code != 2 {
		t.Fatalf("exit = %d", code)
	}
	delivered := strings.TrimSuffix(stderr.String(), "\n")
	if len(delivered) != maxDeliveryBytes || delivered != strings.Repeat("A", maxDeliveryBytes) {
		t.Fatalf("delivered len = %d, want %d", len(delivered), maxDeliveryBytes)
	}
	for _, name := range []string{runID + ".claimed", runID + ".line"} {
		if _, err := os.Stat(filepath.Join(dir, name)); !os.IsNotExist(err) {
			t.Fatalf("%s still exists", name)
		}
	}
}

func TestClaudeStopBoundsOversizedAnswerFile(t *testing.T) {
	opts := baseOptions(t, envMap{"TMUX": "x", "TMUX_PANE": "%1"})
	runner, _ := testRunner(t, "/repos/app", "sess")
	opts.Run = runner
	poster, _ := testPoster(map[string]any{"ok": true, "data": map[string]any{"id": 42}})
	opts.Post = poster
	dir := filepath.Join(opts.Home, "callbacks", testUUID)
	oversized := strings.Repeat("B", 70*1024) + "\n"
	writeFile(t, filepath.Join(dir, "answer-42.answer"), oversized)

	code, _, stderr := runHook(t, opts, stopPayloadBody(""), "claude-stop")
	if code != 2 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr.String())
	}
	delivered := strings.TrimSpace(stderr.String())
	if len(delivered) != maxDeliveryBytes || delivered != strings.Repeat("B", maxDeliveryBytes) {
		t.Fatalf("delivered len = %d, want %d", len(delivered), maxDeliveryBytes)
	}
	if len(armedFiles(t, opts.Home)) != 0 {
		t.Fatal("armed file left behind")
	}
	if _, err := os.Stat(filepath.Join(dir, "answer-42.answer")); !os.IsNotExist(err) {
		t.Fatal("answer file left behind")
	}
}
