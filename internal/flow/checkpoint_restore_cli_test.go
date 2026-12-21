package flow

import (
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
)

func TestRestoreCheckpointNumberReuseRegression(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")

	h.write("tracked.txt", "one\n")
	h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	h.write("tracked.txt", "two\n")
	h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	h.write("tracked.txt", "three\n")
	_, oldID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	if !h.refExists("refs/jaxos/checkpoints/aaaaaaaaaaaa/3") {
		t.Fatal("checkpoint 3 missing")
	}
	h.git("update-ref", "-d", "refs/jaxos/checkpoints/aaaaaaaaaaaa/3")
	h.write("tracked.txt", "new three\n")
	ref, newID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	if ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/3" {
		t.Fatalf("reused ref = %q", ref)
	}
	if newID == oldID {
		t.Fatal("reused sequence produced the same commit")
	}

	if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", oldID); !isRefusalCode(err, "checkpoint-not-found") {
		t.Fatalf("old ID err = %v", err)
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "new three\n" {
		t.Fatalf("old-ID refusal touched the worktree: %q", content)
	}

	h.write("tracked.txt", "dirty\n")
	res, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", newID)
	if err != nil {
		t.Fatalf("new ID restore: %v", err)
	}
	if res.Ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/3" {
		t.Fatalf("res.Ref = %q", res.Ref)
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "new three\n" {
		t.Fatalf("worktree content = %q", content)
	}

	refusal, ok := asRefusal(func() error { _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", "3"); return err }())
	if !ok || refusal.Code != "checkpoint-ref-invalid" || !strings.Contains(refusal.Hint, "jaxflow checkpoint list") {
		t.Fatalf("sequence refusal = %#v", refusal)
	}
}

func TestRestoreCheckpointSelectorRefusals(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	h.write("tracked.txt", "checkpoint content\n")
	_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	_, otherRunID := h.capture("cccccccccccc", "cccccccccccc", "pre")
	headID := h.git("rev-parse", "HEAD")

	cases := []struct {
		name     string
		selector string
		wantCode string
	}{
		{"full commit ID", checkpointID, ""},
		{"39-char hex", checkpointID[:39], "checkpoint-ref-invalid"},
		{"12-char hex", checkpointID[:12], "checkpoint-ref-invalid"},
		{"uppercase ID", strings.ToUpper(checkpointID), "checkpoint-ref-invalid"},
		{"full ref name", "refs/jaxos/checkpoints/aaaaaaaaaaaa/1", "checkpoint-ref-invalid"},
		{"range", "1..2", "checkpoint-ref-invalid"},
		{"unknown commit ID", strings.Repeat("b", 40), "checkpoint-not-found"},
		{"repo HEAD commit", headID, "checkpoint-not-found"},
		{"other run checkpoint", otherRunID, "checkpoint-not-found"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h.write("tracked.txt", "dirty\n")
			res, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", tc.selector)
			if tc.wantCode == "" {
				if err != nil {
					t.Fatalf("restore: %v", err)
				}
				if res.Ref != "refs/jaxos/checkpoints/aaaaaaaaaaaa/1" || res.CommitSHA != checkpointID {
					t.Fatalf("result = %#v", res)
				}
				if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "checkpoint content\n" {
					t.Fatalf("worktree content = %q", content)
				}
				return
			}
			refusal, ok := asRefusal(err)
			if !ok || refusal.Code != tc.wantCode {
				t.Fatalf("err = %v, want %s", err, tc.wantCode)
			}
			if !strings.Contains(refusal.Hint, "jaxflow checkpoint list") {
				t.Fatalf("hint = %q", refusal.Hint)
			}
			if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "dirty\n" {
				t.Fatalf("refusal touched the worktree: %q", content)
			}
		})
	}
}

func TestRestoreCheckpointRefPointsAtNonCommit(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	h.write("tracked.txt", "checkpoint content\n")
	h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	treeID := h.git("rev-parse", "HEAD^{tree}")
	h.git("update-ref", "refs/jaxos/checkpoints/aaaaaaaaaaaa/2", treeID)

	h.write("tracked.txt", "dirty\n")
	refusal, ok := asRefusal(func() error { _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", treeID); return err }())
	if !ok || refusal.Code != "checkpoint-not-found" || !strings.Contains(refusal.Hint, "jaxflow checkpoint list") {
		t.Fatalf("err = %#v", refusal)
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "dirty\n" {
		t.Fatalf("refusal touched the worktree: %q", content)
	}
}

func TestRestoreCheckpointListFailure(t *testing.T) {
	h := newCheckpointHarness(t)
	h.seedRun("aaaaaaaaaaaa", "aaaaaaaaaaaa", true, "")
	_, checkpointID := h.capture("aaaaaaaaaaaa", "aaaaaaaaaaaa", "pre")
	origRun := h.e.Run
	h.e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) >= 2 && argv[0] == "git" && argv[1] == "for-each-ref" {
			return RunResult{Code: 1}
		}
		return origRun(argv, cwd)
	}
	h.write("tracked.txt", "dirty\n")
	if _, err := RestoreCheckpoint(h.e, "aaaaaaaaaaaa", checkpointID); !isRefusalCode(err, "checkpoint-list-failed") {
		t.Fatalf("err = %v", err)
	}
	if content, _ := os.ReadFile(filepath.Join(h.worktree, "tracked.txt")); string(content) != "dirty\n" {
		t.Fatalf("refusal touched the worktree: %q", content)
	}
}

func TestCheckpointRestoreCLI(t *testing.T) {
	h := newCheckpointHarness(t)
	h.e.APIBaseURL = "http://127.0.0.1:3100"
	validID := strings.Repeat("a", 40)

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 0, nil, syscall.ECONNREFUSED
	}
	if _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID); !isRefusalCode(err, "hub-unreachable") {
		t.Fatalf("unreachable (ECONNREFUSED) = %v", err)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 0, nil, &net.OpError{Op: "dial", Net: "tcp", Err: errors.New("dial failed")}
	}
	if _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID); !isRefusalCode(err, "hub-unreachable") {
		t.Fatalf("unreachable (dial OpError) = %v", err)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 0, nil, io.EOF
	}
	if _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID); !isRefusalCode(err, "hub-unconfirmed") {
		t.Fatalf("post-connect error = %v", err)
	} else if refusal, ok := asRefusal(err); !ok || !strings.Contains(refusal.Hint, "inspect the worktree") {
		t.Fatalf("post-connect hint = %#v", refusal)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 200, map[string]any{"ok": true, "data": map[string]any{
			"worktree": "/repos/control-feat-x", "ref": "refs/jaxos/checkpoints/aaaaaaaaaaaa/1",
			"commit_sha": validID,
		}}, nil
	}
	text, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
	if err != nil || text != "restored /repos/control-feat-x to refs/jaxos/checkpoints/aaaaaaaaaaaa/1 (aaaaaaaaaaaa)\n" {
		t.Fatalf("ok = %q, %v", text, err)
	}

	h.e.Post = func(string, any) (int, map[string]any, error) {
		return 200, map[string]any{"ok": false, "effect": "not-applied", "audit": "recorded",
			"error": "checkpoint-run-active", "hint": "hint: wait for the run"}, nil
	}
	refusal, ok := asRefusal(func() error { _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID); return err }())
	if !ok || refusal.Code != "checkpoint-run-active" || refusal.Hint != "hint: wait for the run" {
		t.Fatalf("refusal = %#v", refusal)
	}

	for _, effectAudit := range [][2]string{{"applied", "pending"}, {"unconfirmed", "abandoned"}} {
		h.e.Post = func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": false, "effect": effectAudit[0], "audit": effectAudit[1],
				"error": "checkpoint-restore-failed"}, nil
		}
		_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
		refusal, ok := asRefusal(err)
		if !ok || !strings.Contains(refusal.Hint, "inspect the worktree") {
			t.Fatalf("effect %s refusal = %#v", effectAudit[0], err)
		}
	}

	for _, bad := range []string{"1", "1..2", strings.Repeat("a", 12)} {
		err := func() error { _, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", bad); return err }()
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "checkpoint-ref-invalid" || !strings.Contains(refusal.Hint, "jaxflow checkpoint list") {
			t.Fatalf("bad ref %q = %#v", bad, refusal)
		}
	}
}

func TestCheckpointRestorePostFailureDiagnostics(t *testing.T) {
	validID := strings.Repeat("a", 40)
	t.Run("safe origin wrapped dial error", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.e.APIBaseURL = "http://127.0.0.1:3100"
		out, errb := captureStreams(h.e)
		postCalls := 0
		h.e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			dial := &net.OpError{Op: "dial", Net: "tcp", Err: fmt.Errorf("raw %s\ninjected-line: %w", postFailureSecretToken, syscall.ECONNREFUSED)}
			return 0, nil, fmt.Errorf("post failed: %w", dial)
		}
		_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
		if err == nil {
			t.Fatal("restore accepted a transport failure")
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d, want 1", postCalls)
		}
		assertTransportRefusal(t, h.e, out, errb, err, "http://127.0.0.1:3100/api/workflow/checkpoints/restore", "connection-refused")
		if out.String() != "" {
			t.Fatalf("stdout = %q", out.String())
		}
	})
	t.Run("secret bearing url", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.e.APIBaseURL = "http://user:" + postFailureSecretPass + "@127.0.0.1:3100/" + postFailureSecretPath + "?token=" + postFailureSecretQuery + "#" + postFailureSecretFrag
		out, errb := captureStreams(h.e)
		postCalls := 0
		h.e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			return 0, nil, fmt.Errorf("dial failed %s\ninjected-line: %w", postFailureSecretToken, syscall.ECONNREFUSED)
		}
		_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
		if err == nil {
			t.Fatal("restore accepted a transport failure")
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d, want 1", postCalls)
		}
		assertTransportRefusal(t, h.e, out, errb, err, "http://127.0.0.1:3100/<redacted>", "connection-refused",
			postFailureSecretPass, postFailureSecretPath, postFailureSecretQuery, postFailureSecretFrag)
		if out.String() != "" {
			t.Fatalf("stdout = %q", out.String())
		}
	})
	t.Run("ambiguous EOF keeps hub-unconfirmed warning", func(t *testing.T) {
		h := newCheckpointHarness(t)
		h.e.APIBaseURL = "http://127.0.0.1:3100"
		out, errb := captureStreams(h.e)
		postCalls := 0
		h.e.Post = func(string, any) (int, map[string]any, error) {
			postCalls++
			return 0, nil, fmt.Errorf("raw %s\ninjected-line: %w", postFailureSecretToken, io.EOF)
		}
		_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
		refusal, ok := asRefusal(err)
		wantHint := "hint: request may have reached the hub; inspect the worktree before retrying"
		if !ok || refusal.Code != "hub-unconfirmed" || refusal.Hint != wantHint {
			t.Fatalf("refusal = %#v", refusal)
		}
		if strings.Contains(refusal.Hint, "POST ") {
			t.Fatalf("unconfirmed refusal leaked transport hint: %q", refusal.Hint)
		}
		if postCalls != 1 {
			t.Fatalf("post calls = %d, want 1 (no retry)", postCalls)
		}
		if code := failRefusal(h.e, err); code != REFUSED {
			t.Fatalf("code = %d", code)
		}
		if out.String() != "" || errb.String() != "hub-unconfirmed\n"+wantHint+"\n" {
			t.Fatalf("stdout = %q, stderr = %q", out.String(), errb.String())
		}
		assertNoPostFailureSecrets(t, "stderr", errb.String(), postFailureSecretToken, "injected-line")
		assertNoPostFailureSecrets(t, "stdout", out.String(), postFailureSecretToken, "injected-line")
	})
	responseCases := []struct {
		name     string
		status   int
		decoded  map[string]any
		wantCode string
		wantHint string
	}{
		{"409 rejected", 409, nil, "checkpoint-restore-rejected: 409", ""},
		{"5xx rejected", 500, nil, "checkpoint-restore-rejected: 500", ""},
		{"unsuccessful body rejected", 200, map[string]any{"ok": false, "error": "checkpoint-restore-failed", "effect": "not-applied", "audit": "recorded"}, "checkpoint-restore-failed", ""},
	}
	for _, tc := range responseCases {
		t.Run(tc.name, func(t *testing.T) {
			h := newCheckpointHarness(t)
			h.e.APIBaseURL = "http://127.0.0.1:3100"
			out, errb := captureStreams(h.e)
			postCalls := 0
			h.e.Post = func(string, any) (int, map[string]any, error) {
				postCalls++
				return tc.status, tc.decoded, nil
			}
			_, err := RunCheckpointRestoreCLI(h.e, "aaaaaaaaaaaa", validID)
			refusal, ok := asRefusal(err)
			if !ok || refusal.Code != tc.wantCode || refusal.Hint != tc.wantHint {
				t.Fatalf("refusal = %#v, want code %q hint %q", refusal, tc.wantCode, tc.wantHint)
			}
			if postCalls != 1 {
				t.Fatalf("post calls = %d, want 1", postCalls)
			}
			if code := failRefusal(h.e, err); code != REFUSED {
				t.Fatalf("code = %d", code)
			}
			wantStderr := tc.wantCode + "\n"
			if tc.wantHint != "" {
				wantStderr += tc.wantHint + "\n"
			}
			if out.String() != "" || errb.String() != wantStderr {
				t.Fatalf("stdout = %q, stderr = %q", out.String(), errb.String())
			}
		})
	}
}
