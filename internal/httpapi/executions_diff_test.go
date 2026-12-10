package httpapi

import (
	"context"
	"errors"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/rafachavantes/jax-os/internal/host"
)

var (
	httpAttrSourceProbeOnce sync.Once
	httpAttrSourceSupported bool
	httpAttrSourceProbeErr  error
)

func requireAttrSourceGit(t *testing.T) {
	t.Helper()
	httpAttrSourceProbeOnce.Do(func() {
		cmd := exec.Command("git", "--attr-source=4b825dc642cb6eb9a060e54bf8d69288fbee4904", "--version")
		env := make([]string, 0, len(os.Environ())+4)
		for _, entry := range os.Environ() {
			key := entry
			if idx := strings.IndexByte(entry, '='); idx >= 0 {
				key = entry[:idx]
			}
			if strings.HasPrefix(key, "GIT_") {
				continue
			}
			env = append(env, entry)
		}
		env = append(env, "LC_ALL=C", "LANG=C", "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null")
		cmd.Env = env
		err := cmd.Run()
		if err == nil {
			httpAttrSourceSupported = true
			return
		}
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && exitErr.ExitCode() == 129 {
			httpAttrSourceSupported = false
			return
		}
		httpAttrSourceProbeErr = err
	})
	if httpAttrSourceProbeErr != nil {
		t.Fatalf("git --attr-source probe failed unexpectedly: %v", httpAttrSourceProbeErr)
	}
	if !httpAttrSourceSupported {
		t.Skip("host git lacks --attr-source")
	}
}

func runDiffTestGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	env := make([]string, 0, len(os.Environ())+6)
	for _, entry := range os.Environ() {
		key := entry
		if idx := strings.IndexByte(entry, '='); idx >= 0 {
			key = entry[:idx]
		}
		if strings.HasPrefix(key, "GIT_") {
			continue
		}
		env = append(env, entry)
	}
	env = append(env,
		"LC_ALL=C",
		"LANG=C",
		"GIT_CONFIG_NOSYSTEM=1",
		"GIT_CONFIG_GLOBAL=/dev/null",
		"GIT_AUTHOR_NAME=Test",
		"GIT_AUTHOR_EMAIL=test@example.com",
		"GIT_COMMITTER_NAME=Test",
		"GIT_COMMITTER_EMAIL=test@example.com",
	)
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v failed: %v\n%s", args, err, string(out))
	}
	return strings.TrimSpace(string(out))
}

func setupDiffTestRepo(t *testing.T, env *testEnv) (repoPath string) {
	t.Helper()
	repoPath = filepath.Join(env.userHome, "repos", "demo")
	if err := os.MkdirAll(repoPath, 0o755); err != nil {
		t.Fatal(err)
	}
	runDiffTestGit(t, repoPath, "init", "-b", "main")
	if err := os.WriteFile(filepath.Join(repoPath, "hello.txt"), []byte("v1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	runDiffTestGit(t, repoPath, "add", ".")
	runDiffTestGit(t, repoPath, "commit", "-m", "initial")

	runDiffTestGit(t, repoPath, "checkout", "-b", "feat/ui")
	if err := os.WriteFile(filepath.Join(repoPath, "hello.txt"), []byte("v1\nv2\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	runDiffTestGit(t, repoPath, "add", ".")
	runDiffTestGit(t, repoPath, "commit", "-m", "add v2")
	return repoPath
}

func TestExecutionsDiffSummaryAndFileHandlers(t *testing.T) {
	requireAttrSourceGit(t)
	env := newTestEnv(t, nil)
	repoPath := setupDiffTestRepo(t, env)

	// 1. Valid summary response + Cache-Control: no-store.
	rec := env.do(t, "GET", "/api/executions/diff?project=demo&branch=feat/ui", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if got := rec.Header().Get("Cache-Control"); got != "no-store" {
		t.Fatalf("Cache-Control = %q, want no-store", got)
	}
	summary := dataOf(t, rec)
	if summary["available"] != true || summary["project"] != "demo" || summary["branch"] != "feat/ui" {
		t.Fatalf("unexpected summary: %v", summary)
	}
	baseSHA, _ := summary["baseSha"].(string)
	headSHA, _ := summary["headSha"].(string)
	if len(baseSHA) != 40 || len(headSHA) != 40 {
		t.Fatalf("invalid SHAs: base=%q head=%q", baseSHA, headSHA)
	}
	filesList, ok := summary["files"].([]any)
	if !ok || len(filesList) != 1 {
		t.Fatalf("files = %v, want 1", summary["files"])
	}

	// 2. Valid file content response with pinned baseSha/headSha.
	fileURL := "/api/executions/diff/file?project=demo&branch=" + url.QueryEscape("feat/ui") +
		"&path=hello.txt&baseSha=" + baseSHA + "&headSha=" + headSHA
	fileRec := env.do(t, "GET", fileURL, "", nil)
	if fileRec.Code != http.StatusOK {
		t.Fatalf("file status = %d", fileRec.Code)
	}
	if got := fileRec.Header().Get("Cache-Control"); got != "no-store" {
		t.Fatalf("file Cache-Control = %q, want no-store", got)
	}
	fileData := dataOf(t, fileRec)
	if fileData["original"] != "v1\n" || fileData["modified"] != "v1\nv2\n" || fileData["stale"] == true {
		t.Fatalf("unexpected file data: %v", fileData)
	}

	// 3. Advance branch -> stale: true with empty original/modified.
	if err := os.WriteFile(filepath.Join(repoPath, "hello.txt"), []byte("v1\nv2\nv3\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	runDiffTestGit(t, repoPath, "add", ".")
	runDiffTestGit(t, repoPath, "commit", "-m", "add v3")
	staleRec := env.do(t, "GET", fileURL, "", nil)
	if staleRec.Code != http.StatusOK {
		t.Fatalf("stale status = %d", staleRec.Code)
	}
	staleData := dataOf(t, staleRec)
	if staleData["stale"] != true || staleData["original"] != "" || staleData["modified"] != "" {
		t.Fatalf("expected stale response, got %v", staleData)
	}
}

func TestExecutionsDiffValidationAndErrorContract(t *testing.T) {
	env := newTestEnv(t, nil)
	_ = setupDiffTestRepo(t, env)

	validSHA := strings.Repeat("a", 40)
	invalidCases := []string{
		"/api/executions/diff",
		"/api/executions/diff?project=demo&branch=%ZZ",
		"/api/executions/diff?project=demo&run=",
		"/api/executions/diff?project=demo&branch=",
		"/api/executions/diff?project=demo&base=",
		"/api/executions/diff?project=demo&run=111111111111&branch=main",
		"/api/executions/diff?project=demo&run=111111111111&base=main",
		"/api/executions/diff?project=demo&project=other",
		"/api/executions/diff/file?project=demo&branch=feat/ui",
		"/api/executions/diff/file?project=demo&branch=%ZZ&path=hello.txt",
		"/api/executions/diff/file?project=demo&branch=feat/ui&path=hello.txt&baseSha=bad",
		"/api/executions/diff/file?project=demo&branch=feat/ui&path=hello.txt&headSha=bad",
		"/api/executions/diff/file?project=demo&path=hello.txt&baseSha=&headSha=" + validSHA,
		"/api/executions/diff/file?project=demo&path=hello.txt&baseSha=" + validSHA + "&headSha=",
		"/api/executions/diff/file?project=demo&run=111111111111&branch=feat/ui&path=hello.txt",
	}
	for _, target := range invalidCases {
		rec := env.do(t, "GET", target, "", nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s status = %d, want 200", target, rec.Code)
		}
		body := decodeBody(t, rec)
		if body["ok"] != false || body["error"] != "invalid-params" {
			t.Fatalf("%s body = %v, want invalid-params", target, body)
		}
	}

	// Unknown project returns 200 {ok: false, error: "unknown-project"}.
	rec := env.do(t, "GET", "/api/executions/diff?project=missing", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("unknown project status = %d, want 200", rec.Code)
	}
	body := decodeBody(t, rec)
	if body["ok"] != false || body["error"] != "unknown-project" {
		t.Fatalf("unknown project body = %v, want unknown-project", body)
	}
}

type failingDiffGitRunner struct{}

func (failingDiffGitRunner) Run(_ context.Context, cmd host.Command) (host.CommandResult, error) {
	if len(cmd.Args) >= 2 && strings.HasPrefix(cmd.Args[0], "--attr-source=") && cmd.Args[1] == "--version" {
		return host.CommandResult{ExitCode: 0, Stdout: "git version 2.43.0\n"}, nil
	}
	if len(cmd.Args) >= 1 && cmd.Args[0] == "check-ref-format" {
		return host.CommandResult{ExitCode: 0}, nil
	}
	return host.CommandResult{
		ExitCode: 128,
		Stderr:   "fatal: bad object in /var/private/sentinel-secret-path/repo",
	}, errors.New("exit status 128")
}

func TestExecutionsDiffSanitizedGitError(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.Runner = failingDiffGitRunner{}
	})
	_ = setupDiffTestRepo(t, env)

	rec := env.do(t, "GET", "/api/executions/diff?project=demo&branch=feat/ui", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	body := decodeBody(t, rec)
	if body["ok"] != false || body["error"] != "git repository read failed" {
		t.Fatalf("body = %v, want {ok:false, error:\"git repository read failed\"}", body)
	}
	if strings.Contains(rec.Body.String(), "sentinel-secret-path") {
		t.Fatalf("response leaked raw git stderr path: %s", rec.Body.String())
	}
}
