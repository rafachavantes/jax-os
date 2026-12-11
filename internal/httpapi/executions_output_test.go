package httpapi

import (
	"bytes"
	"encoding/json"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/executions"
)

const outputHTTPRunID = "111111111111"

func setupOutputHTTPRun(t *testing.T, env *testEnv, manifest, childLog string, writeManifest bool) string {
	t.Helper()
	repo := filepath.Join(env.userHome, "repos", "demo")
	if err := os.MkdirAll(filepath.Join(repo, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	if writeManifest {
		if manifest == "" {
			manifest = `{"run_id":"` + outputHTTPRunID + `","project":"demo","repo":"` + repo + `","kind":"build","role":"builder","runtime":"opencode-builder","session":"sess-1"}`
		}
		path := filepath.Join(repo, ".local", "runs", outputHTTPRunID, "manifest.json")
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(manifest), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if childLog != "" {
		path := filepath.Join(repo, ".local", "runs", outputHTTPRunID, "child.log")
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(childLog), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return repo
}

func outputTarget() string {
	return "/api/executions/output?project=demo&run=" + outputHTTPRunID
}

func outputErrCode(t *testing.T, body []byte) string {
	t.Helper()
	var envelope core.ErrResponse
	if err := json.Unmarshal(body, &envelope); err != nil {
		t.Fatalf("invalid error envelope %q: %v", string(body), err)
	}
	return envelope.Error
}

func TestExecutionsOutputQueryValidation(t *testing.T) {
	env := newTestEnv(t, nil)
	cases := []string{
		"/api/executions/output?run=" + outputHTTPRunID,
		"/api/executions/output?project=demo",
		"/api/executions/output?project=&run=" + outputHTTPRunID,
		"/api/executions/output?project=demo&project=other&run=" + outputHTTPRunID,
		"/api/executions/output?project=demo&run=" + outputHTTPRunID + "&run=" + outputHTTPRunID,
		"/api/executions/output?project=demo&run=" + outputHTTPRunID + "&foo=bar",
		"/api/executions/output?project=%ZZ&run=" + outputHTTPRunID,
		"/api/executions/output?project=demo&run=../secret",
		"/api/executions/output?project=demo&run=nothex",
	}
	for _, target := range cases {
		rec := env.do(t, "GET", target, "", nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s status = %d", target, rec.Code)
		}
		if rec.Header().Get("Cache-Control") != "no-store" {
			t.Fatalf("%s missing no-store", target)
		}
		if code := outputErrCode(t, rec.Body.Bytes()); code != "invalid-params" {
			t.Fatalf("%s error = %s, want invalid-params", target, code)
		}
	}
}

func TestExecutionsOutputContainmentAndManifestErrors(t *testing.T) {
	t.Run("traversal-project", func(t *testing.T) {
		env := newTestEnv(t, nil)
		if err := os.MkdirAll(filepath.Join(env.userHome, "repos"), 0o755); err != nil {
			t.Fatal(err)
		}
		rec := env.do(t, "GET", "/api/executions/output?project=..%2Fsecret&run="+outputHTTPRunID, "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "unknown-project" {
			t.Fatalf("error = %s, want unknown-project", code)
		}
	})
	t.Run("missing-manifest", func(t *testing.T) {
		env := newTestEnv(t, nil)
		setupOutputHTTPRun(t, env, "", "", false)
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "run-not-found" {
			t.Fatalf("error = %s, want run-not-found", code)
		}
	})
	t.Run("symlink-local", func(t *testing.T) {
		env := newTestEnv(t, nil)
		repo := filepath.Join(env.userHome, "repos", "demo")
		if err := os.MkdirAll(repo, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Join(repo, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
		outside := filepath.Join(env.userHome, "outside")
		if err := os.MkdirAll(outside, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(outside, filepath.Join(repo, ".local")); err != nil {
			t.Fatal(err)
		}
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "outside-allowlist" {
			t.Fatalf("error = %s, want outside-allowlist", code)
		}
	})
	t.Run("symlink-manifest", func(t *testing.T) {
		env := newTestEnv(t, nil)
		repo := setupOutputHTTPRun(t, env, "", "", false)
		dir := filepath.Join(repo, ".local", "runs", outputHTTPRunID)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		target := filepath.Join(dir, "real.json")
		manifest := `{"run_id":"` + outputHTTPRunID + `","project":"demo","repo":"` + repo + `","kind":"build","role":"builder"}`
		if err := os.WriteFile(target, []byte(manifest), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(target, filepath.Join(dir, "manifest.json")); err != nil {
			t.Fatal(err)
		}
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "outside-allowlist" {
			t.Fatalf("error = %s, want outside-allowlist", code)
		}
	})
	t.Run("fifo-manifest", func(t *testing.T) {
		env := newTestEnv(t, nil)
		repo := setupOutputHTTPRun(t, env, "", "", false)
		dir := filepath.Join(repo, ".local", "runs", outputHTTPRunID)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := unix.Mkfifo(filepath.Join(dir, "manifest.json"), 0o600); err != nil {
			t.Fatal(err)
		}
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "invalid-manifest" {
			t.Fatalf("error = %s, want invalid-manifest", code)
		}
	})
	t.Run("oversized-manifest", func(t *testing.T) {
		env := newTestEnv(t, nil)
		setupOutputHTTPRun(t, env, strings.Repeat("a", 65<<10), "", true)
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "invalid-manifest" {
			t.Fatalf("error = %s, want invalid-manifest", code)
		}
	})
	t.Run("invalid-json-manifest", func(t *testing.T) {
		env := newTestEnv(t, nil)
		setupOutputHTTPRun(t, env, "{nope", "", true)
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "invalid-manifest" {
			t.Fatalf("error = %s, want invalid-manifest", code)
		}
	})
	t.Run("identity-mismatch", func(t *testing.T) {
		env := newTestEnv(t, nil)
		repo := filepath.Join(env.userHome, "repos", "demo")
		manifest := `{"run_id":"222222222222","project":"demo","repo":"` + repo + `","kind":"build","role":"builder"}`
		setupOutputHTTPRun(t, env, manifest, "", true)
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "invalid-manifest" {
			t.Fatalf("error = %s, want invalid-manifest", code)
		}
	})
	t.Run("socket-manifest", func(t *testing.T) {
		shortHome, err := os.MkdirTemp("", "jh-")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.RemoveAll(shortHome) })
		env := newTestEnv(t, func(opts *Options) {
			opts.UserHome = shortHome
			opts.JaxosHome = filepath.Join(shortHome, "jaxos")
		})
		repo := filepath.Join(shortHome, "repos", "demo")
		if err := os.MkdirAll(filepath.Join(repo, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
		dir := filepath.Join(repo, ".local", "runs", outputHTTPRunID)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		ln, err := net.Listen("unix", filepath.Join(dir, "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = ln.Close() }()
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "invalid-manifest" {
			t.Fatalf("error = %s, want invalid-manifest", code)
		}
	})
	t.Run("socket-child-log", func(t *testing.T) {
		shortHome, err := os.MkdirTemp("", "jh-")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.RemoveAll(shortHome) })
		env := newTestEnv(t, func(opts *Options) {
			opts.UserHome = shortHome
			opts.JaxosHome = filepath.Join(shortHome, "jaxos")
		})
		repo := filepath.Join(shortHome, "repos", "demo")
		if err := os.MkdirAll(filepath.Join(repo, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
		writeManifestForHTTP(t, repo)
		ln, err := net.Listen("unix", filepath.Join(repo, ".local", "runs", outputHTTPRunID, "child.log"))
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = ln.Close() }()
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "outside-allowlist" {
			t.Fatalf("error = %s, want outside-allowlist", code)
		}
	})
	t.Run("unreadable-manifest", func(t *testing.T) {
		if os.Geteuid() == 0 {
			t.Skip("unreadable permissions are not enforced for root")
		}
		env := newTestEnv(t, nil)
		repo := setupOutputHTTPRun(t, env, "", "", true)
		path := filepath.Join(repo, ".local", "runs", outputHTTPRunID, "manifest.json")
		if err := os.Chmod(path, 0o000); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(path, 0o600) })
		rec := env.do(t, "GET", outputTarget(), "", nil)
		if code := outputErrCode(t, rec.Body.Bytes()); code != "output-read-failed" {
			t.Fatalf("error = %s, want output-read-failed", code)
		}
	})
	t.Run("space-padded-project", func(t *testing.T) {
		env := newTestEnv(t, nil)
		repo := filepath.Join(env.userHome, "repos", " demo ")
		if err := os.MkdirAll(filepath.Join(repo, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
		manifest := `{"run_id":"` + outputHTTPRunID + `","project":" demo ","repo":"` + repo + `","kind":"build","role":"builder"}`
		dir := filepath.Join(repo, ".local", "runs", outputHTTPRunID)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(manifest), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "child.log"), []byte("hi\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		rec := env.do(t, "GET", "/api/executions/output?project=%20demo%20&run="+outputHTTPRunID, "", nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d", rec.Code)
		}
		var envelope core.OKResponse[executions.RunOutputResponse]
		if err := json.Unmarshal(rec.Body.Bytes(), &envelope); err != nil {
			t.Fatal(err)
		}
		if !envelope.OK || envelope.Data.Project != " demo " {
			t.Fatalf("space-padded project not preserved: %+v", envelope)
		}
	})
}

func writeManifestForHTTP(t *testing.T, repo string) {
	t.Helper()
	manifest := `{"run_id":"` + outputHTTPRunID + `","project":"demo","repo":"` + repo + `","kind":"build","role":"builder"}`
	path := filepath.Join(repo, ".local", "runs", outputHTTPRunID, "manifest.json")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestExecutionsOutputHappyPathRedactsSecrets(t *testing.T) {
	env := newTestEnv(t, nil)
	pem := "-----BEGIN RSA PRIVATE KEY-----\nSUPERSECRETKEYBODY\n-----END RSA PRIVATE KEY-----"
	log := strings.Join([]string{
		`{"type":"step_start","timestamp":1700000000000,"part":{"id":"my-unprefixed-secret-part-id","type":"step-start"}}`,
		`{"type":"tool_use","timestamp":1700000000001,"part":{"id":"tool-secret-id","tool":"bash","state":{"status":"completed","title":"run api_key=sk-abcdefghijklmnopqrstuvwxyz","input":{"command":"echo api_key=sk-abcdefghijklmnopqrstuvwxyz","api_key":"my-plain-value"},"output":"Authorization: Bearer tok_live_secret_value\n"}}}`,
		`{"type":"text","timestamp":1700000000002,"part":{"id":"msg-secret-id","text":"token=ghp_abcdefghijklmnopqrstuvwxyz and ` + strings.ReplaceAll(pem, "\n", `\n`) + `"}}`,
		`{"api_key":"plain-secret"}`,
		`{"type":"step_finish","timestamp":1700000000003,"part":{"reason":"api_key=sk-reasonsecretvalue"}}`,
	}, "\n") + "\n"
	setupOutputHTTPRun(t, env, "", log, true)
	rec := env.do(t, "GET", outputTarget(), "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if rec.Header().Get("Cache-Control") != "no-store" {
		t.Fatal("missing no-store")
	}
	body := rec.Body.String()
	for _, secret := range []string{
		"sk-abcdefghijklmnopqrstuvwxyz", "my-plain-value", "tok_live_secret_value",
		"ghp_abcdefghijklmnopqrstuvwxyz", "SUPERSECRETKEYBODY", "plain-secret",
		"my-unprefixed-secret-part-id", "tool-secret-id", "msg-secret-id", "sk-reasonsecretvalue",
	} {
		if strings.Contains(body, secret) {
			t.Fatalf("secret %q leaked: %s", secret, body)
		}
	}
	var envelope core.OKResponse[executions.RunOutputResponse]
	if err := json.Unmarshal(rec.Body.Bytes(), &envelope); err != nil {
		t.Fatal(err)
	}
	if !envelope.OK || !envelope.Data.NonInteractive {
		t.Fatalf("envelope: %+v", envelope)
	}
}

func TestExecutionsOutputCodexFixture(t *testing.T) {
	env := newTestEnv(t, nil)
	repo := filepath.Join(env.userHome, "repos", "demo")
	manifest := `{"run_id":"` + outputHTTPRunID + `","project":"demo","repo":"` + repo + `","kind":"build","role":"builder","runtime":"codex"}`
	log := strings.Join([]string{
		`{"type":"thread.started","thread_id":"t1"}`,
		`{"type":"item.started","item":{"id":"raw-item-secret-id","type":"command_execution","command":"echo secret_token=plain-value","status":"in_progress"}}`,
		`{"type":"item.completed","item":{"id":"raw-item-secret-id","type":"command_execution","command":"echo secret_token=plain-value","status":"completed","exit_code":0,"aggregated_output":"ok"}}`,
		`{"type":"turn.completed","usage":{"input_tokens":5,"output_tokens":6}}`,
	}, "\n") + "\n"
	setupOutputHTTPRun(t, env, manifest, log, true)
	rec := env.do(t, "GET", outputTarget(), "", nil)
	body := rec.Body.String()
	for _, secret := range []string{"raw-item-secret-id", "plain-value"} {
		if strings.Contains(body, secret) {
			t.Fatalf("codex secret %q leaked: %s", secret, body)
		}
	}
	var envelope core.OKResponse[executions.RunOutputResponse]
	if err := json.Unmarshal(rec.Body.Bytes(), &envelope); err != nil {
		t.Fatal(err)
	}
	if !envelope.OK || envelope.Data.CoverageHint != "structured" || envelope.Data.Format != "structured" {
		t.Fatalf("codex envelope: %+v", envelope.Data)
	}
}

func TestExecutionsOutputWireCeiling(t *testing.T) {
	env := newTestEnv(t, nil)
	var lines []string
	for i := 0; i < 400; i++ {
		record := map[string]any{
			"type":      "tool_use",
			"timestamp": 1700000000000 + i,
			"part": map[string]any{
				"id":   "p" + strings.Repeat("i", 100),
				"tool": "bash",
				"state": map[string]any{
					"status": "completed",
					"title":  strings.Repeat("T", 5<<10),
					"input":  map[string]any{"command": "echo " + strings.Repeat("\x00", 4<<10)},
					"output": strings.Repeat("\x00", 16<<10),
					"metadata": map[string]any{
						"exit": 0,
					},
				},
			},
		}
		b, err := json.Marshal(record)
		if err != nil {
			t.Fatal(err)
		}
		lines = append(lines, string(b))
	}
	setupOutputHTTPRun(t, env, "", strings.Join(lines, "\n")+"\n", true)
	rec := env.do(t, "GET", outputTarget(), "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if len(rec.Body.Bytes()) > 1<<20 {
		t.Fatalf("wire size = %d > 1 MiB", len(rec.Body.Bytes()))
	}
	var envelope core.OKResponse[executions.RunOutputResponse]
	if err := json.Unmarshal(rec.Body.Bytes(), &envelope); err != nil {
		t.Fatal(err)
	}
	if !envelope.OK || !envelope.Data.NonInteractive || len(envelope.Data.Events) == 0 {
		t.Fatalf("envelope: ok=%v events=%d", envelope.OK, len(envelope.Data.Events))
	}
	for _, ev := range envelope.Data.Events {
		if len(ev.Title) > 240 {
			t.Fatalf("title len = %d", len(ev.Title))
		}
		if strings.Contains(ev.Title, "\n") {
			t.Fatalf("title not single-line: %q", ev.Title)
		}
	}
	want, err := json.Marshal(core.OkEnvelope(envelope.Data))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(rec.Body.Bytes(), want) {
		t.Fatalf("wire bytes differ: got %d want %d", len(rec.Body.Bytes()), len(want))
	}
}
