package flow

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestAgyEffortOmitted(t *testing.T) {
	cases := []struct {
		model, effort string
		want          bool
	}{
		{"gemini-4-neon", "", true},
		{"gemini-4-neon-high", "high", true},
		{"gemini-4-neon-XHIGH", "xhigh", true},
		{"claude-opus-5-5-low", "low", true},
		{"gemini-pro-orchestrator", "high", true},
		{"gemini-pro-orchestrator-neon", "high", true},
		{"gemini-4-neon", "high", false},
	}
	for _, c := range cases {
		if got := agyEffortOmitted(c.model, c.effort); got != c.want {
			t.Fatalf("agyEffortOmitted(%q, %q) = %v, want %v", c.model, c.effort, got, c.want)
		}
	}
}

func TestAgySettingsJSONDocAndDiff(t *testing.T) {
	e, _, _ := testEnv(t)
	repo := filepath.Join(e.UserHome, "repo")
	extra := filepath.Join(e.UserHome, "extra")
	base := strings.Repeat("a", 40)
	head := strings.Repeat("b", 40)
	homeEnv := func(env []string) string {
		for _, entry := range env {
			if strings.HasPrefix(entry, "HOME=") {
				return strings.TrimPrefix(entry, "HOME=")
			}
		}
		return ""
	}
	readSettings := func(t *testing.T, scratch string) map[string]any {
		t.Helper()
		raw, err := os.ReadFile(filepath.Join(scratch, "agy-settings.json"))
		if err != nil {
			t.Fatal(err)
		}
		var doc map[string]any
		if err := json.Unmarshal(raw, &doc); err != nil {
			t.Fatal(err)
		}
		return doc
	}
	sensitiveDenies := func(agyHome string) []string {
		return []string{
			"read_file(" + agyHome + ")",
			"read_file(" + filepath.Join(e.UserHome, ".gemini") + ")",
			"read_file(" + filepath.Join(e.UserHome, ".claude") + ")",
			"read_file(" + filepath.Join(e.UserHome, ".codex") + ")",
			"read_file(" + e.JaxosHome + ")",
			"read_file(" + filepath.Join(e.UserHome, ".ssh") + ")",
			"read_file(" + filepath.Join(e.UserHome, ".aws") + ")",
			"read_file(" + filepath.Join(e.UserHome, ".gnupg") + ")",
			"read_file(" + filepath.Join(e.UserHome, ".config") + ")",
			"read_file(" + filepath.Join(e.UserHome, ".local", "share", "opencode") + ")",
			"read_file(" + filepath.Join(e.UserHome, ".hermes") + ")",
		}
	}
	strList := func(value any) []string {
		items, _ := value.([]any)
		out := make([]string, 0, len(items))
		for _, item := range items {
			text, _ := item.(string)
			out = append(out, text)
		}
		return out
	}
	containsAll := func(have, want []string) {
		t.Helper()
		set := map[string]bool{}
		for _, item := range have {
			set[item] = true
		}
		for _, item := range want {
			if !set[item] {
				t.Fatalf("missing %q in %#v", item, have)
			}
		}
	}

	t.Run("doc review", func(t *testing.T) {
		scratch := t.TempDir()
		argv, env, cleanup, err := prepareAgyReviewer(e, scratch, repo, "gemini-4-neon", "high", []string{extra, repo}, nil)
		if err != nil {
			t.Fatal(err)
		}
		agyHome := homeEnv(env)
		if agyHome == "" {
			t.Fatal("missing HOME")
		}
		defer cleanup()
		if !strings.Contains(strings.Join(argv, " "), "--effort high") {
			t.Fatalf("argv = %#v", argv)
		}
		doc := readSettings(t, scratch)
		if doc["agentMode"] != "" || doc["toolPermission"] != "request-review" ||
			doc["enableTerminalSandbox"] != true || doc["allowNonWorkspaceAccess"] != false {
			t.Fatalf("settings = %#v", doc)
		}
		permissions := doc["permissions"].(map[string]any)
		allow := strList(permissions["allow"])
		wantAllow := []string{"read_file(" + repo + ")", "read_file(" + extra + ")"}
		if !reflect.DeepEqual(allow, wantAllow) {
			t.Fatalf("allow = %#v want %#v", allow, wantAllow)
		}
		deny := strList(permissions["deny"])
		for _, want := range []string{"write_file(*)", "command(*)", "read_url(*)", "execute_url(*)", "mcp(*)"} {
			if !containsString(deny, want) {
				t.Fatalf("deny missing %q: %#v", want, deny)
			}
		}
		containsAll(deny, sensitiveDenies(agyHome))
		if strings.Contains(strings.Join(allow, ","), "read_file("+agyHome+")") {
			t.Fatalf("agyHome granted read: %#v", allow)
		}
		cleanup()
		if _, err := os.Stat(agyHome); !os.IsNotExist(err) {
			t.Fatalf("agyHome survived cleanup: %v", err)
		}
	})

	t.Run("diff review", func(t *testing.T) {
		scratch := t.TempDir()
		argv, env, cleanup, err := prepareAgyReviewer(e, scratch, repo, "gemini-4-neon", "high", []string{extra, repo}, []string{base, head})
		if err != nil {
			t.Fatal(err)
		}
		agyHome := homeEnv(env)
		defer cleanup()
		if !strings.Contains(strings.Join(argv, " "), "--effort high") {
			t.Fatalf("argv = %#v", argv)
		}
		doc := readSettings(t, scratch)
		permissions := doc["permissions"].(map[string]any)
		allow := strList(permissions["allow"])
		wantAllow := []string{
			"read_file(" + repo + ")",
			"read_file(" + extra + ")",
			"command(git diff " + base + ".." + head + ")",
			"command(git diff --stat " + base + ".." + head + ")",
		}
		if !reflect.DeepEqual(allow, wantAllow) {
			t.Fatalf("allow = %#v want %#v", allow, wantAllow)
		}
		deny := strList(permissions["deny"])
		if containsString(deny, "command(*)") {
			t.Fatalf("diff deny must not include command(*): %#v", deny)
		}
		for _, want := range []string{"write_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"} {
			if !containsString(deny, want) {
				t.Fatalf("deny missing %q: %#v", want, deny)
			}
		}
		containsAll(deny, sensitiveDenies(agyHome))
	})

	t.Run("symlinked claude and codex credential roots add resolved targets", func(t *testing.T) {
		realClaude := t.TempDir()
		realCodex := t.TempDir()
		if err := os.Symlink(realClaude, filepath.Join(e.UserHome, ".claude")); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(realCodex, filepath.Join(e.UserHome, ".codex")); err != nil {
			t.Fatal(err)
		}
		scratch := t.TempDir()
		_, env, cleanup, err := prepareAgyReviewer(e, scratch, repo, "gemini-4-neon", "high", nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		agyHome := homeEnv(env)
		defer cleanup()
		doc := readSettings(t, scratch)
		deny := strList(doc["permissions"].(map[string]any)["deny"])
		resolvedClaude, _ := filepath.EvalSymlinks(realClaude)
		resolvedCodex, _ := filepath.EvalSymlinks(realCodex)
		containsAll(deny, append(sensitiveDenies(agyHome),
			"read_file("+resolvedClaude+")",
			"read_file("+resolvedCodex+")",
		))
	})

	t.Run("refuses repo-local TMPDIR overlapping granted root before creating symlink", func(t *testing.T) {
		oauthDir := filepath.Join(e.UserHome, ".gemini", "antigravity-cli")
		if err := os.MkdirAll(oauthDir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(oauthDir, "antigravity-oauth-token"), []byte("dummy"), 0o600); err != nil {
			t.Fatal(err)
		}
		scratch := t.TempDir()
		repoTmp := filepath.Join(repo, "tmp")
		if err := os.MkdirAll(repoTmp, 0o700); err != nil {
			t.Fatal(err)
		}
		t.Setenv("TMPDIR", repoTmp)
		_, _, cleanup, err := prepareAgyReviewer(e, scratch, repo, "gemini-4-neon", "high", nil, nil)
		defer cleanup()
		if err == nil {
			t.Fatal("expected refusal for overlapping TMPDIR")
		}
		if refusal, ok := asRefusal(err); !ok || refusal.Code != "path-outside-allowlist" {
			t.Fatalf("unexpected error: %v", err)
		}
		entries, readErr := os.ReadDir(repoTmp)
		if readErr != nil {
			t.Fatal(readErr)
		}
		if len(entries) != 0 {
			t.Fatalf("overlapping agyHome was not removed: %#v", entries)
		}
	})
}

func TestAgyReviewerArgv(t *testing.T) {
	e, _, _ := testEnv(t)
	bin := t.TempDir()
	agyPath := filepath.Join(bin, "agy")
	if err := os.WriteFile(agyPath, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	e.LookupEnv = func(key string) string {
		if key == "PATH" {
			return bin
		}
		return ""
	}
	scratch := t.TempDir()
	argv, _, cleanup, err := prepareAgyReviewer(e, scratch, "/repos/r1", "gemini-4-neon", "high", []string{"/repos/r2", "/repos/r1"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer cleanup()
	settingsPath := filepath.Join(scratch, "agy-settings.json")
	want := []string{
		agyPath, "--input-format", "text", "--output-format", "text", "--sandbox",
		"--disable-slash-commands", "--no-server", "--model", "gemini-4-neon",
		"--effort", "high", "--settings", settingsPath,
		"--add-dir", "/repos/r1", "--add-dir", "/repos/r2",
	}
	if !reflect.DeepEqual(argv, want) {
		t.Fatalf("argv = %#v\nwant = %#v", argv, want)
	}
	for _, token := range argv {
		if token == "-p" {
			t.Fatalf("argv must never contain -p: %#v", argv)
		}
	}
	info, err := os.Stat(settingsPath)
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("settings mode = %v, %v", info.Mode().Perm(), err)
	}
	if strings.Count(strings.Join(argv, "\x00"), "--add-dir") != 2 {
		t.Fatalf("expected repeatable --add-dir: %#v", argv)
	}

	omitScratch := t.TempDir()
	omitted, _, cleanup2, err := prepareAgyReviewer(e, omitScratch, "/repos/r1", "gemini-4-neon-high", "high", nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer cleanup2()
	for i, token := range omitted {
		if token == "--effort" {
			t.Fatalf("--effort should be omitted: %#v", omitted[i-1:])
		}
	}
}

func TestAgyReviewerEnvIsolation(t *testing.T) {
	base := []string{
		"HOME=/real/home", "PATH=/usr/bin", "ANTIGRAVITY_CSRF_TOKEN=secret",
		"ANTIGRAVITY_LS_ADDRESS=addr", "JETSKI_FOO=bar",
		"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1/bus",
		"XDG_RUNTIME_DIR=/run/user/1", "JAXFLOW_ONESHOT=0", "KEEP=1",
	}
	env := agyReviewerEnv(base, "/tmp/agy-home-xyz")
	values := map[string][]string{}
	for _, entry := range env {
		key, value, _ := strings.Cut(entry, "=")
		values[key] = append(values[key], value)
		if strings.HasPrefix(key, "ANTIGRAVITY_") || strings.HasPrefix(key, "JETSKI_") {
			t.Fatalf("leaked env %q", entry)
		}
	}
	if !reflect.DeepEqual(values["HOME"], []string{"/tmp/agy-home-xyz"}) {
		t.Fatalf("HOME = %#v", values["HOME"])
	}
	if !reflect.DeepEqual(values["JAXFLOW_ONESHOT"], []string{"1"}) {
		t.Fatalf("JAXFLOW_ONESHOT = %#v", values["JAXFLOW_ONESHOT"])
	}
	if values["DBUS_SESSION_BUS_ADDRESS"][0] != "unix:path=/run/user/1/bus" ||
		values["XDG_RUNTIME_DIR"][0] != "/run/user/1" || values["PATH"][0] != "/usr/bin" ||
		values["KEEP"][0] != "1" {
		t.Fatalf("preserved env lost: %#v", env)
	}
}

func fakeAgyScript() string {
	return `#!/bin/sh
cat > "$TEST_CAPTURE_STDIN"
{
  printf 'ARGV:'
  for a in "$@"; do printf ' %s' "$a"; done
  printf '\n'
  printf 'HOME=%s\n' "$HOME"
  printf 'HOME_MODE=%s\n' "$(stat -c %a "$HOME")"
  printf 'TOKEN_LINK=%s\n' "$(readlink "$HOME/.gemini/antigravity-cli/antigravity-oauth-token")"
  printf 'TOKEN_EXISTS=%s\n' "$(if [ -e "$HOME/.gemini/antigravity-cli/antigravity-oauth-token" ] || [ -L "$HOME/.gemini/antigravity-cli/antigravity-oauth-token" ]; then echo yes; else echo no; fi)"
  env
} > "$TEST_CAPTURE"
printf -- '---\nrun_id: %s\nproject: demo\nrole: reviewer\nphase: p1\nverdict: approve\nsummary: no findings\n---\n\nReport body.\n' "$TEST_RUN_ID"
printf 'agy diagnostic line\n' >&2
`
}

func setupFakeAgy(t *testing.T) (bin, capture, captureStdin string) {
	t.Helper()
	bin = t.TempDir()
	if err := os.WriteFile(filepath.Join(bin, "agy"), []byte(fakeAgyScript()), 0o755); err != nil {
		t.Fatal(err)
	}
	captureDir := t.TempDir()
	capture = filepath.Join(captureDir, "capture.txt")
	captureStdin = filepath.Join(captureDir, "stdin.txt")
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("TEST_CAPTURE", capture)
	t.Setenv("TEST_CAPTURE_STDIN", captureStdin)
	t.Setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/4242/bus")
	t.Setenv("XDG_RUNTIME_DIR", "/run/user/4242")
	t.Setenv("ANTIGRAVITY_CSRF_TOKEN", "secret")
	t.Setenv("JETSKI_TOKEN", "secret")
	return bin, capture, captureStdin
}

func parseAgyCapture(t *testing.T, capture string) map[string]string {
	t.Helper()
	raw, err := os.ReadFile(capture)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]string{}
	for _, line := range strings.Split(string(raw), "\n") {
		if key, value, ok := strings.Cut(line, "="); ok {
			out[key] = value
		}
	}
	argvLine := ""
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.HasPrefix(line, "ARGV:") {
			argvLine = strings.TrimPrefix(line, "ARGV:")
		}
	}
	out["_ARGV"] = strings.TrimSpace(argvLine)
	return out
}

func writeAgyToken(t *testing.T, userHome string) string {
	t.Helper()
	dir := filepath.Join(userHome, ".gemini", "antigravity-cli")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "antigravity-oauth-token")
	if err := os.WriteFile(path, []byte("token"), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeReviewerManifest(t *testing.T, repo, runID string, manifest map[string]any) string {
	t.Helper()
	dir := filepath.Join(repo, ".local", "runs", runID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "manifest.json")
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func captureEvents(e *Env) *[]map[string]any {
	events := []map[string]any{}
	e.Post = func(url string, payload any) (int, map[string]any, error) {
		if event, ok := payload.(map[string]any); ok {
			events = append(events, event)
		}
		return 200, map[string]any{"ok": true}, nil
	}
	return &events
}

func findFinished(events []map[string]any) map[string]any {
	for _, event := range events {
		if strValue(event, "type") == "run-finished" {
			payload, _ := event["payload"].(map[string]any)
			return payload
		}
	}
	return nil
}

func TestRunWorkerDocAndDiffAgyReviewerEndToEnd(t *testing.T) {
	t.Run("doc review", func(t *testing.T) {
		e, out, errb := testEnv(t)
		e.RepoRoot, _ = filepath.Abs("../..")
		root := e.UserHome
		repo := filepath.Join(root, "repo")
		if err := os.MkdirAll(repo, 0o700); err != nil {
			t.Fatal(err)
		}
		tokenPath := writeAgyToken(t, root)
		_, capture, captureStdin := setupFakeAgy(t)
		runID := "aaaaaaaaaaaa"
		t.Setenv("TEST_RUN_ID", runID)
		target := filepath.Join(repo, "spec.md")
		if err := os.WriteFile(target, []byte("## Goal\n\nShip it.\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		testsPath := filepath.Join(repo, ".local", "reports", runID+".tests.txt")
		if err := os.MkdirAll(filepath.Dir(testsPath), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(testsPath, []byte(DocReviewTestMarker), 0o644); err != nil {
			t.Fatal(err)
		}
		events := captureEvents(e)
		manifestPath := writeReviewerManifest(t, repo, runID, map[string]any{
			"kind": "spec", "role": "reviewer", "project": "demo", "phase": "p1",
			"repo": repo, "target": target, "caller": "claude",
			"caller_session": "11111111-1111-4111-8111-111111111111",
			"model":          "gemini-4-neon", "effort": "high", "runtime": "agy",
			"run_id": runID, "session": "jax-demo-spec-" + runID, "no_callback": true,
			"dispatch_start": ISO8601(e.now()),
		})
		if code := RunWorker(e, manifestPath); code != 0 {
			t.Fatalf("worker exit = %d, stdout=%s stderr=%s", code, out.String(), errb.String())
		}
		report := filepath.Join(repo, ".local", "reports", runID+".md")
		info, err := os.Stat(report)
		if err != nil || info.Mode().Perm() != 0o444 {
			t.Fatalf("report mode = %v, %v", info.Mode().Perm(), err)
		}
		logRaw, err := os.ReadFile(filepath.Join(repo, ".local", "runs", runID, "child.log"))
		if err != nil || !strings.Contains(string(logRaw), "agy diagnostic line") {
			t.Fatalf("child.log = %q, %v", logRaw, err)
		}
		finished := findFinished(*events)
		if finished == nil || strValue(finished, "contract_status") != "ok" || strValue(finished, "verdict") != "approve" {
			t.Fatalf("finished = %+v", finished)
		}
		captured := parseAgyCapture(t, capture)
		agyHome := captured["HOME"]
		if agyHome == "" || captured["HOME_MODE"] != "700" {
			t.Fatalf("capture = %#v", captured)
		}
		scratch := filepath.Join(repo, ".local", "scratch", runID)
		if strings.HasPrefix(agyHome, repo+string(os.PathSeparator)) ||
			strings.HasPrefix(agyHome, filepath.Dir(scratch)+string(os.PathSeparator)) {
			t.Fatalf("agyHome %q must be outside repo/scratch", agyHome)
		}
		if captured["TOKEN_LINK"] != tokenPath || captured["TOKEN_EXISTS"] != "yes" {
			t.Fatalf("capture token = %#v", captured)
		}
		if _, err := os.Stat(agyHome); !os.IsNotExist(err) {
			t.Fatalf("agyHome survived child exit: %v", err)
		}
		if captured["JAXFLOW_ONESHOT"] != "1" ||
			captured["DBUS_SESSION_BUS_ADDRESS"] != "unix:path=/run/user/4242/bus" ||
			captured["XDG_RUNTIME_DIR"] != "/run/user/4242" {
			t.Fatalf("env isolation = %#v", captured)
		}
		rawCapture, _ := os.ReadFile(capture)
		for _, line := range strings.Split(string(rawCapture), "\n") {
			if strings.HasPrefix(line, "ANTIGRAVITY_") || strings.HasPrefix(line, "JETSKI_") {
				t.Fatalf("leaked env line %q", line)
			}
		}
		tokens := strings.Fields(captured["_ARGV"])
		for _, token := range tokens {
			if token == "-p" {
				t.Fatalf("argv must never contain -p: %#v", tokens)
			}
		}
		argvText := " " + captured["_ARGV"] + " "
		settingsPath := filepath.Join(scratch, "agy-settings.json")
		for _, want := range []string{
			"--input-format text", "--output-format text", "--sandbox",
			"--disable-slash-commands", "--no-server", "--model gemini-4-neon",
			"--effort high", "--settings " + settingsPath, "--add-dir " + repo,
		} {
			if !strings.Contains(argvText, " "+want+" ") && !strings.Contains(argvText, " "+want) {
				t.Fatalf("argv %q missing %q", argvText, want)
			}
		}
		if info, err := os.Stat(settingsPath); err != nil || info.Mode().Perm() != 0o600 {
			t.Fatalf("settings mode = %v, %v", info.Mode().Perm(), err)
		}
		stdinRaw, err := os.ReadFile(captureStdin)
		if err != nil || len(stdinRaw) == 0 || !strings.Contains(string(stdinRaw), "Reply in English.") {
			t.Fatalf("stdin = %q, %v", stdinRaw, err)
		}
	})

	t.Run("missing oauth token does not fail setup", func(t *testing.T) {
		e, out, errb := testEnv(t)
		e.RepoRoot, _ = filepath.Abs("../..")
		root := e.UserHome
		repo := filepath.Join(root, "repo2")
		if err := os.MkdirAll(repo, 0o700); err != nil {
			t.Fatal(err)
		}
		_, capture, _ := setupFakeAgy(t)
		runID := "bbbbbbbbbbbb"
		t.Setenv("TEST_RUN_ID", runID)
		target := filepath.Join(repo, "spec.md")
		if err := os.WriteFile(target, []byte("## Goal\n\nShip it.\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		testsPath := filepath.Join(repo, ".local", "reports", runID+".tests.txt")
		if err := os.MkdirAll(filepath.Dir(testsPath), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(testsPath, []byte(DocReviewTestMarker), 0o644); err != nil {
			t.Fatal(err)
		}
		_ = captureEvents(e)
		manifestPath := writeReviewerManifest(t, repo, runID, map[string]any{
			"kind": "spec", "role": "reviewer", "project": "demo", "phase": "p1",
			"repo": repo, "target": target, "caller": "claude",
			"caller_session": "11111111-1111-4111-8111-111111111111",
			"model":          "gemini-4-neon", "effort": "high", "runtime": "agy",
			"run_id": runID, "session": "jax-demo-spec-" + runID, "no_callback": true,
			"dispatch_start": ISO8601(e.now()),
		})
		if code := RunWorker(e, manifestPath); code != 0 {
			t.Fatalf("worker exit = %d, stdout=%s stderr=%s", code, out.String(), errb.String())
		}
		captured := parseAgyCapture(t, capture)
		if captured["TOKEN_EXISTS"] != "no" || captured["TOKEN_LINK"] != "" {
			t.Fatalf("broken token symlink created: %#v", captured)
		}
		if _, err := os.Stat(captured["HOME"]); !os.IsNotExist(err) {
			t.Fatalf("agyHome survived: %v", err)
		}
		report := filepath.Join(repo, ".local", "reports", runID+".md")
		if _, err := os.Stat(report); err != nil {
			t.Fatalf("report missing: %v", err)
		}
	})

	t.Run("diff review", func(t *testing.T) {
		f := newDiffFixture(t)
		f.h.e.RepoRoot, _ = filepath.Abs("../..")
		f.h.setAgents(true, true, true, true)
		f.addBuilder(t, "bbbbbbbbbbbb", f.headSHA)
		tokenPath := writeAgyToken(t, f.h.e.UserHome)
		_, capture, _ := setupFakeAgy(t)
		runID := "aaaaaaaaaaaa"
		t.Setenv("TEST_RUN_ID", runID)
		f.h.runIDs = []string{runID}
		dispatched, err := DispatchDiffReview(f.h.e, ReviewArgs{
			Diff: "bbbbbbbbbbbb", Phase: "p1", Reviewer: "agy", NoCallback: true,
		})
		if err != nil {
			t.Fatalf("dispatch diff: %v", err)
		}
		if dispatched != runID {
			t.Fatalf("run id = %s", dispatched)
		}
		manifestPath := filepath.Join(f.h.repo, ".local", "runs", runID, "manifest.json")
		if code := RunWorker(f.h.e, manifestPath); code != 0 {
			t.Fatalf("worker exit = %d, stdout=%s stderr=%s", code, f.h.out.String(), f.h.errb.String())
		}
		report := filepath.Join(f.h.repo, ".local", "reports", runID+".md")
		info, err := os.Stat(report)
		if err != nil || info.Mode().Perm() != 0o444 {
			t.Fatalf("report mode = %v, %v", info.Mode().Perm(), err)
		}
		finished := findFinished(f.h.posts)
		if finished == nil || strValue(finished, "verdict") != "approve" {
			t.Fatalf("finished = %+v", finished)
		}
		captured := parseAgyCapture(t, capture)
		if captured["TOKEN_LINK"] != tokenPath || captured["HOME_MODE"] != "700" {
			t.Fatalf("capture = %#v", captured)
		}
		if _, err := os.Stat(captured["HOME"]); !os.IsNotExist(err) {
			t.Fatalf("agyHome survived: %v", err)
		}
		settingsPath := filepath.Join(f.h.repo, ".local", "scratch", runID, "agy-settings.json")
		settingsRaw, err := os.ReadFile(settingsPath)
		if err != nil {
			t.Fatal(err)
		}
		var doc map[string]any
		if err := json.Unmarshal(settingsRaw, &doc); err != nil {
			t.Fatal(err)
		}
		permissions := doc["permissions"].(map[string]any)
		allowItems, _ := permissions["allow"].([]any)
		allow := []string{}
		for _, item := range allowItems {
			allow = append(allow, item.(string))
		}
		wantCmd1 := "command(git diff " + f.baseSHA + ".." + f.headSHA + ")"
		wantCmd2 := "command(git diff --stat " + f.baseSHA + ".." + f.headSHA + ")"
		if !containsString(allow, wantCmd1) || !containsString(allow, wantCmd2) {
			t.Fatalf("diff allow = %#v", allow)
		}
		denyItems, _ := permissions["deny"].([]any)
		for _, item := range denyItems {
			if item.(string) == "command(*)" {
				t.Fatalf("diff deny must not contain command(*): %#v", denyItems)
			}
		}
	})
}
