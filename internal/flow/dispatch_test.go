package flow

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

type dispatchHarness struct {
	t             *testing.T
	root          string
	repo          string
	jaxosHome     string
	dbPath        string
	e             *Env
	out           *bytes.Buffer
	errb          *bytes.Buffer
	tmuxCalls     [][]string
	posts         []map[string]any
	aliveSessions map[string]bool
	onTmuxNew     func(argv []string)
	runIDs        []string
	runIDIndex    int
	exe           string
}

func gitTest(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(),
		"GIT_AUTHOR_NAME=test", "GIT_AUTHOR_EMAIL=test@example.invalid",
		"GIT_COMMITTER_NAME=test", "GIT_COMMITTER_EMAIL=test@example.invalid",
		"GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v (%s)", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

func newDispatchHarness(t *testing.T) *dispatchHarness {
	t.Helper()
	root := t.TempDir()
	repo := filepath.Join(root, "control")
	if err := os.MkdirAll(repo, 0o700); err != nil {
		t.Fatal(err)
	}
	gitTest(t, repo, "init", "-q", "-b", "main")
	if err := os.WriteFile(filepath.Join(repo, ".gitignore"), []byte(".local/\n.jax-os/\nAGENTS.md\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	agents := "## Threat model\n\nmode: internal-single-user\n"
	if err := os.WriteFile(filepath.Join(repo, "AGENTS.md"), []byte(agents), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "README.md"), []byte("base\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	gitTest(t, repo, "add", ".gitignore", "README.md")
	gitTest(t, repo, "commit", "-q", "-m", "base")
	jaxosHome := filepath.Join(root, ".jax-os")
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	dbPath := filepath.Join(jaxosHome, "jaxos.db")
	createWorkflowDB(t, dbPath)
	h := &dispatchHarness{
		t: t, root: root, repo: repo, jaxosHome: jaxosHome, dbPath: dbPath,
		tmuxCalls: nil, aliveSessions: map[string]bool{},
	}
	h.out = &bytes.Buffer{}
	h.errb = &bytes.Buffer{}
	h.e = &Env{
		LookupEnv: func(key string) string {
			switch key {
			case "CLAUDECODE":
				return "1"
			case "CLAUDE_CODE_SESSION_ID":
				return "11111111-1111-4111-8111-111111111111"
			}
			return ""
		},
		Run: h.run,
		Post: func(url string, payload any) (int, map[string]any, error) {
			if event, ok := payload.(map[string]any); ok {
				h.posts = append(h.posts, event)
			}
			return 200, map[string]any{"ok": true}, nil
		},
		Now:           func() time.Time { return time.Date(2026, 12, 4, 12, 0, 0, 0, time.FixedZone("-03", -3*3600)) },
		Sleep:         func(time.Duration) {},
		Stdout:        h.out,
		Stderr:        h.errb,
		Cwd:           func() (string, error) { return h.repo, nil },
		UserHome:      root,
		JaxosHome:     jaxosHome,
		AllowlistRoot: root,
		DBPath:        dbPath,
		APIBaseURL:    "http://127.0.0.1:3100",
		EventsURL:     "http://127.0.0.1:3100/api/workflow/events",
		CallbacksRoot: filepath.Join(jaxosHome, "callbacks"),
		ReadSettings: func() (core.GeneralSettings, error) {
			return core.GeneralSettings{
				ReposRoot: root,
				Integrations: core.Integrations{Agents: core.AgentIntegrations{
					Claude: true, Codex: true, Opencode: true,
				}},
			}, nil
		},
		Which:       func(string) string { return "" },
		Executable:  func() (string, error) { return "/usr/local/bin/jaxos", nil },
		RepoRoot:    repo,
		NewRunID:    h.nextRunID,
		WaitPoll:    time.Millisecond,
		SignalGrace: 50 * time.Millisecond,
	}
	h.exe = writeDispatchExecutable(t, filepath.Join(root, "bin", "jaxos"))
	h.e.Executable = func() (string, error) { return h.exe, nil }
	h.e.LookPath = func(string) (string, error) { return "", exec.ErrNotFound }
	h.writeAgentSettings()
	return h
}

func writeDispatchExecutable(t *testing.T, path string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

func (h *dispatchHarness) nextRunID() string {
	if h.runIDIndex < len(h.runIDs) {
		id := h.runIDs[h.runIDIndex]
		h.runIDIndex++
		return id
	}
	h.runIDIndex++
	return fmt.Sprintf("%012x", h.runIDIndex)
}

func (h *dispatchHarness) run(argv []string, cwd string) RunResult {
	if len(argv) > 0 && argv[0] == "tmux" {
		h.tmuxCalls = append(h.tmuxCalls, argv)
		if len(argv) > 1 && argv[1] == "has-session" {
			session := ""
			for i, arg := range argv {
				if arg == "-t" && i+1 < len(argv) {
					session = argv[i+1]
				}
			}
			if h.aliveSessions[session] {
				return RunResult{Code: 0}
			}
			return RunResult{Code: 1}
		}
		if len(argv) > 1 && argv[1] == "new-session" && h.onTmuxNew != nil {
			h.onTmuxNew(argv)
		}
		return RunResult{}
	}
	return defaultRun(argv, cwd)
}

func dispatchBuildersDocument() map[string]any {
	return map[string]any{
		"default": map[string]any{
			"connection": "xai", "model": "grok-4", "effort": nil,
			"credential": map[string]any{"kind": "native"}, "routing": nil,
		},
		"fallback": map[string]any{
			"connection": "xai", "model": "grok-4", "effort": nil,
			"credential": map[string]any{"kind": "native"}, "routing": nil,
		},
	}
}

func v1ReviewersDocument() map[string]any {
	return map[string]any{
		"claude": map[string]any{"model": "sonnet", "effort": "xhigh"},
		"codex":  map[string]any{"model": "gpt-5.6-luna", "effort": "xhigh"},
	}
}

func v2ReviewersDocument() map[string]any {
	return map[string]any{
		"claude": map[string]any{"model": "sonnet", "effort": "xhigh"},
		"codex":  map[string]any{"model": "gpt-5.6-luna", "effort": "xhigh"},
		"agy":    map[string]any{"model": "gemini-4-neon", "effort": "high"},
	}
}

func (h *dispatchHarness) writeAgentSettingsDocument(doc map[string]any) {
	raw, err := json.Marshal(doc)
	if err != nil {
		h.t.Fatal(err)
	}
	path := filepath.Join(h.jaxosHome, "agent-settings.json")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		h.t.Fatal(err)
	}
}

func (h *dispatchHarness) writeAgentSettingsV1(reviewers map[string]any) {
	h.writeAgentSettingsDocument(map[string]any{
		"schema_version":   1,
		"revision":         strings.Repeat("a", 32),
		"reviewers":        reviewers,
		"builders":         dispatchBuildersDocument(),
		"source_revisions": map[string]any{"opencode.json": "absent", "opencode.jsonc": "absent"},
	})
}

func (h *dispatchHarness) writeAgentSettingsV2(reviewers, routing map[string]any, builders any) {
	h.writeAgentSettingsDocument(map[string]any{
		"schema_version":   2,
		"revision":         strings.Repeat("b", 32),
		"reviewers":        reviewers,
		"reviewer_routing": routing,
		"builders":         builders,
		"source_revisions": map[string]any{"opencode.json": "absent", "opencode.jsonc": "absent"},
	})
}

func (h *dispatchHarness) writeAgentSettings() {
	h.writeAgentSettingsV1(v1ReviewersDocument())
}

func (h *dispatchHarness) setAgents(claude, codex, opencode, agy bool) {
	h.e.ReadSettings = func() (core.GeneralSettings, error) {
		return core.GeneralSettings{
			ReposRoot: h.root,
			Integrations: core.Integrations{Agents: core.AgentIntegrations{
				Claude: claude, Codex: codex, Opencode: opencode, Agy: agy,
			}},
		}, nil
	}
}

func createWorkflowDB(t *testing.T, path string) {
	t.Helper()
	handle, err := db.OpenFile(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}
}

func (h *dispatchHarness) insertEvent(runID, project, role, kind string, payload map[string]any) {
	h.t.Helper()
	handle, err := db.OpenFile(context.Background(), h.dbPath)
	if err != nil {
		h.t.Fatal(err)
	}
	defer func() { _ = handle.Close() }()
	run := runID
	if _, err := db.InsertWorkflowEvent(context.Background(), handle.Writer(), core.IngressEvent{
		RunID: &run, Project: project, Role: role, Type: kind,
		Source: "deterministic", Emitter: "wrapper", Payload: payload,
	}, false, false, time.Now().UTC()); err != nil {
		h.t.Fatal(err)
	}
}

func (h *dispatchHarness) writeFile(rel, content string, mode os.FileMode) string {
	h.t.Helper()
	path := filepath.Join(h.repo, rel)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		h.t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), mode); err != nil {
		h.t.Fatal(err)
	}
	return path
}

func (h *dispatchHarness) lastPost(eventType string) map[string]any {
	for i := len(h.posts) - 1; i >= 0; i-- {
		if strValue(h.posts[i], "type") == eventType {
			return h.posts[i]
		}
	}
	return nil
}

func TestDispatchReviewDocRoutingAndDisabledRefusal(t *testing.T) {
	t.Run("uninitialized install uses default routing without fallback labels", func(t *testing.T) {
		h := newDispatchHarness(t)
		if err := os.Remove(filepath.Join(h.jaxosHome, "agent-settings.json")); err != nil {
			t.Fatal(err)
		}
		h.runIDs = []string{"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
		specPath := h.writeFile("spec.md", "## Goal\n\nDo the thing.\n", 0o600)
		h.setAgents(true, false, true, true)
		runID, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
		if err != nil {
			t.Fatalf("dispatch: %v", err)
		}
		if runID != "aaaaaaaaaaaa" {
			t.Fatalf("run id = %s", runID)
		}
		if len(h.tmuxCalls) == 0 {
			t.Fatal("tmux new-session not called")
		}
		command := h.tmuxCalls[len(h.tmuxCalls)-1][len(h.tmuxCalls[len(h.tmuxCalls)-1])-1]
		if !strings.Contains(command, "env -u ANTIGRAVITY_CSRF_TOKEN -u ANTIGRAVITY_LS_ADDRESS JAXFLOW_ONESHOT=1 JAXOS_HOME="+shellQuote(h.jaxosHome)) || !strings.Contains(command, "--run-worker") ||
			!strings.Contains(command, shellQuote(h.exe)+" flow --run-worker ") {
			t.Fatalf("dispatch command = %q", command)
		}
		manifest, err := readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", runID, "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		if strValue(manifest, "kind") != "spec" || strValue(manifest, "runtime") != "agy" ||
			strValue(manifest, "target") != specPath || strValue(manifest, "model") != "gemini-4-neon" ||
			strValue(manifest, "effort") != "high" {
			t.Fatalf("manifest = %+v", manifest)
		}
		if _, hasFallback := manifest["fallback"]; hasFallback {
			t.Fatalf("manifest must not carry fallback: %+v", manifest)
		}
		marker, err := os.ReadFile(filepath.Join(h.repo, ".local", "reports", runID+".tests.txt"))
		if err != nil || string(marker) != DocReviewTestMarker {
			t.Fatalf("marker = %q, %v", marker, err)
		}
		started := h.lastPost("run-started")
		if started == nil || strValue(started, "project") != "control" {
			t.Fatalf("started = %+v", started)
		}
		if strings.Contains(h.out.String(), "(fallback") {
			t.Fatalf("stdout = %q", h.out.String())
		}

		h.setAgents(true, false, true, false)
		runID, err = DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p2"})
		if err != nil {
			t.Fatalf("claude-only dispatch: %v", err)
		}
		manifest, err = readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", runID, "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		if strValue(manifest, "runtime") != "claude" {
			t.Fatalf("manifest = %+v", manifest)
		}
		if _, hasFallback := manifest["fallback"]; hasFallback {
			t.Fatalf("manifest must not carry fallback: %+v", manifest)
		}
		if strings.Contains(h.out.String(), "(fallback") {
			t.Fatalf("stdout = %q", h.out.String())
		}
	})

	t.Run("v2 configured routing supports same runtime and agy", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.writeAgentSettingsV2(v2ReviewersDocument(), map[string]any{
			"claude": "claude", "codex": "agy", "agy": "codex",
		}, nil)
		h.runIDs = []string{"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
		specPath := h.writeFile("spec.md", "## Goal\n\nDo the thing.\n", 0o600)
		h.setAgents(true, true, true, true)
		runID, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
		if err != nil {
			t.Fatalf("same runtime dispatch: %v", err)
		}
		manifest, err := readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", runID, "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		if strValue(manifest, "runtime") != "claude" || strValue(manifest, "caller") != "claude" {
			t.Fatalf("manifest = %+v", manifest)
		}
		if _, hasFallback := manifest["fallback"]; hasFallback {
			t.Fatalf("manifest must not carry fallback: %+v", manifest)
		}
		if strings.Contains(h.out.String(), "(fallback") {
			t.Fatalf("stdout = %q", h.out.String())
		}
		h.e.LookupEnv = func(key string) string {
			switch key {
			case "CODEX_THREAD_ID":
				return "22222222-2222-4222-8222-222222222222"
			case "CLAUDE_CODE_SESSION_ID":
				return "11111111-1111-4111-8111-111111111111"
			case "CLAUDECODE":
				return "1"
			}
			return ""
		}
		runID, err = DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p2", From: "codex"})
		if err != nil {
			t.Fatalf("codex dispatch: %v", err)
		}
		manifest, err = readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", runID, "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		if strValue(manifest, "runtime") != "agy" || strValue(manifest, "model") != "gemini-4-neon" ||
			strValue(manifest, "effort") != "high" {
			t.Fatalf("manifest = %+v", manifest)
		}
	})

	t.Run("configured reviewer disabled refuses with hint", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.writeAgentSettingsV2(v2ReviewersDocument(), map[string]any{
			"claude": "codex", "codex": "claude", "agy": "codex",
		}, nil)
		h.setAgents(true, false, true, true)
		specPath := h.writeFile("spec.md", "## Goal\n\nDo the thing.\n", 0o600)
		_, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "reviewer-agent-disabled" {
			t.Fatalf("err = %v", err)
		}
		for _, want := range []string{"codex", "claude", "claude, agy"} {
			if !strings.Contains(refusal.Hint, want) {
				t.Fatalf("hint %q missing %q", refusal.Hint, want)
			}
		}
	})

	t.Run("reviewer override", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.writeAgentSettingsV2(v2ReviewersDocument(), map[string]any{
			"claude": "claude", "codex": "claude", "agy": "codex",
		}, nil)
		h.runIDs = []string{"aaaaaaaaaaaa"}
		specPath := h.writeFile("spec.md", "## Goal\n\nDo the thing.\n", 0o600)
		h.setAgents(true, false, true, true)
		runID, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1", Reviewer: "agy"})
		if err != nil {
			t.Fatalf("override agy: %v", err)
		}
		manifest, err := readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", runID, "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		if strValue(manifest, "runtime") != "agy" {
			t.Fatalf("manifest = %+v", manifest)
		}
		_, err = DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p2", Reviewer: "codex"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "reviewer-agent-disabled" || !strings.Contains(refusal.Hint, "claude, agy") || !strings.Contains(refusal.Hint, "codex") {
			t.Fatalf("disabled override: %v", err)
		}
		_, err = DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p3", Reviewer: "bogus"})
		refusal, ok = asRefusal(err)
		if !ok || refusal.Code != "reviewer-invalid" {
			t.Fatalf("invalid override: %v", err)
		}
	})

	t.Run("all reviewers disabled refuses no-reviewer-agent", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.setAgents(false, false, true, false)
		specPath := h.writeFile("spec.md", "## Goal\n\nDo the thing.\n", 0o600)
		_, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "no-reviewer-agent" {
			t.Fatalf("err = %v", err)
		}
		for _, want := range []string{"Claude", "Codex", "Antigravity"} {
			if !strings.Contains(refusal.Hint, want) {
				t.Fatalf("hint %q missing %q", refusal.Hint, want)
			}
		}
	})

	t.Run("malformed agent settings fails closed", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.setAgents(true, true, true, true)
		path := filepath.Join(h.jaxosHome, "agent-settings.json")
		if err := os.WriteFile(path, []byte("{broken"), 0o600); err != nil {
			t.Fatal(err)
		}
		specPath := h.writeFile("spec.md", "## Goal\n\nDo the thing.\n", 0o600)
		_, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "agent-settings-malformed" {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("null builders refuses SelectBuilderProfile", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.writeAgentSettingsV2(v2ReviewersDocument(), map[string]any{
			"claude": "codex", "codex": "claude", "agy": "codex",
		}, nil)
		h.setAgents(true, true, true, true)
		_, err := SelectBuilderProfile(h.e, false, "", "", "")
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "agent-settings-uninitialized" {
			t.Fatalf("err = %v", err)
		}
	})

	t.Run("cli --reviewer agy parses and dispatches", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.runIDs = []string{"eeeeeeeeeeee"}
		h.setAgents(true, true, true, true)
		specPath := h.writeFile("spec.md", "## Goal\n\nDo the thing.\n", 0o600)
		code := runReviewCLI(h.e, []string{"--spec", specPath, "--reviewer", "agy"})
		if code != OK {
			t.Fatalf("exit = %d out=%q err=%q", code, h.out.String(), h.errb.String())
		}
		manifest, err := readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", "eeeeeeeeeeee", "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		if strValue(manifest, "runtime") != "agy" {
			t.Fatalf("manifest = %+v", manifest)
		}
	})

	t.Run("v1 upgrade preserved while v2 disabled refuses", func(t *testing.T) {
		h := newDispatchHarness(t)
		h.writeAgentSettingsV1(map[string]any{
			"claude": map[string]any{"model": "claude-opus-custom", "effort": "max"},
			"codex":  map[string]any{"model": "gpt-5.6-luna", "effort": "xhigh"},
		})
		h.runIDs = []string{"aaaaaaaaaaaa"}
		h.setAgents(true, false, true, false)
		specPath := h.writeFile("spec.md", "## Goal\n\nDo the thing.\n", 0o600)
		runID, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
		if err != nil {
			t.Fatalf("v1 dispatch: %v", err)
		}
		manifest, err := readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", runID, "manifest.json"))
		if err != nil {
			t.Fatal(err)
		}
		if strValue(manifest, "runtime") != "claude" || strValue(manifest, "model") != "claude-opus-custom" ||
			strValue(manifest, "effort") != "max" {
			t.Fatalf("manifest = %+v", manifest)
		}
		if _, hasFallback := manifest["fallback"]; hasFallback {
			t.Fatalf("manifest must not carry fallback: %+v", manifest)
		}
		if strings.Contains(h.out.String(), "(fallback") {
			t.Fatalf("stdout = %q", h.out.String())
		}

		h.writeAgentSettingsV2(v2ReviewersDocument(), map[string]any{
			"claude": "codex", "codex": "claude", "agy": "codex",
		}, nil)
		_, err = DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p2"})
		refusal, ok := asRefusal(err)
		if !ok || refusal.Code != "reviewer-agent-disabled" {
			t.Fatalf("v2 disabled: %v", err)
		}
	})
}

func TestDispatchBuildReservesWorktreeAndCopiesAgents(t *testing.T) {
	h := newDispatchHarness(t)
	h.runIDs = []string{"aaaaaaaaaaaa"}
	planPath := h.writeFile("plan.md", "# Plan\n\nDo it.\n", 0o600)
	runID, err := DispatchBuild(h.e, BuildArgs{
		Plan: planPath, Phase: "p1", Branch: "feat/p1", Whitelist: "internal/", Verify: "true",
	})
	if err != nil {
		t.Fatalf("dispatch: %v", err)
	}
	worktree := filepath.Join(h.root, "control-feat-p1")
	if info, err := os.Stat(worktree); err != nil || !info.IsDir() {
		t.Fatalf("worktree missing: %v", err)
	}
	if _, err := os.Stat(filepath.Join(worktree, "AGENTS.md")); err != nil {
		t.Fatalf("AGENTS.md not copied: %v", err)
	}
	manifest, err := readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", runID, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	reservationOwned, _ := manifest["reservation_owned"].(bool)
	if strValue(manifest, "kind") != "build" || strValue(manifest, "branch") != "feat/p1" ||
		strValue(manifest, "requested_profile") != "default" || !reservationOwned {
		t.Fatalf("manifest = %+v", manifest)
	}
}

func TestDispatchBuildLegacyFlagsRefused(t *testing.T) {
	h := newDispatchHarness(t)
	planPath := h.writeFile("plan.md", "# Plan\n", 0o600)
	_, err := DispatchBuild(h.e, BuildArgs{
		Plan: planPath, Phase: "p1", Branch: "feat/p1", Whitelist: "internal/", Verify: "true",
		Builder: "opencode-grok",
	})
	refusal, ok := asRefusal(err)
	if !ok || refusal.Code != "agent-settings-override" {
		t.Fatalf("err = %v", err)
	}
}

func seedResumeCheckpoint(t *testing.T, h *dispatchHarness, base, worktree, planPath, whitelistEntry string) string {
	t.Helper()
	priorID := "aaaaaaaaaaaa"
	prior := map[string]any{
		"kind": "build", "role": "builder", "project": "control", "phase": "p1",
		"repo": h.repo, "worktree": worktree, "branch": "feat/p1", "target": "feat/p1",
		"base_sha": base, "plan_path": planPath, "whitelist": []any{whitelistEntry},
		"verify": "true", "requested_profile": "default", "root_build_run_id": priorID,
		"runtime": "opencode-builder", "run_id": priorID,
	}
	runDir := filepath.Join(h.repo, ".local", "runs", priorID)
	if err := os.MkdirAll(runDir, 0o700); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(prior)
	if err := os.WriteFile(filepath.Join(runDir, "manifest.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	state, err := CaptureWorkState(h.e, worktree, planPath)
	if err != nil {
		t.Fatalf("capture: %v", err)
	}
	checkpoint := ResumeCheckpoint{
		Version: 1, RunID: priorID, RootBuildRunID: priorID, Repo: h.repo,
		Worktree: worktree, Branch: "feat/p1", Base: base, Outcome: "failure",
		PlanRevision: state.PlanSHA256, WorkState: state,
	}
	if err := writeCheckpoint(checkpointPath(h.repo, priorID), checkpoint); err != nil {
		t.Fatal(err)
	}
	h.insertEvent(priorID, "control", "builder", "run-started", map[string]any{
		"phase": "p1", "runtime": "opencode-builder", "kind": "build", "target": "feat/p1",
		"repo": h.repo, "requested_profile": "default", "root_build_run_id": priorID,
		"session": "jax-control-build-" + priorID, "verify": "true",
	})
	h.insertEvent(priorID, "control", "builder", "run-finished", map[string]any{
		"phase": "p1", "exit_code": 1, "contract_status": "ok", "result": "failure",
		"head_sha": state.Head,
	})
	return priorID
}

func setupResumeFixture(t *testing.T) (*dispatchHarness, string, string, string, string) {
	t.Helper()
	h := newDispatchHarness(t)
	base := gitTest(t, h.repo, "rev-parse", "HEAD")
	planPath := h.writeFile("plan.md", "# Plan\n", 0o600)
	worktree := filepath.Join(h.root, "control-feat-p1")
	gitTest(t, h.repo, "worktree", "add", "-q", "-b", "feat/p1", worktree, base)
	if err := os.WriteFile(filepath.Join(worktree, "work.txt"), []byte("one\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	gitTest(t, worktree, "add", "work.txt")
	gitTest(t, worktree, "commit", "-q", "-m", "work")
	priorID := seedResumeCheckpoint(t, h, base, worktree, planPath, "internal/")
	return h, priorID, worktree, planPath, base
}

func TestDispatchResumeReleasesClaimBeforeTmux(t *testing.T) {
	h, priorID, worktree, _, _ := setupResumeFixture(t)
	h.runIDs = []string{"bbbbbbbbbbbb"}
	lockPath := filepath.Join(h.repo, ".local", "runs", "locks", hashText(ResolveLoose(worktree)))
	claimableAtTmux := false
	h.onTmuxNew = func(argv []string) {
		claim, lockErr := configedit.ClaimLock(lockPath)
		if lockErr == nil {
			claimableAtTmux = true
			_ = claim.Close()
		}
	}
	runID, err := DispatchBuild(h.e, BuildArgs{Resume: priorID})
	if err != nil {
		t.Fatalf("resume: %v", err)
	}
	if runID != "bbbbbbbbbbbb" {
		t.Fatalf("run id = %s", runID)
	}
	if !claimableAtTmux {
		t.Fatal("worktree_claim was still held when tmux new-session ran")
	}
	manifest, err := readManifestNoFollow(filepath.Join(h.repo, ".local", "runs", runID, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	reservationOwned, _ := manifest["reservation_owned"].(bool)
	if strValue(manifest, "resumes_run_id") != priorID || reservationOwned {
		t.Fatalf("manifest = %+v", manifest)
	}
}

func TestDispatchResumeStateChangedRefused(t *testing.T) {
	h, priorID, worktree, _, _ := setupResumeFixture(t)
	if err := os.WriteFile(filepath.Join(worktree, "work.txt"), []byte("changed\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	h.runIDs = []string{"bbbbbbbbbbbb"}
	_, err := DispatchBuild(h.e, BuildArgs{Resume: priorID})
	refusal, ok := asRefusal(err)
	if !ok || refusal.Code != "resume-state-changed" {
		t.Fatalf("err = %v", err)
	}
}

func TestDispatchResumeAndWorkerAllowCheckpointedTrackedEdits(t *testing.T) {
	h := newDispatchHarness(t)
	h.e.RepoRoot, _ = filepath.Abs("../..")
	base := gitTest(t, h.repo, "rev-parse", "HEAD")
	specPath := h.writeFile("spec.md", "## Goal\n\nResume edits.\n", 0o600)
	planPath := h.writeFile("plan.md", "# Plan\n\nSpec: "+specPath+"\n", 0o600)
	worktree := filepath.Join(h.root, "control-feat-p1")
	gitTest(t, h.repo, "worktree", "add", "-q", "-b", "feat/p1", worktree, base)
	if err := os.WriteFile(filepath.Join(worktree, "work.txt"), []byte("committed\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	gitTest(t, worktree, "add", "work.txt")
	gitTest(t, worktree, "commit", "-q", "-m", "work")

	// Uncommitted tracked modification present when the checkpoint is captured.
	if err := os.WriteFile(filepath.Join(worktree, "work.txt"), []byte("unfinished edit\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	priorID := seedResumeCheckpoint(t, h, base, worktree, planPath, "work.txt")

	h.e.Post = func(url string, payload any) (int, map[string]any, error) {
		if event, ok := payload.(map[string]any); ok {
			h.posts = append(h.posts, event)
			if strValue(event, "type") == "run-started" {
				if p, ok := event["payload"].(map[string]any); ok {
					h.insertEvent(strValue(event, "run_id"), strValue(event, "project"), strValue(event, "role"), "run-started", p)
				}
			}
		}
		return 200, map[string]any{"ok": true}, nil
	}

	h.runIDs = []string{"bbbbbbbbbbbb"}
	resumeRunID, err := DispatchBuild(h.e, BuildArgs{Resume: priorID})
	if err != nil {
		t.Fatalf("resume dispatch with checkpointed tracked edit failed: %v", err)
	}

	bin := t.TempDir()
	fakeOpencode := filepath.Join(bin, "opencode")
	if err := os.WriteFile(fakeOpencode, []byte("#!/bin/sh\nprintf '{\"provider\":{\"xai\":{\"models\":{\"jaxflow-builder-default\":{\"id\":\"grok-4\"}}}}}\\n'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))

	manifestPath := filepath.Join(h.repo, ".local", "runs", resumeRunID, "manifest.json")
	manifest, err := readManifestNoFollow(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := prepareBuilderLaunch(h.e, manifest, manifestPath, h.repo, worktree); err != nil {
		t.Fatalf("prepareBuilderLaunch refused valid checkpointed tracked edit: %v", err)
	}

	// Fresh build on the same dirty worktree must still be refused with dirty-tracked-tree.
	freshID := "cccccccccccc"
	freshManifest := map[string]any{
		"kind": "build", "role": "builder", "project": "control", "phase": "p1",
		"repo": h.repo, "worktree": worktree, "branch": "feat/p1", "target": "feat/p1",
		"base_sha": base, "plan_path": planPath, "whitelist": []any{"work.txt"},
		"verify": "true", "runtime": "opencode-grok", "model": "xai/grok-4", "effort": "n/a",
		"run_id": freshID, "session": "jax-control-build-" + freshID,
	}
	_, freshErr := prepareBuilderLaunch(h.e, freshManifest, filepath.Join(h.repo, ".local", "runs", freshID, "manifest.json"), h.repo, worktree)
	if refusal, ok := asRefusal(freshErr); !ok || refusal.Code != "dirty-tracked-tree" {
		t.Fatalf("fresh build on dirty worktree = %v, want dirty-tracked-tree", freshErr)
	}
}

func TestDispatchBuildRollsBackOnHubUnreachable(t *testing.T) {
	for _, tc := range postTransportCases() {
		t.Run(tc.name, func(t *testing.T) {
			h := newDispatchHarness(t)
			h.runIDs = []string{"aaaaaaaaaaaa"}
			writeClaudeSettings(t, filepath.Join(h.e.UserHome, ".claude"), "jaxflow-hook claude-callback")
			out, errb := captureStreams(h.e)
			stubPostTransport(t, h.e, tc)
			planPath := h.writeFile("plan.md", "# Plan\n", 0o600)
			_, err := DispatchBuild(h.e, BuildArgs{
				Plan: planPath, Phase: "p1", Branch: "feat/p1", Whitelist: "internal/", Verify: "true",
			})
			if err == nil {
				t.Fatal("build dispatch accepted a transport failure")
			}
			assertTransportRefusal(t, h.e, out, errb, err, tc.wantTarget, tc.wantKind, tc.secrets...)
			for _, argv := range h.tmuxCalls {
				if len(argv) > 1 && argv[1] == "new-session" {
					t.Fatalf("worker was launched after a failed POST: %v", argv)
				}
			}
			if _, statErr := os.Stat(filepath.Join(h.repo, ".local", "runs", "aaaaaaaaaaaa")); !os.IsNotExist(statErr) {
				t.Fatalf("manifest survived rollback: %v", statErr)
			}
			if _, statErr := os.Stat(filepath.Join(h.root, "control-feat-p1")); !os.IsNotExist(statErr) {
				t.Fatalf("worktree survived rollback: %v", statErr)
			}
			if code := h.e.run([]string{"git", "show-ref", "--verify", "--quiet", "refs/heads/feat/p1"}, h.repo).Code; code == 0 {
				t.Fatal("branch survived rollback")
			}
		})
	}
}

func TestDispatchReviewRollsBackOnHubUnreachable(t *testing.T) {
	for _, tc := range postTransportCases() {
		t.Run(tc.name, func(t *testing.T) {
			h := newDispatchHarness(t)
			h.runIDs = []string{"bbbbbbbbbbbb"}
			specPath := h.writeFile("spec.md", "## Goal\n\nDo the thing.\n", 0o600)
			writeClaudeSettings(t, filepath.Join(h.e.UserHome, ".claude"), "jaxflow-hook claude-callback")
			out, errb := captureStreams(h.e)
			stubPostTransport(t, h.e, tc)
			_, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
			if err == nil {
				t.Fatal("review dispatch accepted a transport failure")
			}
			assertTransportRefusal(t, h.e, out, errb, err, tc.wantTarget, tc.wantKind, tc.secrets...)
			for _, argv := range h.tmuxCalls {
				if len(argv) > 1 && argv[1] == "new-session" {
					t.Fatalf("reviewer was launched after a failed POST: %v", argv)
				}
			}
			if _, statErr := os.Stat(filepath.Join(h.repo, ".local", "runs", "bbbbbbbbbbbb")); !os.IsNotExist(statErr) {
				t.Fatalf("manifest survived rollback: %v", statErr)
			}
			if _, statErr := os.Stat(filepath.Join(h.repo, ".local", "reports", "bbbbbbbbbbbb.tests.txt")); !os.IsNotExist(statErr) {
				t.Fatalf("tests marker survived rollback: %v", statErr)
			}
		})
	}
}

func TestWorktreeClaimRetrySucceedsAfterContention(t *testing.T) {
	h := newDispatchHarness(t)
	worktree := filepath.Join(h.root, "wt")
	if err := os.MkdirAll(worktree, 0o700); err != nil {
		t.Fatal(err)
	}
	first, err := worktreeClaim(h.repo, worktree)
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		time.Sleep(100 * time.Millisecond)
		_ = first.Close()
	}()
	h.e.WorkerLockRetry = 2 * time.Second
	h.e.WorkerLockBackoff = 10 * time.Millisecond
	claim, err := worktreeClaimRetry(h.e, h.repo, worktree)
	if err != nil {
		t.Fatalf("retry failed: %v", err)
	}
	_ = claim.Close()
}

func TestWriteCallbackFileRefusesSymlinks(t *testing.T) {
	sessionID := "11111111-1111-4111-8111-111111111111"
	runID := "aaaaaaaaaaaa"

	t.Run("symlinked session dir", func(t *testing.T) {
		h := newDispatchHarness(t)
		outside := t.TempDir()
		if err := os.MkdirAll(h.e.CallbacksRoot, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(outside, filepath.Join(h.e.CallbacksRoot, sessionID)); err != nil {
			t.Fatal(err)
		}
		manifest := map[string]any{
			"caller": "claude", "caller_session": sessionID, "run_id": runID, "kind": "build", "no_callback": false,
		}
		writeCallbackPointer(h.e, manifest)
		sendCallback(h.e, manifest, "build", "success", nil, nil, nil, "ok", false)

		entries, err := os.ReadDir(outside)
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 0 {
			t.Fatalf("external dir was modified via symlinked session dir: %v", entries)
		}
		if !strings.Contains(h.errb.String(), "path-unsafe") {
			t.Fatalf("expected path-unsafe on stderr, got %q", h.errb.String())
		}
	})

	t.Run("symlinked callbacks root", func(t *testing.T) {
		h := newDispatchHarness(t)
		outside := t.TempDir()
		if err := os.Symlink(outside, h.e.CallbacksRoot); err != nil {
			t.Fatal(err)
		}
		manifest := map[string]any{
			"caller": "claude", "caller_session": sessionID, "run_id": runID, "kind": "spec", "no_callback": false,
		}
		writeCallbackPointer(h.e, manifest)
		sendCallback(h.e, manifest, "spec", "approve", nil, nil, nil, "ok", false)

		entries, err := os.ReadDir(outside)
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 0 {
			t.Fatalf("external dir was modified via symlinked callbacks root: %v", entries)
		}
		if !strings.Contains(h.errb.String(), "path-unsafe") {
			t.Fatalf("expected path-unsafe on stderr, got %q", h.errb.String())
		}
	})

	t.Run("symlinked target files", func(t *testing.T) {
		h := newDispatchHarness(t)
		outside := t.TempDir()
		sentinelJSON := filepath.Join(outside, "sentinel.json")
		sentinelLine := filepath.Join(outside, "sentinel.line")
		if err := os.WriteFile(sentinelJSON, []byte("untouched-json"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(sentinelLine, []byte("untouched-line"), 0o600); err != nil {
			t.Fatal(err)
		}
		sessionDir := filepath.Join(h.e.CallbacksRoot, sessionID)
		if err := os.MkdirAll(sessionDir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(sentinelJSON, filepath.Join(sessionDir, runID+".json")); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(sentinelLine, filepath.Join(sessionDir, runID+".line")); err != nil {
			t.Fatal(err)
		}
		manifest := map[string]any{
			"caller": "claude", "caller_session": sessionID, "run_id": runID, "kind": "build", "no_callback": false,
		}
		writeCallbackPointer(h.e, manifest)
		sendCallback(h.e, manifest, "build", "success", nil, nil, nil, "ok", false)

		gotJSON, _ := os.ReadFile(sentinelJSON)
		gotLine, _ := os.ReadFile(sentinelLine)
		if string(gotJSON) != "untouched-json" || string(gotLine) != "untouched-line" {
			t.Fatalf("symlink targets clobbered: json=%q line=%q", gotJSON, gotLine)
		}
		for _, want := range []string{
			"callback pointer write failed: " + runID + " path-unsafe",
			"callback delivery failed: " + runID + " path-unsafe",
		} {
			if !strings.Contains(h.errb.String(), want) {
				t.Fatalf("stderr = %q, want %q", h.errb.String(), want)
			}
		}
	})

	t.Run("safe regular write succeeds", func(t *testing.T) {
		h := newDispatchHarness(t)
		manifest := map[string]any{
			"caller": "claude", "caller_session": sessionID, "run_id": runID, "kind": "build", "no_callback": false,
		}
		sessionDir := filepath.Join(h.e.CallbacksRoot, sessionID)
		if err := os.MkdirAll(sessionDir, 0o700); err != nil {
			t.Fatal(err)
		}
		for _, suffix := range []string{".json", ".line"} {
			if err := os.WriteFile(filepath.Join(sessionDir, runID+suffix), []byte("stale-sentinel"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		writeCallbackPointer(h.e, manifest)
		sendCallback(h.e, manifest, "build", "success", nil, nil, nil, "ok", false)

		wantJSON := `{"run_id":"aaaaaaaaaaaa","kind":"build"}`
		jsonRaw, err := os.ReadFile(filepath.Join(sessionDir, runID+".json"))
		if err != nil || string(jsonRaw) != wantJSON {
			t.Fatalf("pointer json = %q, %v; want %q", jsonRaw, err, wantJSON)
		}
		wantLine := "[JAXFLOW] build " + runID + " finished — success — no report\n"
		lineRaw, err := os.ReadFile(filepath.Join(sessionDir, runID+".line"))
		if err != nil || string(lineRaw) != wantLine {
			t.Fatalf("callback line = %q, %v; want %q", lineRaw, err, wantLine)
		}
		for _, suffix := range []string{".json", ".line"} {
			info, err := os.Stat(filepath.Join(sessionDir, runID+suffix))
			if err != nil {
				t.Fatalf("stat %s: %v", suffix, err)
			}
			if info.Mode().Perm() != 0o600 {
				t.Fatalf("%s mode = %o, want 0600", suffix, info.Mode().Perm())
			}
		}
	})
}

func TestDispatchJaxflowAliasUsesDirectRunWorker(t *testing.T) {
	h := newDispatchHarness(t)
	alias := filepath.Join(h.root, "bin", "jaxflow")
	if err := os.Symlink(h.exe, alias); err != nil {
		t.Fatal(err)
	}
	h.e.Executable = func() (string, error) { return alias, nil }
	h.runIDs = []string{"aaaaaaaaaaaa"}
	specPath := h.writeFile("spec.md", "## Goal\n", 0o600)
	if _, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"}); err != nil {
		t.Fatalf("dispatch: %v", err)
	}
	calls := h.tmuxCalls[len(h.tmuxCalls)-1]
	command := calls[len(calls)-1]
	if !strings.Contains(command, "env -u ANTIGRAVITY_CSRF_TOKEN -u ANTIGRAVITY_LS_ADDRESS JAXFLOW_ONESHOT=1 JAXOS_HOME="+shellQuote(h.jaxosHome)+" "+shellQuote(alias)+" --run-worker ") {
		t.Fatalf("dispatch command = %q", command)
	}
	if strings.Contains(command, " flow --run-worker ") {
		t.Fatalf("jaxflow alias must not receive the flow subcommand: %q", command)
	}
}

func TestDispatchFallsBackToLookPathWhenExecutableInvalid(t *testing.T) {
	cases := []struct {
		name string
		path func(t *testing.T, root string) (string, error)
		skip bool
	}{
		{"missing", func(t *testing.T, root string) (string, error) {
			return filepath.Join(root, "missing-jaxos"), nil
		}, false},
		{"stale-error", func(t *testing.T, root string) (string, error) {
			return filepath.Join(root, "stale-jaxos"), os.ErrNotExist
		}, false},
		{"not-executable", func(t *testing.T, root string) (string, error) {
			return writeDispatchCandidate(t, filepath.Join(root, "jaxos-600"), 0o600), nil
		}, false},
		{"group-only-execute", func(t *testing.T, root string) (string, error) {
			return writeDispatchCandidate(t, filepath.Join(root, "jaxos-055"), 0o055), nil
		}, os.Geteuid() == 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.skip {
				t.Skip("root bypasses execute-permission checks")
			}
			h := newDispatchHarness(t)
			badPath, badErr := tc.path(t, h.root)
			h.e.Executable = func() (string, error) { return badPath, badErr }
			fallback := filepath.Join(h.root, "path-bin", "jaxos")
			capturePath := filepath.Join(h.root, "fallback-invoked.txt")
			if err := os.MkdirAll(filepath.Dir(fallback), 0o755); err != nil {
				t.Fatal(err)
			}
			script := fmt.Sprintf("#!/bin/sh\nprintf '%%s\\n%%s\\n%%s\\n%%s\\n' \"$JAXFLOW_ONESHOT\" \"$1\" \"$2\" \"$3\" > %s\n", shellQuote(capturePath))
			if err := os.WriteFile(fallback, []byte(script), 0o755); err != nil {
				t.Fatal(err)
			}
			h.e.LookPath = func(name string) (string, error) {
				if name != "jaxos" {
					t.Fatalf("lookPath name = %q", name)
				}
				return fallback, nil
			}
			h.runIDs = []string{"aaaaaaaaaaaa"}
			specPath := h.writeFile("spec.md", "## Goal\n", 0o600)
			if _, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"}); err != nil {
				t.Fatalf("dispatch: %v", err)
			}
			calls := h.tmuxCalls[len(h.tmuxCalls)-1]
			command := calls[len(calls)-1]
			if !strings.Contains(command, shellQuote(fallback)+" flow --run-worker ") {
				t.Fatalf("dispatch command = %q", command)
			}
			execCmd := exec.Command("sh", "-c", command)
			execCmd.Dir = h.repo
			if out, err := execCmd.CombinedOutput(); err != nil {
				t.Fatalf("execute fallback worker command %q: %v\n%s", command, err, out)
			}
			captured, err := os.ReadFile(capturePath)
			if err != nil {
				t.Fatalf("read fallback capture: %v", err)
			}
			wantManifest := filepath.Join(manifestDir(h.repo, "aaaaaaaaaaaa"), "manifest.json")
			wantCapture := strings.Join([]string{"1", "flow", "--run-worker", wantManifest}, "\n") + "\n"
			if string(captured) != wantCapture {
				t.Fatalf("fallback invocation = %q, want %q", string(captured), wantCapture)
			}
		})
	}
}

func TestDispatchRefusesBeforeSideEffectsWhenNoExecutable(t *testing.T) {
	cases := []struct {
		name string
		path func(t *testing.T, root string) (string, error)
		skip bool
	}{
		{"not-executable", func(t *testing.T, root string) (string, error) {
			return writeDispatchCandidate(t, filepath.Join(root, "jaxos-600"), 0o600), nil
		}, false},
		{"group-only-execute", func(t *testing.T, root string) (string, error) {
			return writeDispatchCandidate(t, filepath.Join(root, "jaxos-055"), 0o055), nil
		}, os.Geteuid() == 0},
		{"reserved", func(t *testing.T, root string) (string, error) {
			return writeDispatchCandidate(t, filepath.Join(root, "jax-init"), 0o755), nil
		}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.skip {
				t.Skip("root bypasses execute-permission checks")
			}
			h := newDispatchHarness(t)
			badPath, badErr := tc.path(t, h.root)
			h.e.Executable = func() (string, error) { return badPath, badErr }
			h.e.LookPath = func(string) (string, error) { return "", exec.ErrNotFound }
			h.runIDs = []string{"aaaaaaaaaaaa"}
			specPath := h.writeFile("spec.md", "## Goal\n", 0o600)
			_, err := DispatchReview(h.e, ReviewArgs{Spec: specPath, Phase: "p1"})
			refusal, ok := asRefusal(err)
			if !ok || refusal.Code != "dispatch-failed" {
				t.Fatalf("err = %v", err)
			}
			if len(h.posts) != 0 {
				t.Fatalf("run-started must not be posted: %v", h.posts)
			}
			for _, call := range h.tmuxCalls {
				if len(call) > 1 && call[1] == "new-session" {
					t.Fatalf("tmux worker session must not be launched: %v", call)
				}
			}
			if _, statErr := os.Stat(manifestDir(h.repo, "aaaaaaaaaaaa")); !os.IsNotExist(statErr) {
				t.Fatalf("manifest dir must not exist: %v", statErr)
			}
			if _, statErr := os.Stat(filepath.Join(h.repo, ".local", "reports", "aaaaaaaaaaaa.tests.txt")); !os.IsNotExist(statErr) {
				t.Fatalf("cleanup path must be removed: %v", statErr)
			}
		})
	}
}

func writeDispatchCandidate(t *testing.T, path string, mode os.FileMode) string {
	t.Helper()
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"), mode); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, mode); err != nil {
		t.Fatal(err)
	}
	return path
}
