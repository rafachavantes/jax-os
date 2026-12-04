package flow

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/core"
)

func doctorFixture(t *testing.T) (*Env, *DoctorOptions) {
	t.Helper()
	e, _, _ := testEnv(t)
	repoRoot := filepath.Join(e.AllowlistRoot, "checkout")
	home := filepath.Join(e.AllowlistRoot, "home")
	for _, dir := range []string{
		filepath.Join(repoRoot, "bin"),
		filepath.Join(repoRoot, "workflow", "skills", "jaxflow"),
		filepath.Join(repoRoot, "workflow", "skills", "jax-init"),
		filepath.Join(home, ".claude", "skills"),
		filepath.Join(home, ".codex", "skills"),
		filepath.Join(home, ".agents", "skills"),
	} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.MkdirAll(filepath.Join(repoRoot, "scripts"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repoRoot, "scripts", "jaxflow_hook.py"), []byte("# legacy\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, harness := range []string{"claude", "codex", "opencode", "agy"} {
		base := filepath.Join(home, ".claude", "skills")
		switch harness {
		case "codex":
			base = filepath.Join(home, ".codex", "skills")
		case "opencode", "agy":
			base = filepath.Join(home, ".agents", "skills")
		}
		for _, name := range []string{"jaxflow", "jax-init"} {
			_ = os.Symlink(filepath.Join(repoRoot, "workflow", "skills", name), filepath.Join(base, name))
		}
	}
	hookJSON, _ := json.Marshal(map[string]any{"hooks": map[string]any{"Stop": []any{
		map[string]any{"hooks": []any{map[string]any{"type": "command", "command": "jaxflow-hook claude-stop"}}},
	}}})
	if err := os.MkdirAll(filepath.Join(home, ".claude"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(home, ".claude", "settings.json"), hookJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(home, ".codex"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(home, ".codex", "hooks.json"), hookJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(home, ".gemini", "config"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(home, ".gemini", "config", "hooks.json"), hookJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	settings := core.GeneralSettings{}
	settings.Integrations.Agents = core.AgentIntegrations{Claude: true, Codex: true, Opencode: true, Agy: true}
	settings.Integrations.Github = true

	opts := &DoctorOptions{
		Which: func(name string) string {
			switch name {
			case "jaxflow", "jaxflow-hook", "jax-init":
				return filepath.Join(repoRoot, "bin", name)
			default:
				return filepath.Join("/usr/bin", name)
			}
		},
		RepoRoot:   repoRoot,
		Home:       home,
		EnvStatus:  func() core.EnvFileState { return core.EnvFileOK },
		Get:        func(string) (int, map[string]any, error) { return 200, map[string]any{"ok": true}, nil },
		Settings:   settings,
		SettingsOK: true,
		Executable: func() (string, error) { return filepath.Join(repoRoot, "bin", "jaxos"), nil },
	}
	return e, opts
}

func TestRunDoctorAllPassWithoutPython(t *testing.T) {
	e, opts := doctorFixture(t)
	lines, code := RunDoctor(e, opts)
	if code != 0 {
		t.Fatalf("code = %d, lines:\n%s", code, strings.Join(lines, "\n"))
	}
	joined := strings.Join(lines, "\n")
	if !strings.Contains(joined, "0 missing") && strings.Contains(joined, " missing") {
		t.Fatalf("missing checks:\n%s", joined)
	}
	if strings.Contains(joined, "python3") {
		t.Fatal("doctor still requires python3")
	}
	if !strings.Contains(joined, "checks passed") {
		t.Fatalf("no summary:\n%s", joined)
	}
}

func TestRunDoctorMissingRequiredTool(t *testing.T) {
	e, opts := doctorFixture(t)
	base := opts.Which
	opts.Which = func(name string) string {
		if name == "rg" {
			return ""
		}
		return base(name)
	}
	lines, code := RunDoctor(e, opts)
	if code != 1 {
		t.Fatalf("code = %d, lines:\n%s", code, strings.Join(lines, "\n"))
	}
	if !strings.Contains(strings.Join(lines, "\n"), "cli:rg missing") {
		t.Fatalf("lines:\n%s", strings.Join(lines, "\n"))
	}
}

func TestRunDoctorLegacyHookDetection(t *testing.T) {
	e, opts := doctorFixture(t)
	legacy := map[string]any{"hooks": map[string]any{"Stop": []any{
		map[string]any{"hooks": []any{map[string]any{"type": "command", "command": filepath.Join(opts.RepoRoot, "scripts", "jaxflow_hook.py") + " claude-stop"}}},
	}}}
	raw, _ := json.Marshal(legacy)
	if err := os.WriteFile(filepath.Join(opts.Home, ".claude", "settings.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	lines, code := RunDoctor(e, opts)
	joined := strings.Join(lines, "\n")
	if code != 0 {
		t.Fatalf("code = %d:\n%s", code, joined)
	}
	if !strings.Contains(joined, "hook:claude ok (legacy") {
		t.Fatalf("legacy hook not reported:\n%s", joined)
	}
}

func TestRunDoctorNativeHookForms(t *testing.T) {
	e, opts := doctorFixture(t)
	writeHook := func(path, cmd string) {
		t.Helper()
		raw, _ := json.Marshal(map[string]any{"hooks": map[string]any{"Stop": []any{
			map[string]any{"hooks": []any{map[string]any{"type": "command", "command": cmd}}},
		}}})
		if err := os.WriteFile(path, raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeHook(filepath.Join(opts.Home, ".claude", "settings.json"), "/usr/local/bin/jaxos hook claude-stop")
	writeHook(filepath.Join(opts.Home, ".codex", "hooks.json"), "jaxos hook codex-stop")
	writeHook(filepath.Join(opts.Home, ".gemini", "config", "hooks.json"), "jaxflow-hook agy-stop")

	lines, code := RunDoctor(e, opts)
	joined := strings.Join(lines, "\n")
	if code != 0 {
		t.Fatalf("code = %d:\n%s", code, joined)
	}
	for _, want := range []string{"hook:claude ok", "hook:codex ok", "hook:agy ok"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("missing %q in:\n%s", want, joined)
		}
	}
	if strings.Contains(joined, "legacy") {
		t.Fatalf("native hook marked legacy:\n%s", joined)
	}

	// Non-hook jaxos subcommand or unrelated binary must not pass.
	writeHook(filepath.Join(opts.Home, ".claude", "settings.json"), "/usr/local/bin/jaxos serve")
	writeHook(filepath.Join(opts.Home, ".codex", "hooks.json"), "myjaxos hook codex-stop")
	lines, _ = RunDoctor(e, opts)
	joined = strings.Join(lines, "\n")
	if !strings.Contains(joined, "hook:claude missing") || !strings.Contains(joined, "hook:codex missing") {
		t.Fatalf("invalid hook commands accepted:\n%s", joined)
	}
}

func TestRunDoctorEnvModeFailure(t *testing.T) {
	e, opts := doctorFixture(t)
	opts.EnvStatus = func() core.EnvFileState { return core.EnvFileBadMode }
	lines, code := RunDoctor(e, opts)
	if code != 1 {
		t.Fatalf("code = %d", code)
	}
	joined := strings.Join(lines, "\n")
	if !strings.Contains(joined, "env:mode missing") || !strings.Contains(joined, "chmod 0600") {
		t.Fatalf("lines:\n%s", joined)
	}
}

func TestRunDoctorAPIHealthRequiresSuccessStatusAndEnvelope(t *testing.T) {
	cases := []struct {
		name     string
		status   int
		body     string
		wantCode int
		wantLine string
	}{
		{"http 500", http.StatusInternalServerError, `{"ok":false,"error":"boom"}`, 1, "api:reachable missing"},
		{"http 200 ok false", http.StatusOK, `{"ok":false,"error":"degraded"}`, 1, "api:reachable missing"},
		{"http 200 ok true", http.StatusOK, `{"ok":true,"data":{}}`, 0, "api:reachable ok"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/api/health" {
					w.WriteHeader(http.StatusNotFound)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer server.Close()

			e, opts := doctorFixture(t)
			e.APIBaseURL = server.URL
			opts.Get = defaultGet
			lines, code := RunDoctor(e, opts)
			joined := strings.Join(lines, "\n")
			if code != tc.wantCode {
				t.Fatalf("code = %d, want %d\n%s", code, tc.wantCode, joined)
			}
			if !strings.Contains(joined, tc.wantLine) {
				t.Fatalf("missing %q in:\n%s", tc.wantLine, joined)
			}
		})
	}
}

func TestMissionSubcommands(t *testing.T) {
	e, _, _ := testEnv(t)
	var bodies []map[string]any
	var paths []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.URL.Path)
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		bodies = append(bodies, body)
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/mission/current":
			_, _ = w.Write([]byte(`{"ok":true,"data":{"id":7,"name":"M","goal":"G","statusLine":"S","autonomous":true,"milestones":[{"title":"one","state":"done"},{"title":"two","state":"in-progress"}]}}`))
		case "/api/mission":
			_, _ = w.Write([]byte(`{"ok":true,"data":{"id":7}}`))
		default:
			_, _ = w.Write([]byte(`{"ok":true,"data":{}}`))
		}
	}))
	defer server.Close()
	e.APIBaseURL = server.URL
	e.Post = defaultPost
	e.Get = defaultGet

	if got, err := RunMissionStart(e, "M", "G", []string{"one"}, true); err != nil || got != "mission 7" {
		t.Fatalf("start = %q %v", got, err)
	}
	if bodies[len(bodies)-1]["autonomous"] != true || bodies[len(bodies)-1]["name"] != "M" {
		t.Fatalf("start body = %#v", bodies[len(bodies)-1])
	}
	if err := RunMissionStatus(e, "line"); err != nil || bodies[len(bodies)-1]["status_line"] != "line" {
		t.Fatalf("status = %v %#v", err, bodies[len(bodies)-1])
	}
	if err := RunMissionMark(e, "2", "done"); err != nil || bodies[len(bodies)-1]["milestone"] != "2" || bodies[len(bodies)-1]["state"] != "done" {
		t.Fatalf("mark = %v %#v", err, bodies[len(bodies)-1])
	}
	if err := RunMissionFinish(e, "done"); err != nil || bodies[len(bodies)-1]["outcome"] != "done" {
		t.Fatalf("done = %v %#v", err, bodies[len(bodies)-1])
	}
	if err := RunMissionFinish(e, "cancelled"); err != nil || bodies[len(bodies)-1]["outcome"] != "cancelled" {
		t.Fatalf("cancel = %v %#v", err, bodies[len(bodies)-1])
	}
	show, err := RunMissionShow(e)
	if err != nil || !strings.Contains(show, "M: G") || !strings.Contains(show, "[x] one") || !strings.Contains(show, "[~] two") || !strings.Contains(show, "mode: autonomous") {
		t.Fatalf("show = %q %v", show, err)
	}
	if err := RunMissionMark(e, "2", "pending"); err == nil {
		t.Fatal("bad state accepted")
	}
	if _, err := RunMissionStart(e, "M", "G", nil, false); err == nil {
		t.Fatal("empty milestones accepted")
	}
	for _, want := range []string{"/api/mission", "/api/mission/status", "/api/mission/milestone", "/api/mission/finish"} {
		found := false
		for _, path := range paths {
			if path == want {
				found = true
			}
		}
		if !found {
			t.Fatalf("missing path %s in %v", want, paths)
		}
	}
}

func TestMissionShowAndPostErrorMapping(t *testing.T) {
	e, _, _ := testEnv(t)
	e.Get = func(string) (int, map[string]any, error) {
		return 200, map[string]any{"ok": false, "error": "some detail"}, nil
	}
	if _, err := RunMissionShow(e); err == nil {
		t.Fatal("failed show accepted")
	} else if r, _ := asRefusal(err); r.Code != "mission-hub-unreachable" {
		t.Fatalf("show code = %s", r.Code)
	}

	e.Post = func(string, any) (int, map[string]any, error) {
		return 200, map[string]any{"ok": false, "error": "some detail"}, nil
	}
	if err := RunMissionStatus(e, "x"); err == nil {
		t.Fatal("failed post accepted")
	} else if r, _ := asRefusal(err); r.Code != "some detail" {
		t.Fatalf("post code = %s", r.Code)
	}

	e.Post = func(string, any) (int, map[string]any, error) {
		return 500, map[string]any{"ok": false}, nil
	}
	if err := RunMissionStatus(e, "x"); err == nil {
		t.Fatal("failed post accepted")
	} else if r, _ := asRefusal(err); r.Code != "mission-hub-rejected: 500" {
		t.Fatalf("post code = %s", r.Code)
	}
}
