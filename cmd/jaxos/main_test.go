package main

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"
)

var binaryPath string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "jaxos-cmd-test-")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	binaryPath = filepath.Join(dir, "jaxos")
	build := exec.Command("go", "build", "-o", binaryPath, ".")
	build.Stderr = os.Stderr
	if err := build.Run(); err != nil {
		fmt.Fprintln(os.Stderr, "build:", err)
		_ = os.RemoveAll(dir)
		os.Exit(1)
	}
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

func ensureBinary(t *testing.T) string {
	t.Helper()
	if _, err := os.Stat(binaryPath); err != nil {
		t.Fatal(err)
	}
	return binaryPath
}

func restrictedPATH(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	gitPath, err := exec.LookPath("git")
	if err != nil {
		t.Skip("git not available")
	}
	if err := os.Symlink(gitPath, filepath.Join(dir, "git")); err != nil {
		t.Fatal(err)
	}
	if sedPath, err := exec.LookPath("sed"); err == nil {
		if err := os.Symlink(sedPath, filepath.Join(dir, "sed")); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func baseEnv(extra ...string) []string {
	env := os.Environ()
	env = append(env, extra...)
	return env
}

func replaceEnv(env []string, key, value string) []string {
	prefix := key + "="
	out := env[:0]
	for _, item := range env {
		if !strings.HasPrefix(item, prefix) {
			out = append(out, item)
		}
	}
	return append(out, prefix+value)
}

func removeEnv(env []string, key string) []string {
	prefix := key + "="
	out := env[:0]
	for _, item := range env {
		if !strings.HasPrefix(item, prefix) {
			out = append(out, item)
		}
	}
	return out
}

func writeGitConfig(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "gitconfig")
	content := "[user]\n\tname = Test\n\temail = test@example.invalid\n"
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func runBinary(t *testing.T, path string, env []string, stdin string, args ...string) (int, string, string) {
	t.Helper()
	return runBinaryInDir(t, path, "", env, stdin, args...)
}

func runBinaryInDir(t *testing.T, path, dir string, env []string, stdin string, args ...string) (int, string, string) {
	t.Helper()
	cmd := exec.Command(path, args...)
	if dir != "" {
		cmd.Dir = dir
	}
	cmd.Env = env
	cmd.Stdin = strings.NewReader(stdin)
	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	code := 0
	if exitErr, ok := err.(*exec.ExitError); ok {
		code = exitErr.ExitCode()
	} else if err != nil {
		t.Fatalf("run %s: %v", path, err)
	}
	return code, stdout.String(), stderr.String()
}

func TestAliasDispatchAndSubcommands(t *testing.T) {
	bin := ensureBinary(t)
	dir := t.TempDir()
	hookLink := filepath.Join(dir, "jaxflow-hook")
	initLink := filepath.Join(dir, "jax-init")
	if err := os.Symlink(bin, hookLink); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(bin, initLink); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(bin, filepath.Join(dir, "jaxflow")); err != nil {
		t.Fatal(err)
	}
	env := replaceEnv(baseEnv(), "PATH", t.TempDir())
	env = replaceEnv(env, "JAXFLOW_ONESHOT", "1")
	if code, _, stderr := runBinary(t, hookLink, env, ""); code != 0 {
		t.Fatalf("hook alias exit = %d, stderr = %s", code, stderr)
	}
	if code, _, stderr := runBinary(t, bin, env, "", "hook", "claude-pretool"); code != 0 {
		t.Fatalf("hook subcommand exit = %d, stderr = %s", code, stderr)
	}
	env = removeEnv(env, "JAXFLOW_ONESHOT")
	code, _, stderr := runBinary(t, hookLink, env, "", "not-a-mode")
	if code != 0 || !strings.Contains(stderr, "unknown mode") {
		t.Fatalf("unknown mode = %d %q", code, stderr)
	}
	if code, _, _ := runBinary(t, bin, env, "", "version"); code != 0 {
		t.Fatalf("version exit = %d", code)
	}
	if code, _, _ := runBinary(t, bin, env, "", "nope"); code != 2 {
		t.Fatalf("unknown subcommand exit = %d", code)
	}
	if code, _, _ := runBinary(t, filepath.Join(dir, "jaxflow"), env, ""); code != 2 {
		t.Fatalf("jaxflow with no command exit = %d", code)
	}
}

func TestFlowAliasAndSubcommandWithoutPython(t *testing.T) {
	bin := ensureBinary(t)
	dir := t.TempDir()
	flowLink := filepath.Join(dir, "jaxflow")
	if err := os.Symlink(bin, flowLink); err != nil {
		t.Fatal(err)
	}
	env := replaceEnv(baseEnv(), "PATH", restrictedPATH(t))
	env = replaceEnv(env, "JAXOS_HOME", t.TempDir())
	env = replaceEnv(env, "JAXOS_API_URL", "http://127.0.0.1:1")

	code, stdout, stderr := runBinary(t, flowLink, env, "", "doctor")
	if code != 1 {
		t.Fatalf("jaxflow doctor exit = %d, stderr = %s", code, stderr)
	}
	if !strings.Contains(stdout, "checks passed") || strings.Contains(stdout, "python3") {
		t.Fatalf("doctor stdout = %s", stdout)
	}
	code, stdout, _ = runBinary(t, bin, env, "", "flow", "doctor")
	if code != 1 || !strings.Contains(stdout, "checks passed") {
		t.Fatalf("jaxos flow doctor = %d %q", code, stdout)
	}
	code, _, stderr = runBinary(t, flowLink, env, "", "mission", "show")
	if code != 2 || !strings.Contains(stderr, "mission-hub-unreachable") {
		t.Fatalf("mission show = %d %q", code, stderr)
	}
	code, _, stderr = runBinary(t, bin, env, "", "flow", "mission", "show")
	if code != 2 || !strings.Contains(stderr, "mission-hub-unreachable") {
		t.Fatalf("jaxos flow mission show = %d %q", code, stderr)
	}
}

func TestFlowDispatchSurfaceWithoutPython(t *testing.T) {
	bin := ensureBinary(t)
	dir := t.TempDir()
	flowLink := filepath.Join(dir, "jaxflow")
	if err := os.Symlink(bin, flowLink); err != nil {
		t.Fatal(err)
	}
	jaxosHome := t.TempDir()
	env := replaceEnv(baseEnv(), "PATH", restrictedPATH(t))
	env = replaceEnv(env, "JAXOS_HOME", jaxosHome)
	env = replaceEnv(env, "JAXOS_API_URL", "http://127.0.0.1:1")

	code, stdout, stderr := runBinary(t, flowLink, env, "", "--help")
	if code != 0 || !strings.Contains(stdout, "review --spec|--plan|--diff") {
		t.Fatalf("help = %d %q %q", code, stdout, stderr)
	}
	code, stdout, _ = runBinary(t, flowLink, env, "", "status", "aaaaaaaaaaaa")
	if code != 0 || !strings.Contains(stdout, "unknown") {
		t.Fatalf("status missing = %d %q", code, stdout)
	}
	code, _, stderr = runBinary(t, flowLink, env, "", "--run-worker", "relative-manifest.json")
	if code != 2 || !strings.Contains(stderr, "absolute manifest path") {
		t.Fatalf("run-worker relative = %d %q", code, stderr)
	}
	code, _, stderr = runBinary(t, flowLink, env, "", "--run-worker", filepath.Join(jaxosHome, "missing.json"))
	if code != 2 || !strings.Contains(stderr, "absolute manifest path") {
		t.Fatalf("run-worker missing = %d %q", code, stderr)
	}
	code, _, stderr = runBinary(t, bin, env, "", "flow", "--run-worker", "relative-manifest.json")
	if code != 2 || !strings.Contains(stderr, "absolute manifest path") {
		t.Fatalf("jaxos flow --run-worker relative = %d %q", code, stderr)
	}
	code, _, stderr = runBinary(t, bin, env, "", "flow", "--run-worker", filepath.Join(jaxosHome, "missing.json"))
	if code != 2 || !strings.Contains(stderr, "absolute manifest path") {
		t.Fatalf("jaxos flow --run-worker missing = %d %q", code, stderr)
	}
	code, _, stderr = runBinary(t, flowLink, env, "", "review")
	if code != 2 || !strings.Contains(stderr, "exactly one of --spec, --plan, or --diff") {
		t.Fatalf("review no target = %d %q", code, stderr)
	}
}

func TestFlowDeliveryCommandsUseDefaultEnvCwd(t *testing.T) {
	bin := ensureBinary(t)
	nonGitDir := t.TempDir()
	jaxosHome := t.TempDir()
	env := replaceEnv(baseEnv(), "PATH", restrictedPATH(t))
	env = replaceEnv(env, "JAXOS_HOME", jaxosHome)
	env = replaceEnv(env, "GIT_CONFIG_NOSYSTEM", "1")
	env = replaceEnv(env, "GIT_CONFIG_GLOBAL", writeGitConfig(t))

	sha := strings.Repeat("a", 40)
	nonGitCases := []struct {
		name string
		args []string
	}{
		{"merge", []string{"flow", "merge", "feat", "--sha", sha, "--phase", "P", "--checks", "true", "--target", "main", "--from", "claude"}},
		{"pr open", []string{"flow", "pr", "open", "feat", "--sha", sha, "--target", "main", "--title", "T", "--from", "claude"}},
		{"release", []string{"flow", "release", "--from", "claude"}},
	}
	for _, tc := range nonGitCases {
		t.Run("non-git/"+tc.name, func(t *testing.T) {
			code, _, stderr := runBinaryInDir(t, bin, nonGitDir, env, "", tc.args...)
			if strings.Contains(stderr, "panic:") {
				t.Fatalf("panicked: %s", stderr)
			}
			if code != 2 || !strings.Contains(stderr, "not-a-git-toplevel") {
				t.Fatalf("code = %d, stderr = %q, want 2 not-a-git-toplevel", code, stderr)
			}
		})
	}

	gitDir := t.TempDir()
	initCmd := exec.Command("git", "init", "-b", "main")
	initCmd.Dir = gitDir
	initCmd.Env = env
	if out, err := initCmd.CombinedOutput(); err != nil {
		t.Fatalf("git init: %v\n%s", err, out)
	}
	gitCases := []struct {
		name     string
		args     []string
		wantCode string
	}{
		{"merge", []string{"flow", "merge", "feat", "--sha", sha, "--phase", "P", "--checks", "true", "--target", "main", "--from", "claude"}, "sha-mismatch"},
		{"pr open", []string{"flow", "pr", "open", "feat", "--sha", sha, "--target", "main", "--title", "T", "--from", "claude"}, "github-integration-disabled"},
		{"release", []string{"flow", "release", "--from", "claude"}, "github-integration-disabled"},
	}
	for _, tc := range gitCases {
		t.Run("git/"+tc.name, func(t *testing.T) {
			code, _, stderr := runBinaryInDir(t, bin, gitDir, env, "", tc.args...)
			if strings.Contains(stderr, "panic:") {
				t.Fatalf("panicked: %s", stderr)
			}
			if code != 2 || !strings.Contains(stderr, tc.wantCode) {
				t.Fatalf("code = %d, stderr = %q, want 2 %s", code, stderr, tc.wantCode)
			}
		})
	}
}

func TestInitAliasAndSubcommandWithoutPython(t *testing.T) {
	bin := ensureBinary(t)
	dir := t.TempDir()
	initLink := filepath.Join(dir, "jax-init")
	if err := os.Symlink(bin, initLink); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(bin, filepath.Join(dir, "jaxflow")); err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	jaxosHome := t.TempDir()
	settings := `{"reposRoot":"` + root + `"}`
	if err := os.WriteFile(filepath.Join(jaxosHome, "settings.json"), []byte(settings), 0o644); err != nil {
		t.Fatal(err)
	}
	env := replaceEnv(baseEnv(), "PATH", restrictedPATH(t))
	env = replaceEnv(env, "JAXOS_HOME", jaxosHome)
	env = replaceEnv(env, "GIT_CONFIG_NOSYSTEM", "1")
	env = replaceEnv(env, "GIT_CONFIG_GLOBAL", writeGitConfig(t))
	target := filepath.Join(root, "fresh")
	args := []string{"--path", target, "--name", "Fresh", "--preset", "single-branch", "--stack", "other", "--threat-model", "internal-single-user"}
	code, _, stderr := runBinary(t, initLink, env, "", args...)
	if code != 0 {
		t.Fatalf("init alias exit = %d, stderr = %s", code, stderr)
	}
	if _, err := os.Stat(filepath.Join(target, ".gitignore")); err != nil {
		t.Fatal("fresh init incomplete")
	}
	dryTarget := filepath.Join(root, "dry")
	dryArgs := append(append([]string{}, args...), "--dry-run")
	dryArgs[1] = dryTarget
	code, stdout, stderr := runBinary(t, bin, env, "", append([]string{"init"}, dryArgs...)...)
	if code != 0 {
		t.Fatalf("init subcommand exit = %d, stderr = %s", code, stderr)
	}
	if !strings.Contains(stdout, "would-create: .gitignore") {
		t.Fatalf("stdout = %s", stdout)
	}
	if _, err := os.Stat(dryTarget); !os.IsNotExist(err) {
		t.Fatal("dry-run created target")
	}
}

func TestCompiledFastPathLatency(t *testing.T) {
	if testing.Short() {
		t.Skip("latency test skipped in short mode")
	}
	bin := ensureBinary(t)
	restricted := restrictedPATH(t)
	home := t.TempDir()
	pane := "%2"
	throttleDir := filepath.Join(home, "hook-throttle")
	if err := os.MkdirAll(throttleDir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, offset := range []int64{0, 1} {
		marker := filepath.Join(throttleDir, "_2-"+strconv.FormatInt(time.Now().Unix()/10+offset, 10))
		if err := os.WriteFile(marker, nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	base := replaceEnv(baseEnv(), "PATH", restricted)
	tmuxEnv := append([]string{}, base...)
	tmuxEnv = replaceEnv(tmuxEnv, "TMUX", "/tmp/tmux")
	tmuxEnv = replaceEnv(tmuxEnv, "TMUX_PANE", pane)
	tmuxEnv = replaceEnv(tmuxEnv, "JAXOS_HOME", home)
	cases := []struct {
		name  string
		env   []string
		stdin string
		args  []string
	}{
		{
			name: "oneshot",
			env:  replaceEnv(base, "JAXFLOW_ONESHOT", "1"),
			args: []string{"hook", "claude-pretool"},
		},
		{
			name:  "non-matching pretool",
			env:   tmuxEnv,
			stdin: `{"tool_name":"Bash"}`,
			args:  []string{"hook", "claude-pretool"},
		},
		{
			name:  "throttled toolused",
			env:   tmuxEnv,
			stdin: `{"tool_name":"Bash"}`,
			args:  []string{"hook", "claude-toolused"},
		},
	}
	devNull, err := os.OpenFile(os.DevNull, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = devNull.Close() }()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stdinFile := devNull
			if tc.stdin != "" {
				stdinPath := filepath.Join(t.TempDir(), "stdin.json")
				if err := os.WriteFile(stdinPath, []byte(tc.stdin), 0o600); err != nil {
					t.Fatal(err)
				}
				f, err := os.Open(stdinPath)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = f.Close() }()
				stdinFile = f
			}
			measured := make([]time.Duration, 0, 20)
			for i := 0; i < 20; i++ {
				if tc.stdin != "" {
					if _, err := stdinFile.Seek(0, io.SeekStart); err != nil {
						t.Fatal(err)
					}
				}
				cmd := exec.Command(bin, tc.args...)
				cmd.Env = tc.env
				cmd.Stdin = stdinFile
				cmd.Stdout = devNull
				cmd.Stderr = devNull
				start := time.Now()
				err := cmd.Run()
				measured = append(measured, time.Since(start))
				if err != nil {
					code, _, stderr := runBinary(t, bin, tc.env, tc.stdin, tc.args...)
					t.Fatalf("run failed (%v), diagnostic exit = %d, stderr = %s", err, code, stderr)
				}
			}
			sort.Slice(measured, func(i, j int) bool { return measured[i] < measured[j] })
			median := measured[len(measured)/2]
			t.Logf("compiled process wall clock median = %v", median)
			// The single jaxos binary links Wave 2 modernc.org/sqlite + net/http,
			// which sets a ~6 ms Go runtime/package-init floor per process spawn
			// (vs ~91 ns in-process handler and ~40 ms legacy Python). Guard
			// against regressions with a CI-safe < 25 ms bound here while
			// internal/hook enforces the < 5 ms handler budget.
			if median >= 25*time.Millisecond {
				t.Fatalf("median = %v, want < 25ms", median)
			}
		})
	}
}
