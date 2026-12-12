package flow

import (
	"fmt"
	"time"
)

func runtimeArgv(runtime, role, repo, promptPath, lastMessagePath, model, effort, codexCwd string, extraReadDirs []string, diffRange []string) ([]string, error) {
	if runtime == "opencode-builder" && role == "builder" {
		if model == "" {
			return nil, fmt.Errorf("managed builder model missing")
		}
		argv := []string{
			"opencode", "run", "--auto", "--format", "json", "--dir", repo,
			"--agent", "build", "--model", model,
			"Execute the attached handoff exactly.", "--file", promptPath,
		}
		if effort != "" {
			argv = append(argv, "--variant", effort)
		}
		return argv, nil
	}
	if runtime == "opencode-grok" || runtime == "opencode-deepseek" {
		if model == "" {
			return nil, fmt.Errorf("legacy builder model missing")
		}
		return []string{
			"opencode", "run", "--auto", "--format", "json", "--dir", repo,
			"--model", model, "Execute the attached handoff exactly.", "--file", promptPath,
		}, nil
	}
	if runtime == "codex" && role == "reviewer" {
		codexModel := model
		if codexModel == "" {
			codexModel = defaultReviewerCodexModel
		}
		codexEffort := effort
		if codexEffort == "" {
			codexEffort = defaultReviewerCodexEffort
		}
		cwd := codexCwd
		if cwd == "" {
			cwd = "/tmp"
		}
		return []string{
			"codex", "exec", "--ephemeral", "--json", "--sandbox", "read-only",
			"-c", `approval_policy="never"`, "--model", codexModel,
			"-c", fmt.Sprintf(`model_reasoning_effort="%s"`, codexEffort), "-C", cwd,
			"--skip-git-repo-check", "--output-last-message", lastMessagePath, "-",
		}, nil
	}
	if runtime == "claude" && role == "reviewer" {
		seen := []string{}
		for _, entry := range append([]string{repo}, extraReadDirs...) {
			duplicate := false
			for _, existing := range seen {
				if existing == entry {
					duplicate = true
					break
				}
			}
			if !duplicate {
				seen = append(seen, entry)
			}
		}
		tools := []string{"--tools", "Read,Glob,Grep"}
		if len(diffRange) == 2 {
			base, head := diffRange[0], diffRange[1]
			tools = []string{
				"--tools", "Read,Glob,Grep,Bash", "--allowedTools",
				fmt.Sprintf("Bash(git diff %s..%s)", base, head),
				fmt.Sprintf("Bash(git diff --stat %s..%s)", base, head),
				fmt.Sprintf("Bash(git diff %s..%s -- :*)", base, head),
			}
		}
		argv := []string{
			"claude", "-p", "--model", model, "--effort", effort, "--output-format", "text",
			"--no-session-persistence", "--setting-sources", "",
		}
		argv = append(argv, tools...)
		argv = append(argv, "--add-dir")
		argv = append(argv, seen...)
		return argv, nil
	}
	return nil, fmt.Errorf("runtime not allowed")
}

type workerSignalContext struct {
	e         *Env
	manifest  map[string]any
	role      string
	kind      string
	outcome   string
	phase     string
	runID     string
	project   string
	spoolRepo string
	logPath   string
	worktree  string
	baseSHA   string
	persist   bool
	claimHeld bool
}

type childSpec struct {
	argv          []string
	cwd           string
	env           []string
	promptPath    string
	logPath       string
	pidPath       string
	stdoutFile    string
	drainStderr   bool
	signalContext *workerSignalContext
}

type childResult struct {
	status      string
	exitCode    int
	logText     string
	interrupted bool
}

func signalGrace(e *Env) time.Duration {
	if e.SignalGrace > 0 {
		return e.SignalGrace
	}
	return 5 * time.Second
}
