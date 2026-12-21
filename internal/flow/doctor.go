package flow

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

// DoctorOptions lets tests inject every read-only probe.
type DoctorOptions struct {
	LookupEnv   func(string) string
	Which       func(string) string
	RepoRoot    string
	Home        string
	SkillDirs   map[string]string
	HookFiles   map[string]string
	EnvStatus   func() core.EnvFileState
	Get         func(string) (int, map[string]any, error)
	Settings    core.GeneralSettings
	SettingsOK  bool
	SettingsErr error
	Executable  func() (string, error)
}

var hookPyRe = regexp.MustCompile(`(\S*scripts/jaxflow_hook\.py)`)

type doctorCheck struct {
	name     string
	ok       bool
	required bool
	hint     string
	legacy   bool
}

// RunDoctor performs the read-only health check and returns one line per check
// plus the exit code (0 iff every required check passed).
func RunDoctor(e *Env, opts *DoctorOptions) ([]string, int) {
	if opts == nil {
		opts = &DoctorOptions{}
	}
	lookup := opts.LookupEnv
	if lookup == nil {
		lookup = e.LookupEnv
	}
	which := opts.Which
	if which == nil {
		which = e.Which
	}
	repoRoot := opts.RepoRoot
	if repoRoot == "" {
		repoRoot = e.RepoRoot
	}
	home := opts.Home
	if home == "" {
		home = e.UserHome
	}
	// Claude Code reads hooks and skills from $CLAUDE_CONFIG_DIR when set (account profiles).
	claudeDir := envOr(lookup, "CLAUDE_CONFIG_DIR", filepath.Join(home, ".claude"))
	skillDirs := opts.SkillDirs
	if skillDirs == nil {
		skillDirs = map[string]string{
			"claude":   filepath.Join(claudeDir, "skills"),
			"codex":    filepath.Join(home, ".codex", "skills"),
			"opencode": filepath.Join(home, ".agents", "skills"),
			"agy":      filepath.Join(home, ".agents", "skills"),
		}
	}
	hookFiles := opts.HookFiles
	if hookFiles == nil {
		hookFiles = map[string]string{
			"claude": filepath.Join(claudeDir, "settings.json"),
			"codex":  filepath.Join(home, ".codex", "hooks.json"),
			"agy":    filepath.Join(home, ".gemini", "config", "hooks.json"),
		}
	}
	envStatus := opts.EnvStatus
	if envStatus == nil {
		envStatus = func() core.EnvFileState { return core.EnvFileStatus(e.JaxosHome) }
	}
	get := opts.Get
	if get == nil {
		get = e.getURL
	}
	executable := opts.Executable
	if executable == nil {
		executable = e.Executable
	}

	settings := opts.Settings
	settingsOK := opts.SettingsOK
	settingsErr := opts.SettingsErr
	if !settingsOK && settingsErr == nil {
		if e.ReadSettings != nil {
			var err error
			settings, err = e.ReadSettings()
			settingsOK = err == nil
			settingsErr = err
		}
	}
	agentsReadable := settingsOK
	agentOn := func(name string) bool {
		if !agentsReadable {
			return true
		}
		switch name {
		case "claude":
			return settings.Integrations.Agents.Claude
		case "codex":
			return settings.Integrations.Agents.Codex
		case "opencode":
			return settings.Integrations.Agents.Opencode
		case "agy":
			return settings.Integrations.Agents.Agy
		}
		return false
	}

	var checks []doctorCheck
	add := func(name string, ok bool, required bool, hint string) {
		checks = append(checks, doctorCheck{name: name, ok: ok, required: required, hint: hint})
	}

	for _, name := range []string{"jaxflow", "jaxflow-hook", "jax-init"} {
		ok, hint := doctorWrapper(name, which, repoRoot, executable)
		add("wrapper:"+name, ok, true, hint)
	}
	for _, harness := range []string{"claude", "codex", "opencode", "agy"} {
		if !agentOn(harness) {
			continue
		}
		ok, hint := doctorSkill(harness, repoRoot, skillDirs)
		add("skill:"+harness, ok, false, hint)
	}
	for _, harness := range []string{"claude", "codex", "agy"} {
		if !agentOn(harness) {
			continue
		}
		ok, legacy, hint := doctorHook(harness, repoRoot, hookFiles)
		add("hook:"+harness, ok, false, hint)
		if legacy && ok {
			checks[len(checks)-1].legacy = true
		}
	}
	for _, name := range []string{"tmux", "git", "rg"} {
		add("cli:"+name, which(name) != "", true, "install "+name)
	}
	githubOn := settingsOK && settings.Integrations.Github
	add("cli:gh", which("gh") != "", githubOn, "install gh or turn integrations.github off in /settings")
	for _, name := range []string{"claude", "codex", "opencode", "agy"} {
		if agentOn(name) {
			add("cli:"+name, hasAgentCLI(name, which, home), agentsReadable, "install "+name+" or turn it off in /settings -> General")
		}
	}
	if agentsReadable {
		anyOn := settings.Integrations.Agents.Claude || settings.Integrations.Agents.Codex ||
			settings.Integrations.Agents.Opencode || settings.Integrations.Agents.Agy
		add("agents:any", anyOn, true, "jaxflow will not run: it needs at least one agent configured (turn one on in /settings -> General)")
		if anyOn {
			add("agents:reviewer", settings.Integrations.Agents.Claude || settings.Integrations.Agents.Codex || settings.Integrations.Agents.Agy, true,
				"jaxflow review will not run: it needs Claude Code, Codex, or Antigravity, builds still work (turn one on in /settings -> General)")
		}
	}
	settingsHint := "settings.json unreadable"
	if settingsErr != nil {
		settingsHint = settingsErr.Error()
	}
	add("settings:readable", settingsOK, true, settingsHint)

	state := envStatus()
	add("env:present", state != core.EnvFileMissing, true, fmt.Sprintf("create $JAXOS_HOME/.env (state: %s)", state))
	add("env:mode", state == core.EnvFileOK, true, fmt.Sprintf("chmod 0600 $JAXOS_HOME/.env (state: %s)", state))

	apiStatus, apiBody, apiErr := get(e.APIBaseURL + "/api/health")
	apiOK := apiErr == nil && apiStatus >= 200 && apiStatus < 300 && apiBody != nil && apiBody["ok"] == true
	add("api:reachable", apiOK, true, "start jaxos (systemctl --user start jaxos)")

	advisories := []string{}
	if apiOK {
		if status, body, err := get(e.APIBaseURL + "/api/updates?cached=1"); err == nil &&
			status >= 200 && status < 300 && body != nil && body["ok"] == true {
			advisories = updateAdvisoryLines(body)
		}
	}

	lines := make([]string, 0, len(checks)+2+len(advisories))
	requiredOK := true
	passed := 0
	for _, check := range checks {
		line := check.name + " ok"
		if !check.ok {
			line = check.name + " missing"
			if check.hint != "" {
				line += " — " + check.hint
			}
		} else if check.legacy {
			line += " (legacy scripts/jaxflow_hook.py — migration-pending)"
		}
		lines = append(lines, line)
		if check.ok {
			passed++
		}
		if check.required && !check.ok {
			requiredOK = false
		}
	}
	if lookup("CODEX_HOME") != "" {
		lines = append(lines, "harness-home: custom CODEX_HOME set — doctor validates default locations only")
	}
	lines = append(lines, advisories...)
	lines = append(lines, fmt.Sprintf("%d/%d checks passed", passed, len(checks)))
	if requiredOK {
		return lines, 0
	}
	return lines, 1
}

// updateAdvisoryLines renders the read-only update advisories from a cached
// /api/updates snapshot; a cold cache (data null) yields no lines.
func updateAdvisoryLines(body map[string]any) []string {
	data, _ := body["data"].(map[string]any)
	if data == nil {
		return nil
	}
	lines := []string{}
	if jaxos, ok := data["jaxos"].(map[string]any); ok {
		status := stringField(jaxos, "status")
		current := stringField(jaxos, "currentVersion")
		if status == "update_available" {
			lines = append(lines, formatUpdateLine("jaxos", jaxos))
		} else if current != "" {
			lines = append(lines, fmt.Sprintf("version:jaxos %s (%s)", current, status))
		}
	}
	agents, _ := data["agents"].([]any)
	for _, raw := range agents {
		agent, ok := raw.(map[string]any)
		if !ok || stringField(agent, "status") != "update_available" {
			continue
		}
		lines = append(lines, formatUpdateLine(stringField(agent, "id"), agent))
	}
	return lines
}

func formatUpdateLine(id string, item map[string]any) string {
	cur := stringField(item, "currentVersion")
	latest := stringField(item, "latestVersion")
	cmd := stringField(item, "updateCommand")
	if major, _ := item["majorUpdate"].(bool); major {
		return fmt.Sprintf("update:%s %s -> %s (major — check breaking changes) — run: %s", id, cur, latest, cmd)
	}
	return fmt.Sprintf("update:%s %s -> %s — run: %s", id, cur, latest, cmd)
}

func stringField(m map[string]any, key string) string {
	value, _ := m[key].(string)
	return value
}

func doctorWrapper(name string, which func(string) string, repoRoot string, executable func() (string, error)) (bool, string) {
	found := which(name)
	if found == "" {
		return false, fmt.Sprintf("install bin/%s on PATH: ln -s %s/bin/%s ~/.local/bin/%s", name, repoRoot, name, name)
	}
	foundResolved := ResolveLoose(found)
	exeResolved := ""
	if executable != nil {
		if exe, err := executable(); err == nil {
			exeResolved = ResolveLoose(exe)
		}
	}
	if exeResolved != "" && foundResolved == exeResolved {
		return true, ""
	}
	if foundResolved == ResolveLoose(filepath.Join(repoRoot, "bin", name)) {
		return true, ""
	}
	return false, name + " on PATH resolves outside this checkout — re-symlink bin/" + name
}

func doctorSkill(harness, repoRoot string, skillDirs map[string]string) (bool, string) {
	base := skillDirs[harness]
	skillsRoot := ResolveLoose(filepath.Join(repoRoot, "workflow", "skills"))
	if harness == "agy" {
		var missing []string
		for _, name := range []string{"jaxflow", "jax-init"} {
			candidate := filepath.Join(base, name)
			if !skillResolves(candidate, filepath.Join(skillsRoot, name)) {
				missing = append(missing, name)
			}
		}
		if len(missing) == 0 {
			return true, ""
		}
		return false, "missing " + strings.Join(missing, ", ") + " skill dir under " + base + " (expected installed SKILL.md directory or symlink -> " + skillsRoot + ")"
	}
	for _, name := range []string{"jaxflow", "jax-init"} {
		candidate := filepath.Join(base, name)
		if skillResolves(candidate, filepath.Join(skillsRoot, name)) {
			return true, ""
		}
	}
	return false, "no jaxflow/jax-init skill dir under " + base + " (expected installed SKILL.md directory or symlink -> " + skillsRoot + ") — dashboard-only installs may run none"
}

func skillResolves(candidate, target string) bool {
	info, err := os.Stat(candidate)
	if err != nil {
		return false
	}
	if ResolveLoose(candidate) == ResolveLoose(target) {
		return true
	}
	if !info.IsDir() {
		return false
	}
	skillPath := filepath.Join(candidate, "SKILL.md")
	skillInfo, err := os.Stat(skillPath)
	if err != nil || !skillInfo.Mode().IsRegular() || skillInfo.Size() == 0 {
		return false
	}
	raw, err := os.ReadFile(skillPath)
	return err == nil && len(raw) > 0
}

func doctorHook(harness, repoRoot string, hookFiles map[string]string) (bool, bool, string) {
	path := hookFiles[harness]
	raw, err := os.ReadFile(path)
	if err != nil {
		return false, false, path + " missing or unreadable"
	}
	var data map[string]any
	if err := json.Unmarshal(raw, &data); err != nil {
		return false, false, path + " missing or unreadable"
	}
	for _, cmd := range stopCommands(data) {
		if isNativeHookCommand(cmd) {
			return true, false, ""
		}
		if m := hookPyRe.FindStringSubmatch(cmd); m != nil {
			if Contained(ResolveLoose(m[1]), repoRoot) {
				return true, true, ""
			}
		}
	}
	return false, false, "no Stop hook in " + path + " resolves to jaxflow-hook, jaxos hook, or this checkout"
}

func isNativeHookCommand(cmd string) bool {
	if strings.Contains(cmd, "jaxflow-hook") {
		return true
	}
	fields := strings.Fields(cmd)
	for len(fields) > 0 && strings.Contains(fields[0], "=") && !strings.HasPrefix(fields[0], "=") {
		fields = fields[1:]
	}
	if len(fields) < 2 {
		return false
	}
	bin := strings.Trim(fields[0], `"'`)
	return filepath.Base(bin) == "jaxos" && fields[1] == "hook"
}

func stopCommands(data map[string]any) []string {
	var commands []string
	if hooks, ok := data["hooks"].(map[string]any); ok {
		if stop, ok := hooks["Stop"].([]any); ok {
			for _, entry := range stop {
				entryMap, ok := entry.(map[string]any)
				if !ok {
					continue
				}
				if inner, ok := entryMap["hooks"].([]any); ok {
					commands = append(commands, commandsFromList(inner)...)
				}
			}
		}
	}
	for _, group := range data {
		groupMap, ok := group.(map[string]any)
		if !ok || groupMap["enabled"] == false {
			continue
		}
		if entries, ok := groupMap["Stop"].([]any); ok {
			commands = append(commands, commandsFromList(entries)...)
		}
	}
	return commands
}

func commandsFromList(entries []any) []string {
	var commands []string
	for _, item := range entries {
		h, ok := item.(map[string]any)
		if !ok {
			continue
		}
		if cmd, ok := h["command"].(string); ok {
			commands = append(commands, cmd)
		}
	}
	return commands
}

func hasAgentCLI(name string, which func(string) string, home string) bool {
	if which(name) != "" {
		return true
	}
	var installed string
	switch name {
	case "opencode":
		installed = filepath.Join(home, ".opencode", "bin", "opencode")
	case "agy":
		installed = filepath.Join(home, ".local", "bin", "agy")
	default:
		return false
	}
	info, err := os.Stat(installed)
	return err == nil && info.Mode().IsRegular() && info.Mode().Perm()&0o111 != 0
}
