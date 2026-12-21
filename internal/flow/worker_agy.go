package flow

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
)

type agyPermissions struct {
	Allow []string `json:"allow"`
	Deny  []string `json:"deny"`
}

type agySettingsDocument struct {
	AgentMode               string         `json:"agentMode"`
	ToolPermission          string         `json:"toolPermission"`
	EnableTerminalSandbox   bool           `json:"enableTerminalSandbox"`
	AllowNonWorkspaceAccess bool           `json:"allowNonWorkspaceAccess"`
	Permissions             agyPermissions `json:"permissions"`
}

func agyEffortOmitted(model, effort string) bool {
	if effort == "" {
		return true
	}
	lower := strings.ToLower(model)
	if strings.Contains(lower, "orchestrator") {
		return true
	}
	for _, suffix := range []string{"-none", "-low", "-medium", "-high", "-xhigh", "-max"} {
		if strings.HasSuffix(lower, suffix) {
			return true
		}
	}
	return false
}

func dedupeRoots(primary string, extras []string) []string {
	seen := map[string]bool{}
	out := []string{}
	for _, root := range append([]string{primary}, extras...) {
		if root == "" || seen[root] {
			continue
		}
		seen[root] = true
		out = append(out, root)
	}
	return out
}

func resolveAgyTool(pathEnv, userHome string) string {
	for _, dir := range filepath.SplitList(pathEnv) {
		if dir == "" {
			continue
		}
		candidate := filepath.Join(dir, "agy")
		if executableFile(candidate) {
			return candidate
		}
	}
	if userHome != "" {
		candidate := filepath.Join(userHome, ".local", "bin", "agy")
		if executableFile(candidate) {
			return candidate
		}
	}
	return ""
}

func executableFile(path string) bool {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return false
	}
	return info.Mode().Perm()&0o111 != 0
}

func agyReviewerEnv(base []string, agyHome string) []string {
	out := make([]string, 0, len(base)+2)
	for _, entry := range base {
		key, _, _ := strings.Cut(entry, "=")
		if strings.HasPrefix(key, "ANTIGRAVITY_") || strings.HasPrefix(key, "JETSKI_") ||
			key == "HOME" || key == "JAXFLOW_ONESHOT" {
			continue
		}
		out = append(out, entry)
	}
	out = append(out, "HOME="+agyHome, "JAXFLOW_ONESHOT=1")
	return out
}

func agySensitiveDenies(e *Env, agyHome string) []string {
	denies := []string{}
	seen := map[string]bool{}
	add := func(path string) {
		if path == "" {
			return
		}
		if !seen[path] {
			seen[path] = true
			denies = append(denies, "read_file("+path+")")
		}
		if resolved, err := filepath.EvalSymlinks(path); err == nil && resolved != "" && !seen[resolved] {
			seen[resolved] = true
			denies = append(denies, "read_file("+resolved+")")
		}
	}
	add(agyHome)
	if e.UserHome != "" {
		add(filepath.Join(e.UserHome, ".gemini"))
		add(filepath.Join(e.UserHome, ".claude"))
		add(filepath.Join(e.UserHome, ".codex"))
	}
	if e.JaxosHome != "" {
		add(e.JaxosHome)
	}
	if e.UserHome != "" {
		for _, rel := range []string{".ssh", ".aws", ".gnupg", ".config", filepath.Join(".local", "share", "opencode"), ".hermes"} {
			add(filepath.Join(e.UserHome, rel))
		}
	}
	return denies
}

func prepareAgyReviewer(e *Env, scratchDir, repo, model, effort string, extraReadDirs, diffRange []string) (argv []string, env []string, cleanup func(), err error) {
	roots := dedupeRoots(repo, extraReadDirs)
	agyHome, err := os.MkdirTemp("", "jaxflow-agy-home-*")
	if err != nil {
		return nil, nil, func() {}, err
	}
	cleanup = func() { _ = os.RemoveAll(agyHome) }
	if err := os.Chmod(agyHome, 0o700); err != nil {
		cleanup()
		return nil, nil, func() {}, err
	}
	agyHomeResolved := ResolveLoose(agyHome)
	for _, root := range append(append([]string{}, roots...), scratchDir) {
		if root == "" {
			continue
		}
		if Contained(agyHomeResolved, ResolveLoose(root)) {
			cleanup()
			return nil, nil, func() {}, Refuse("path-outside-allowlist", "hint: temporary agy home overlaps reviewer read scope")
		}
	}
	if e.UserHome != "" {
		src := filepath.Join(e.UserHome, ".gemini", "antigravity-cli", "antigravity-oauth-token")
		if _, statErr := os.Lstat(src); statErr == nil {
			dir := filepath.Join(agyHome, ".gemini", "antigravity-cli")
			if err := os.MkdirAll(dir, 0o700); err != nil {
				cleanup()
				return nil, nil, func() {}, err
			}
			if err := os.Symlink(src, filepath.Join(dir, "antigravity-oauth-token")); err != nil {
				cleanup()
				return nil, nil, func() {}, err
			}
		}
	}
	allow := make([]string, 0, len(roots)+2)
	for _, root := range roots {
		allow = append(allow, "read_file("+root+")")
	}
	deny := []string{"write_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"}
	if len(diffRange) == 2 {
		base, head := diffRange[0], diffRange[1]
		allow = append(allow,
			"command(git diff "+base+".."+head+")",
			"command(git diff --stat "+base+".."+head+")")
	} else {
		deny = []string{"write_file(*)", "command(*)", "read_url(*)", "execute_url(*)", "mcp(*)"}
	}
	deny = append(deny, agySensitiveDenies(e, agyHome)...)
	doc := agySettingsDocument{
		AgentMode:               "",
		ToolPermission:          "request-review",
		EnableTerminalSandbox:   true,
		AllowNonWorkspaceAccess: false,
		Permissions:             agyPermissions{Allow: allow, Deny: deny},
	}
	encoded, err := json.Marshal(doc)
	if err != nil {
		cleanup()
		return nil, nil, func() {}, err
	}
	settingsPath := filepath.Join(scratchDir, "agy-settings.json")
	if err := os.WriteFile(settingsPath, append(encoded, '\n'), 0o600); err != nil {
		cleanup()
		return nil, nil, func() {}, err
	}
	agyExe := resolveAgyTool(e.get("PATH"), e.UserHome)
	if agyExe == "" {
		agyExe = "agy"
	}
	argv = []string{
		agyExe, "--input-format", "text", "--output-format", "text", "--sandbox",
		"--disable-slash-commands", "--no-server", "--model", model,
	}
	if !agyEffortOmitted(model, effort) {
		argv = append(argv, "--effort", effort)
	}
	argv = append(argv, "--settings", settingsPath)
	for _, root := range roots {
		argv = append(argv, "--add-dir", root)
	}
	env = agyReviewerEnv(os.Environ(), agyHome)
	return argv, env, cleanup, nil
}
