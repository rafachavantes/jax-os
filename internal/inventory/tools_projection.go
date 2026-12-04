package inventory

import (
	"path/filepath"
	"strings"
)

// PluginInfo is the projected plugin row.
type PluginInfo struct {
	Name        string   `json:"name"`
	Marketplace *string  `json:"marketplace"`
	Version     *string  `json:"version"`
	Enabled     bool     `json:"enabled"`
	Group       string   `json:"group"`
	Skills      []string `json:"skills"`
}

// SkillInfo is the projected skill row.
type SkillInfo struct {
	Name   string `json:"name"`
	Source string `json:"source"`
}

// AgentInfo is the projected agent row.
type AgentInfo struct {
	Name        string  `json:"name"`
	Description *string `json:"description"`
}

// AppTools is one executor's projection.
type AppTools struct {
	Plugins        []PluginInfo `json:"plugins"`
	Skills         []SkillInfo  `json:"skills"`
	Agents         []AgentInfo  `json:"agents"`
	LoadingSources []string     `json:"loadingSources,omitempty"`
}

// ToolsData is the four-executor projection.
type ToolsData struct {
	Claude   any `json:"claude"`
	Codex    any `json:"codex"`
	OpenCode any `json:"opencode"`
	Agy      any `json:"agy"`
}

// NormalizedSpecifier splits a plugin specifier at its last @.
func NormalizedSpecifier(spec string) (string, *string) {
	if strings.HasPrefix(spec, "/") {
		parts := strings.Split(spec, "/")
		name := spec
		for i := len(parts) - 1; i >= 0; i-- {
			if parts[i] != "" {
				name = parts[i]
				break
			}
		}
		return name, nil
	}
	if at := strings.Index(spec, "@git+"); at > 0 {
		return spec[:at], nil
	}
	if at := strings.LastIndex(spec, "@"); at > 0 {
		version := spec[at+1:]
		return spec[:at], &version
	}
	return spec, nil
}

// LocalPluginName strips a local plugin file extension.
func LocalPluginName(filename string) string {
	for _, suffix := range []string{".js", ".ts", ".tsx"} {
		if strings.HasSuffix(filename, suffix) {
			return strings.TrimSuffix(filename, suffix)
		}
	}
	return filename
}

// CodexGroup classifies a Codex marketplace.
func CodexGroup(marketplace *string) string {
	if marketplace != nil && strings.HasPrefix(*marketplace, "openai-") {
		return "system"
	}
	return "yours"
}

func splitRegistration(registration string) (string, *string) {
	at := strings.LastIndex(registration, "@")
	if at > 0 {
		marketplace := registration[at+1:]
		return registration[:at], &marketplace
	}
	return registration, nil
}

func isUnder(root, target string) bool {
	if target == root {
		return true
	}
	return strings.HasPrefix(target, root+string(filepath.Separator))
}

func resolveLinkTarget(item Item) *string {
	if item.CanonicalTarget == nil {
		return nil
	}
	raw := *item.CanonicalTarget
	if !filepath.IsAbs(raw) {
		raw = filepath.Join(filepath.Dir(item.Path), raw)
	}
	resolved, err := filepath.EvalSymlinks(raw)
	if err != nil {
		return nil
	}
	return &resolved
}

func projectSkill(item Item, registry string) SkillInfo {
	if item.State == "broken" {
		return SkillInfo{Name: item.Name, Source: "broken"}
	}
	if item.Origin == "registration-link" {
		if resolved := resolveLinkTarget(item); resolved != nil && isUnder(registry, *resolved) {
			return SkillInfo{Name: item.Name, Source: "registry"}
		}
	}
	return SkillInfo{Name: item.Name, Source: "dir"}
}

func projectPlugin(item Item, bundled map[string][]string) PluginInfo {
	enabled := item.State == "enabled"
	skills := bundled[item.Registration]
	if skills == nil {
		skills = []string{}
	}
	switch item.Executor {
	case ExecutorClaude:
		name, marketplace := splitRegistration(item.Registration)
		return PluginInfo{Name: name, Marketplace: marketplace, Version: item.InstalledVersion, Enabled: enabled, Group: "yours", Skills: skills}
	case ExecutorCodex:
		name, marketplace := splitRegistration(item.Registration)
		return PluginInfo{Name: name, Marketplace: marketplace, Enabled: enabled, Group: CodexGroup(marketplace), Skills: skills}
	case ExecutorAgy:
		return PluginInfo{Name: item.Name, Enabled: enabled, Group: "yours", Skills: skills}
	default:
		if item.Origin == "local-file" {
			return PluginInfo{Name: LocalPluginName(item.Name), Enabled: enabled, Group: "yours", Skills: skills}
		}
		name, version := NormalizedSpecifier(item.Registration)
		return PluginInfo{Name: name, Version: version, Enabled: enabled, Group: "yours", Skills: skills}
	}
}

func projectExecutor(executor Executor, data Data, registry string) any {
	bucket, ok := data.Executors[string(executor)]
	if !ok {
		return map[string]any{"error": "inventory-missing"}
	}
	if !bucket.OK {
		message := ""
		if bucket.Error != nil {
			message = *bucket.Error
		}
		return map[string]any{"error": message}
	}
	bundled := map[string][]string{}
	for _, item := range bucket.Items {
		if item.Kind == KindSkill && item.Parent != nil {
			bundled[*item.Parent] = append(bundled[*item.Parent], item.Name)
		}
	}
	plugins := []PluginInfo{}
	skills := []SkillInfo{}
	agents := []AgentInfo{}
	for _, item := range bucket.Items {
		switch item.Kind {
		case KindPlugin:
			plugins = append(plugins, projectPlugin(item, bundled))
		case KindSkill:
			skills = append(skills, projectSkill(item, registry))
		case KindAgent:
			var description *string
			if item.Description != "" {
				value := item.Description
				description = &value
			}
			agents = append(agents, AgentInfo{Name: item.Name, Description: description})
		}
	}
	projected := AppTools{Plugins: plugins, Skills: skills, Agents: agents}
	if bucket.LoadingSources != nil {
		projected.LoadingSources = bucket.LoadingSources
	}
	return projected
}

// ProjectTools builds the Tools Viewer projection from inventory data.
func ProjectTools(data Data, userHome string) ToolsData {
	registry := filepath.Join(userHome, ".agents", "skills")
	if resolved, err := filepath.EvalSymlinks(registry); err == nil {
		registry = resolved
	}
	return ToolsData{
		Claude:   projectExecutor(ExecutorClaude, data, registry),
		Codex:    projectExecutor(ExecutorCodex, data, registry),
		OpenCode: projectExecutor(ExecutorOpenCode, data, registry),
		Agy:      projectExecutor(ExecutorAgy, data, registry),
	}
}
