package flow

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
)

var launchKeys = []string{"profile_name", "settings_revision", "model", "runtime_model", "effort", "credential"}

const (
	configStdoutCap = 2 << 20
	openRouterNPM   = "@openrouter/ai-sdk-provider"
	sourceCap       = 1 << 20
)

func builderEnvironment(e *Env, profile agentsettings.BuilderProfile) ([]string, error) {
	inherited := os.Environ()
	out := make([]string, 0, len(inherited)+1)
	for _, entry := range inherited {
		if strings.HasPrefix(entry, "BWS_ACCESS_TOKEN=") {
			continue
		}
		out = append(out, entry)
	}
	out = append(out, "JAXFLOW_ONESHOT=1")
	if profile.Credential.Kind != "env" {
		return out, nil
	}
	values, err := agentsettings.ReadEnvFile(filepath.Join(e.JaxosHome, ".env"), true)
	if err != nil {
		return nil, err
	}
	value := values[profile.Credential.Env]
	if value == "" {
		return nil, configedit.Refuse("agent-settings-malformed")
	}
	return append(out, profile.Credential.Env+"="+value), nil
}

func sourceToken(path string) (string, error) {
	info, err := os.Lstat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return "absent", nil
		}
		return "", configedit.Refuse("agent-settings-permissions")
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return "", configedit.Refuse("agent-settings-symlink")
	}
	if !info.Mode().IsRegular() {
		return "", configedit.Refuse("agent-settings-not-file")
	}
	raw, err := configedit.ReadFileCapped(path, sourceCap, "agent-settings")
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}

func requireSourceRevisions(e *Env, settings *agentsettings.AgentSettings) error {
	paths := agentsettings.DefaultPaths(e.JaxosHome, e.UserHome)
	for name, expected := range map[string]string{
		"opencode.json":  settings.SourceRevisions.OpenCodeJSON,
		"opencode.jsonc": settings.SourceRevisions.OpenCodeJSONC,
	} {
		path := paths.OpenCodeJSON
		if name == "opencode.jsonc" {
			path = paths.OpenCodeJSONC
		}
		token, err := sourceToken(path)
		if err != nil {
			return err
		}
		if token != expected {
			return configedit.Refuse("agent-settings-source-changed")
		}
	}
	return nil
}

func readEffectiveConfig(e *Env, childEnv []string, worktree string) (map[string]any, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "opencode", "debug", "config", "--pure")
	cmd.Dir = worktree
	cmd.Env = childEnv
	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	if stdout.Len() > configStdoutCap {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	var parsed map[string]any
	if err := json.Unmarshal([]byte(stdout.String()), &parsed); err != nil {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	if parsed == nil {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	return parsed, nil
}

func routingOverride(container map[string]any) (map[string]any, error) {
	if container == nil {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	var nested map[string]any
	if options, ok := container["options"].(map[string]any); ok {
		if provider, exists := options["provider"]; exists {
			mapped, ok := provider.(map[string]any)
			if !ok {
				return nil, configedit.Refuse("agent-profile-conflict")
			}
			nested = mapped
		}
	}
	var direct map[string]any
	if provider, exists := container["provider"]; exists {
		mapped, ok := provider.(map[string]any)
		if !ok {
			return nil, configedit.Refuse("agent-profile-conflict")
		}
		direct = mapped
	}
	if nested == nil {
		return direct, nil
	}
	if direct == nil {
		return nested, nil
	}
	if !jsonEqual(direct, nested) {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	return nested, nil
}

func jsonEqual(left, right any) bool {
	leftRaw, err := json.Marshal(left)
	if err != nil {
		return false
	}
	rightRaw, err := json.Marshal(right)
	if err != nil {
		return false
	}
	return string(leftRaw) == string(rightRaw)
}

func requireRouting(saved, observed map[string]any, required bool) error {
	if observed == nil {
		if required && saved != nil {
			return configedit.Refuse("agent-profile-conflict")
		}
		return nil
	}
	if saved == nil || !jsonEqual(saved, observed) {
		return configedit.Refuse("agent-profile-conflict")
	}
	return nil
}

func resolveManagedProfile(settings *agentsettings.AgentSettings, profileName string, effective map[string]any) (map[string]any, error) {
	if profileName != "default" && profileName != "fallback" || effective == nil {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	if settings.Builders == nil {
		return nil, configedit.Refuse("agent-settings-uninitialized")
	}
	profile := settings.Builders.Default
	if profileName == "fallback" {
		profile = settings.Builders.Fallback
	}
	alias := "jaxflow-builder-" + profileName
	providers, _ := effective["provider"].(map[string]any)
	provider, _ := providers[profile.Connection].(map[string]any)
	if provider == nil {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	npm, _ := provider["npm"].(string)
	if profile.Routing == nil {
		if npm == openRouterNPM {
			return nil, configedit.Refuse("agent-profile-conflict")
		}
	} else if npm != openRouterNPM {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	models, _ := provider["models"].(map[string]any)
	nativeModel, _ := models[alias].(map[string]any)
	if nativeModel == nil || nativeModel["id"] != profile.Model {
		return nil, configedit.Refuse("agent-profile-conflict")
	}
	savedRouting, _ := json.Marshal(profile.Routing)
	var savedRoutingMap map[string]any
	_ = json.Unmarshal(savedRouting, &savedRoutingMap)
	observed, err := routingOverride(nativeModel)
	if err != nil {
		return nil, err
	}
	if err := requireRouting(savedRoutingMap, observed, true); err != nil {
		return nil, err
	}
	effort := ""
	if profile.Effort != nil {
		effort = *profile.Effort
		variants, _ := nativeModel["variants"].(map[string]any)
		variant, _ := variants[effort].(map[string]any)
		if variant == nil {
			return nil, configedit.Refuse("agent-profile-conflict")
		}
		if npm == openRouterNPM {
			reasoning, _ := variant["reasoning"].(map[string]any)
			if reasoning == nil || reasoning["effort"] != effort {
				return nil, configedit.Refuse("agent-profile-conflict")
			}
		}
		variantRouting, routingErr := routingOverride(variant)
		if routingErr != nil {
			return nil, routingErr
		}
		if err := requireRouting(savedRoutingMap, variantRouting, false); err != nil {
			return nil, err
		}
	}
	if agent, ok := effective["agent"].(map[string]any); ok {
		if buildAgent, exists := agent["build"]; exists {
			buildMap, ok := buildAgent.(map[string]any)
			if !ok {
				return nil, configedit.Refuse("agent-profile-conflict")
			}
			buildRouting, routingErr := routingOverride(buildMap)
			if routingErr != nil {
				return nil, routingErr
			}
			if err := requireRouting(savedRoutingMap, buildRouting, false); err != nil {
				return nil, err
			}
			inherited, hasInherited := buildMap["variant"]
			if effort == "" {
				if hasInherited && inherited != nil {
					return nil, configedit.Refuse("agent-profile-conflict")
				}
			} else if hasInherited && inherited != effort {
				return nil, configedit.Refuse("agent-profile-conflict")
			}
		}
	}
	selection := map[string]any{
		"profile_name":      profileName,
		"settings_revision": settings.Revision,
		"model":             profile.Connection + "/" + profile.Model,
		"runtime_model":     profile.Connection + "/" + alias,
		"effort":            nil,
		"credential":        map[string]any{"kind": profile.Credential.Kind, "env": profile.Credential.Env},
	}
	if effort != "" {
		selection["effort"] = effort
	}
	return selection, nil
}
