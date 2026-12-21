package flow

import (
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/core"
)

// ReviewerSelection is the resolved reviewer runtime/model/effort.
type ReviewerSelection struct {
	Runtime  string
	Model    string
	Effort   string
	Fallback string
}

var oppositeRuntime = map[string]string{"claude": "codex", "codex": "claude", "agy": "codex", "jaxos": "codex"}

var fallbackRuntime = map[string]string{"claude": "claude", "codex": "codex", "agy": "claude", "jaxos": "claude"}

// ReviewerFallback reports "<opposite> off" when runtime is not the caller's opposite.
func ReviewerFallback(caller, runtime string) string {
	opposite, ok := oppositeRuntime[caller]
	if !ok || runtime == opposite {
		return ""
	}
	return opposite + " off"
}

func defaultReviewerModel(runtime string) (string, string) {
	if runtime == "claude" {
		return defaultReviewerClaudeModel, defaultReviewerClaudeEffort
	}
	return defaultReviewerCodexModel, defaultReviewerCodexEffort
}

func validReviewerModel(value string) bool {
	if value == "" || strings.HasPrefix(value, "-") || len(value) > 256 {
		return false
	}
	for _, r := range value {
		if r <= ' ' || r == 0x7f {
			return false
		}
	}
	return true
}

// SelectReviewer mirrors jaxflow_settings.select_reviewer.
func SelectReviewer(e *Env, caller, modelOverride, effortOverride string) (ReviewerSelection, error) {
	opposite, ok := oppositeRuntime[caller]
	if !ok {
		return ReviewerSelection{}, Refuse("agent-settings-malformed")
	}
	settings, err := e.ReadSettings()
	if err != nil {
		return ReviewerSelection{}, Refuse("settings-unreadable", "hint: fix settings.json or save /settings")
	}
	agents := settings.Integrations.Agents
	agentOn := func(name string) bool {
		switch name {
		case "claude":
			return agents.Claude
		case "codex":
			return agents.Codex
		case "opencode":
			return agents.Opencode
		case "agy":
			return agents.Agy
		}
		return false
	}
	runtime := opposite
	if !agentOn(runtime) {
		runtime = fallbackRuntime[caller]
		if !agentOn(runtime) {
			return ReviewerSelection{}, Refuse("no-reviewer-agent", "hint: a review needs claude or codex: turn one on in /settings")
		}
	}
	if modelOverride != "" && !validReviewerModel(modelOverride) {
		return ReviewerSelection{}, Refuse("reviewer-model-invalid")
	}
	if effortOverride != "" && !reviewerEfforts[runtime][effortOverride] {
		return ReviewerSelection{}, Refuse("reviewer-effort-invalid")
	}
	model, effort := defaultReviewerModel(runtime)
	if saved, readErr := agentsettings.ReadSettings(filepath.Join(e.JaxosHome, "agent-settings.json")); readErr == nil && saved != nil {
		spec := saved.Reviewers.Claude
		if runtime == "codex" {
			spec = saved.Reviewers.Codex
		}
		if spec.Model != "" {
			model = spec.Model
		}
		if spec.Effort != "" {
			effort = spec.Effort
		}
	}
	if modelOverride != "" {
		model = modelOverride
	}
	if effortOverride != "" {
		effort = effortOverride
	}
	return ReviewerSelection{Runtime: runtime, Model: model, Effort: effort, Fallback: ReviewerFallback(caller, runtime)}, nil
}

// BuilderSelection is the resolved managed builder profile.
type BuilderSelection struct {
	Runtime          string
	Model            string
	Effort           string
	ProfileName      string
	RequestedProfile string
}

// SelectBuilderProfile mirrors jaxflow_settings.select_builder + the profile fields.
func SelectBuilderProfile(e *Env, fallback bool, builder, model, effort string) (BuilderSelection, error) {
	settings, err := e.ReadSettings()
	if err != nil {
		return BuilderSelection{}, Refuse("settings-unreadable", "hint: fix settings.json or save /settings")
	}
	if !settings.Integrations.Agents.Opencode {
		return BuilderSelection{}, Refuse("agent-disabled: opencode", "hint: turn OpenCode on in /settings -> General")
	}
	saved, readErr := agentsettings.ReadSettings(filepath.Join(e.JaxosHome, "agent-settings.json"))
	if readErr != nil {
		return BuilderSelection{}, Refuse("agent-settings-permissions")
	}
	if saved == nil {
		return BuilderSelection{}, Refuse("agent-settings-uninitialized", "hint: no builder model is configured; pick one in /settings (Agents) and save, then retry")
	}
	if saved.Builders == nil {
		return BuilderSelection{}, Refuse("agent-settings-uninitialized", "hint: no builder model is configured; pick one in /settings (Agents) and save, then retry")
	}
	if (builder != "" && builder != "opencode-builder") || model != "" || effort != "" {
		return BuilderSelection{}, Refuse("agent-settings-override")
	}
	profileName := "default"
	profile := saved.Builders.Default
	if fallback {
		profileName = "fallback"
		profile = saved.Builders.Fallback
	}
	resolvedModel := strings.TrimSuffix(profile.Connection, "/") + "/" + profile.Model
	resolvedEffort := "n/a"
	if profile.Effort != nil {
		resolvedEffort = *profile.Effort
	}
	if resolvedModel == "/" || !validReviewerModel(resolvedModel) || core.UTF16Len(resolvedModel) > HubCaps["model"] {
		return BuilderSelection{}, Refuse("model-invalid")
	}
	if resolvedEffort == "" || core.UTF16Len(resolvedEffort) > HubCaps["effort"] {
		return BuilderSelection{}, Refuse("effort-invalid")
	}
	return BuilderSelection{
		Runtime: "opencode-builder", Model: resolvedModel, Effort: resolvedEffort,
		ProfileName: profileName, RequestedProfile: profileName,
	}, nil
}
