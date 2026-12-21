package flow

import (
	"fmt"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

// ReviewerSelection is the resolved reviewer runtime/model/effort.
type ReviewerSelection struct {
	Runtime string
	Model   string
	Effort  string
}

func defaultReviewerModel(runtime string) (string, string) {
	switch runtime {
	case "claude":
		return defaultReviewerClaudeModel, defaultReviewerClaudeEffort
	case "agy":
		return defaultReviewerAgyModel, defaultReviewerAgyEffort
	default:
		return defaultReviewerCodexModel, defaultReviewerCodexEffort
	}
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

func selectReviewerRuntimeForCaller(routing agentsettings.ReviewerRouting, caller string) string {
	switch caller {
	case "claude":
		return routing.Claude
	case "codex":
		return routing.Codex
	case "agy":
		return routing.Agy
	}
	return ""
}

// SelectReviewer resolves the cold reviewer runtime, model, and effort.
func SelectReviewer(e *Env, caller, reviewerOverride, modelOverride, effortOverride string) (ReviewerSelection, error) {
	switch caller {
	case "claude", "codex", "agy", "jaxos":
	default:
		return ReviewerSelection{}, Refuse("agent-settings-malformed")
	}
	if reviewerOverride != "" && !reviewerRuntimes[reviewerOverride] {
		return ReviewerSelection{}, Refuse("reviewer-invalid", "hint: valid reviewers are claude, codex, agy")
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
		case "agy":
			return agents.Agy
		}
		return false
	}
	enabled := []string{}
	for _, runtime := range []string{"claude", "codex", "agy"} {
		if agentOn(runtime) {
			enabled = append(enabled, runtime)
		}
	}
	if len(enabled) == 0 {
		return ReviewerSelection{}, Refuse("no-reviewer-agent", "hint: a review needs Claude, Codex, or Antigravity (claude, codex, or agy): turn one on in /settings -> General")
	}
	firstEnabled := func(order []string) string {
		for _, runtime := range order {
			if agentOn(runtime) {
				return runtime
			}
		}
		return order[0]
	}
	saved, readErr := agentsettings.ReadSettings(filepath.Join(e.JaxosHome, "agent-settings.json"))
	if readErr != nil {
		code, _ := configedit.CodeOf(readErr)
		if code == "" {
			code = "agent-settings-permissions"
		}
		return ReviewerSelection{}, Refuse(code)
	}
	runtime := ""
	switch {
	case reviewerOverride != "":
		if !agentOn(reviewerOverride) {
			return ReviewerSelection{}, Refuse("reviewer-agent-disabled", fmt.Sprintf(
				"hint: requested reviewer %s is disabled in /settings -> General; enabled reviewers: %s (re-run with --reviewer %s)",
				reviewerOverride, strings.Join(enabled, ", "), enabled[0]))
		}
		runtime = reviewerOverride
	case saved != nil && saved.SchemaVersion >= 2:
		if caller == "jaxos" {
			runtime = firstEnabled([]string{"codex", "claude", "agy"})
		} else {
			runtime = selectReviewerRuntimeForCaller(saved.ReviewerRouting, caller)
		}
		if !agentOn(runtime) {
			return ReviewerSelection{}, Refuse("reviewer-agent-disabled", fmt.Sprintf(
				"hint: configured reviewer %s for %s is disabled in /settings -> General; enabled reviewers: %s (re-run with --reviewer %s or update /settings -> Agents)",
				runtime, caller, strings.Join(enabled, ", "), enabled[0]))
		}
	default:
		if caller == "jaxos" {
			runtime = firstEnabled([]string{"codex", "claude", "agy"})
		} else {
			runtime = selectReviewerRuntimeForCaller(agentsettings.DefaultReviewerRouting(agents), caller)
		}
	}
	if modelOverride != "" && !validReviewerModel(modelOverride) {
		return ReviewerSelection{}, Refuse("reviewer-model-invalid")
	}
	if effortOverride != "" && !reviewerEfforts[runtime][effortOverride] {
		return ReviewerSelection{}, Refuse("reviewer-effort-invalid")
	}
	model, effort := defaultReviewerModel(runtime)
	if saved != nil {
		var spec agentsettings.ReviewerSpec
		switch runtime {
		case "claude":
			spec = saved.Reviewers.Claude
		case "codex":
			spec = saved.Reviewers.Codex
		case "agy":
			spec = saved.Reviewers.Agy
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
	return ReviewerSelection{Runtime: runtime, Model: model, Effort: effort}, nil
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
