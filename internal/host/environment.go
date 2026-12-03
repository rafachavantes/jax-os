package host

import (
	"encoding/json"
	"os"
)

// ComponentID is the fixed component order identifier.
type ComponentID string

const (
	ComponentDatabase   ComponentID = "database"
	ComponentProjects   ComponentID = "projects"
	ComponentTmux       ComponentID = "tmux"
	ComponentTtyd       ComponentID = "ttyd"
	ComponentGithub     ComponentID = "github"
	ComponentLinear     ComponentID = "linear"
	ComponentClaude     ComponentID = "claude"
	ComponentCodex      ComponentID = "codex"
	ComponentOpencode   ComponentID = "opencode"
	ComponentAgy        ComponentID = "agy"
	ComponentMetrics    ComponentID = "metrics"
	ComponentHostProbes ComponentID = "host-probes"
	ComponentEnvFile    ComponentID = "env-file"
)

// ComponentState is the diagnostics state.
type ComponentState string

const (
	StateHealthy            ComponentState = "healthy"
	StateNeedsConfiguration ComponentState = "needs-configuration"
	StateFailed             ComponentState = "failed"
	StateDisabledDefault    ComponentState = "disabled-default"
	StateDisabledExplicit   ComponentState = "disabled-explicit"
	StateUnavailable        ComponentState = "unavailable"
	StateUnknown            ComponentState = "unknown"
	StateNotApplicable      ComponentState = "not-applicable"
)

// ComponentResult is one diagnostics row; Detail and LastGoodAt serialize as
// null when absent.
type ComponentResult struct {
	ID         ComponentID    `json:"id"`
	State      ComponentState `json:"state"`
	Detail     *string        `json:"detail"`
	ObservedAt string         `json:"observedAt"`
	LastGoodAt *string        `json:"lastGoodAt"`
}

// ComponentsSection is the /api/environment?section=components payload.
type ComponentsSection struct {
	ObservedAt string            `json:"observedAt"`
	Components []ComponentResult `json:"components"`
}

// KeyPresence records explicit settings.json keys for disabled-default vs
// disabled-explicit.
type KeyPresence struct {
	Linear     bool
	Ttyd       bool
	Webhook    bool
	Classifier bool
	Github     bool
	Vault      bool
	Agents     struct {
		Claude   bool
		Codex    bool
		Opencode bool
		Agy      bool
	}
}

// SettingsPresence derives explicit key presence from raw settings bytes.
func SettingsPresence(raw []byte) KeyPresence {
	out := KeyPresence{}
	var root map[string]any
	if err := json.Unmarshal(raw, &root); err != nil {
		return out
	}
	integrations, _ := root["integrations"].(map[string]any)
	if integrations == nil {
		return out
	}
	if _, ok := integrations["linear"]; ok {
		out.Linear = true
	}
	if _, ok := integrations["ttyd"]; ok {
		out.Ttyd = true
	}
	if _, ok := integrations["webhook"]; ok {
		out.Webhook = true
	}
	if _, ok := integrations["classifier"]; ok {
		out.Classifier = true
	}
	if _, ok := integrations["github"]; ok {
		out.Github = true
	}
	if _, ok := integrations["vault"]; ok {
		out.Vault = true
	}
	if agents, ok := integrations["agents"].(map[string]any); ok {
		_, out.Agents.Claude = agents["claude"]
		_, out.Agents.Codex = agents["codex"]
		_, out.Agents.Opencode = agents["opencode"]
		_, out.Agents.Agy = agents["agy"]
	} else if subscriptions, ok := integrations["subscriptions"].(map[string]any); ok {
		_, out.Agents.Claude = subscriptions["claude"]
		_, out.Agents.Codex = subscriptions["codex"]
		_, out.Agents.Opencode = subscriptions["opencodeGo"]
	}
	return out
}

// ReadPresence reads settings.json for key presence; absent/unreadable files
// yield no explicit keys.
func ReadPresence(path string) KeyPresence {
	raw, err := os.ReadFile(path)
	if err != nil {
		return KeyPresence{}
	}
	return SettingsPresence(raw)
}

// MountInfo is one /proc/self/mountinfo row.
