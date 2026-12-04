package core

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

var (
	ErrSettingsUnreadable = errors.New("settings-unreadable")
	ErrSettingsMalformed  = errors.New("settings-malformed")
)

type MonitoredUnits struct {
	User   []string `json:"user"`
	System []string `json:"system"`
}

type AgentIntegrations struct {
	Claude   bool `json:"claude"`
	Codex    bool `json:"codex"`
	Opencode bool `json:"opencode"`
	Agy      bool `json:"agy"`
}

// SubscriptionIntegrations decouples the experimental quota meters from the
// agent switches; nil means "derive from Agents".
type SubscriptionIntegrations struct {
	Claude     bool `json:"claude"`
	Codex      bool `json:"codex"`
	OpencodeGo bool `json:"opencodeGo"`
	Agy        bool `json:"agy"`
}

type Integrations struct {
	Linear        bool                      `json:"linear"`
	Ttyd          bool                      `json:"ttyd"`
	Webhook       bool                      `json:"webhook"`
	Agents        AgentIntegrations         `json:"agents"`
	Subscriptions *SubscriptionIntegrations `json:"subscriptions,omitempty"`
	Classifier    bool                      `json:"classifier"`
	Github        bool                      `json:"github"`
	Vault         bool                      `json:"vault"`
}

type GeneralSettings struct {
	OwnerName      string         `json:"ownerName"`
	Locale         string         `json:"locale"`
	ReposRoot      string         `json:"reposRoot"`
	VaultPath      *string        `json:"vaultPath"`
	MonitoredUnits MonitoredUnits `json:"monitoredUnits"`
	Integrations   Integrations   `json:"integrations"`
}

var TopSettingKeys = []string{"ownerName", "locale", "reposRoot", "vaultPath", "monitoredUnits", "integrations"}

var (
	monitoredUnitKeys      = []string{"user", "system"}
	agentKeys              = []string{"claude", "codex", "opencode", "agy"}
	legacySubscriptionKeys = []string{"claude", "codex", "opencodeGo"}
	subscriptionKeys       = []string{"claude", "codex", "opencodeGo", "agy"}
	boolIntegrationKeys    = []string{"linear", "ttyd", "webhook", "classifier", "github", "vault"}
	integrationKeys        = []string{"linear", "ttyd", "webhook", "classifier", "github", "vault", "agents", "subscriptions", "hermesTokens"}
)

func DefaultSettings(userHome string) GeneralSettings {
	return GeneralSettings{
		OwnerName: "",
		Locale:    "en-US",
		ReposRoot: filepath.Join(userHome, "repos"),
		VaultPath: nil,
		MonitoredUnits: MonitoredUnits{
			User:   []string{},
			System: []string{},
		},
		Integrations: Integrations{
			Agents: AgentIntegrations{},
		},
	}
}

func malformed(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrSettingsMalformed, fmt.Sprintf(format, args...))
}

var errNotObject = errors.New("not an object")

// decodeStrictObject decodes a JSON object into raw members, rejecting
// duplicates and non-object inputs.
func decodeStrictObject(raw []byte) (map[string]json.RawMessage, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	if d, ok := tok.(json.Delim); !ok || d != '{' {
		return nil, errNotObject
	}
	out := make(map[string]json.RawMessage)
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key, ok := tok.(string)
		if !ok {
			return nil, errNotObject
		}
		if _, dup := out[key]; dup {
			return nil, fmt.Errorf("duplicate key %q", key)
		}
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, err
		}
		out[key] = v
	}
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	var extra any
	if err := dec.Decode(&extra); !errors.Is(err, io.EOF) {
		return nil, errNotObject
	}
	return out, nil
}

func isNullRaw(raw json.RawMessage) bool {
	return string(bytes.TrimSpace(raw)) == "null"
}

func decodeStrictBool(raw json.RawMessage) (bool, error) {
	switch string(bytes.TrimSpace(raw)) {
	case "true":
		return true, nil
	case "false":
		return false, nil
	}
	return false, errNotObject
}

func decodeStrictString(raw json.RawMessage) (string, error) {
	var s string
	if len(bytes.TrimSpace(raw)) == 0 || bytes.TrimSpace(raw)[0] != '"' {
		return "", errNotObject
	}
	if err := json.Unmarshal(raw, &s); err != nil {
		return "", err
	}
	return s, nil
}

func decodeStrictStringSlice(raw json.RawMessage) ([]string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, errNotObject
	}
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, err
	}
	arr, ok := v.([]any)
	if !ok {
		return nil, errNotObject
	}
	out := make([]string, 0, len(arr))
	for _, item := range arr {
		s, ok := item.(string)
		if !ok {
			return nil, errNotObject
		}
		out = append(out, s)
	}
	return out, nil
}

func closed(obj map[string]json.RawMessage, allowed []string) bool {
	for k := range obj {
		found := false
		for _, a := range allowed {
			if k == a {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func parseMonitoredUnits(raw json.RawMessage) (MonitoredUnits, error) {
	out := MonitoredUnits{User: []string{}, System: []string{}}
	if raw == nil {
		return out, nil
	}
	obj, err := decodeStrictObject(raw)
	if err != nil {
		return out, err
	}
	if !closed(obj, monitoredUnitKeys) {
		return out, errNotObject
	}
	if v, ok := obj["user"]; ok {
		if out.User, err = decodeStrictStringSlice(v); err != nil {
			return out, err
		}
	}
	if v, ok := obj["system"]; ok {
		if out.System, err = decodeStrictStringSlice(v); err != nil {
			return out, err
		}
	}
	return out, nil
}

func parseBools(obj map[string]json.RawMessage, keys []string) (map[string]bool, error) {
	out := make(map[string]bool, len(keys))
	for _, k := range keys {
		raw, ok := obj[k]
		if !ok {
			out[k] = false
			continue
		}
		v, err := decodeStrictBool(raw)
		if err != nil {
			return nil, err
		}
		out[k] = v
	}
	return out, nil
}

func parseAgents(obj map[string]json.RawMessage) (AgentIntegrations, error) {
	if raw, ok := obj["agents"]; ok {
		inner, err := decodeStrictObject(raw)
		if err != nil {
			return AgentIntegrations{}, err
		}
		if !closed(inner, agentKeys) {
			return AgentIntegrations{}, errNotObject
		}
		bools, err := parseBools(inner, agentKeys)
		if err != nil {
			return AgentIntegrations{}, err
		}
		return AgentIntegrations{Claude: bools["claude"], Codex: bools["codex"], Opencode: bools["opencode"], Agy: bools["agy"]}, nil
	}
	if raw, ok := obj["subscriptions"]; ok {
		inner, err := decodeStrictObject(raw)
		if err != nil {
			return AgentIntegrations{}, err
		}
		if !closed(inner, legacySubscriptionKeys) {
			return AgentIntegrations{}, errNotObject
		}
		bools, err := parseBools(inner, legacySubscriptionKeys)
		if err != nil {
			return AgentIntegrations{}, err
		}
		return AgentIntegrations{Claude: bools["claude"], Codex: bools["codex"], Opencode: bools["opencodeGo"], Agy: false}, nil
	}
	return AgentIntegrations{}, nil
}

func parseIntegrations(raw json.RawMessage) (Integrations, error) {
	out := Integrations{}
	if raw == nil {
		return out, nil
	}
	obj, err := decodeStrictObject(raw)
	if err != nil {
		return out, err
	}
	if !closed(obj, integrationKeys) {
		return out, errNotObject
	}
	bools, err := parseBools(obj, boolIntegrationKeys)
	if err != nil {
		return out, err
	}
	out.Linear = bools["linear"]
	out.Ttyd = bools["ttyd"]
	out.Webhook = bools["webhook"]
	out.Classifier = bools["classifier"]
	out.Github = bools["github"]
	out.Vault = bools["vault"]
	agents, err := parseAgents(obj)
	if err != nil {
		return out, err
	}
	out.Agents = agents
	// A subscriptions OBJECT alongside agents is the independent quota-meter
	// switch and must be validated strictly (never silently fall back to
	// agents). A non-object legacy value is ignored, preserving Wave 1.
	if rawSubs, ok := obj["subscriptions"]; ok {
		if _, hasAgents := obj["agents"]; hasAgents {
			if trimmed := bytes.TrimSpace(rawSubs); len(trimmed) > 0 && trimmed[0] == '{' {
				inner, err := decodeStrictObject(rawSubs)
				if err != nil {
					return out, err
				}
				if !closed(inner, subscriptionKeys) {
					return out, errNotObject
				}
				bools, err := parseBools(inner, subscriptionKeys)
				if err != nil {
					return out, err
				}
				out.Subscriptions = &SubscriptionIntegrations{
					Claude:     bools["claude"],
					Codex:      bools["codex"],
					OpencodeGo: bools["opencodeGo"],
					Agy:        bools["agy"],
				}
			}
		}
	}
	return out, nil
}

// EffectiveSubscriptions returns the explicit quota-meter switches when set,
// otherwise the agent switches (legacy behavior).
func (i Integrations) EffectiveSubscriptions() SubscriptionIntegrations {
	if i.Subscriptions != nil {
		return *i.Subscriptions
	}
	return SubscriptionIntegrations{
		Claude:     i.Agents.Claude,
		Codex:      i.Agents.Codex,
		OpencodeGo: i.Agents.Opencode,
		Agy:        i.Agents.Agy,
	}
}

// ParseSettings strictly parses $JAXOS_HOME/settings.json bytes.
func ParseSettings(raw []byte, userHome string) (GeneralSettings, error) {
	def := DefaultSettings(userHome)
	obj, err := decodeStrictObject(raw)
	if err != nil {
		return def, malformed("invalid settings object")
	}
	if !closed(obj, TopSettingKeys) {
		return def, malformed("unknown top-level key")
	}
	out := def
	if v, ok := obj["ownerName"]; ok {
		if out.OwnerName, err = decodeStrictString(v); err != nil {
			return def, malformed("ownerName")
		}
	}
	if v, ok := obj["locale"]; ok {
		s, err := decodeStrictString(v)
		if err != nil || (s != "en-US" && s != "pt-BR") {
			return def, malformed("locale")
		}
		out.Locale = s
	}
	if v, ok := obj["reposRoot"]; ok {
		if out.ReposRoot, err = decodeStrictString(v); err != nil {
			return def, malformed("reposRoot")
		}
	}
	if v, ok := obj["vaultPath"]; ok {
		if isNullRaw(v) {
			out.VaultPath = nil
		} else {
			s, err := decodeStrictString(v)
			if err != nil {
				return def, malformed("vaultPath")
			}
			out.VaultPath = &s
		}
	}
	if v, ok := obj["monitoredUnits"]; ok {
		if out.MonitoredUnits, err = parseMonitoredUnits(v); err != nil {
			return def, malformed("monitoredUnits")
		}
	}
	if v, ok := obj["integrations"]; ok {
		if out.Integrations, err = parseIntegrations(v); err != nil {
			return def, malformed("integrations")
		}
	}
	return out, nil
}

func settingsPath(jaxosHome string) string { return filepath.Join(jaxosHome, "settings.json") }

// ReadGeneralSettings reads and parses settings.json dynamically.
func ReadGeneralSettings(jaxosHome, userHome string) (GeneralSettings, error) {
	path := settingsPath(jaxosHome)
	info, err := os.Stat(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return DefaultSettings(userHome), nil
		}
		return GeneralSettings{}, ErrSettingsUnreadable
	}
	if !info.Mode().IsRegular() {
		return GeneralSettings{}, ErrSettingsUnreadable
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return GeneralSettings{}, ErrSettingsUnreadable
	}
	return ParseSettings(raw, userHome)
}

// SettingsFileExistsStat reports whether settings.json exists; only ENOENT
// yields (false, nil).
func SettingsFileExistsStat(jaxosHome string) (bool, error) {
	_, err := os.Stat(settingsPath(jaxosHome))
	if err == nil {
		return true, nil
	}
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return false, err
}

// MergeSettingsPutBody applies only known top-level keys from a PUT body,
// then re-validates the merged document strictly.
func MergeSettingsPutBody(base GeneralSettings, body map[string]json.RawMessage, userHome string) (GeneralSettings, error) {
	baseRaw, err := json.Marshal(base)
	if err != nil {
		return GeneralSettings{}, ErrSettingsMalformed
	}
	merged, err := decodeStrictObject(baseRaw)
	if err != nil {
		return GeneralSettings{}, ErrSettingsMalformed
	}
	for _, key := range TopSettingKeys {
		if v, ok := body[key]; ok {
			merged[key] = v
		}
	}
	finalRaw, err := json.Marshal(merged)
	if err != nil {
		return GeneralSettings{}, ErrSettingsMalformed
	}
	out, err := ParseSettings(finalRaw, userHome)
	if err != nil {
		return GeneralSettings{}, ErrSettingsMalformed
	}
	return out, nil
}

// WriteSettingsFileAtomic writes 2-space pretty JSON + a trailing newline via
// a unique sibling temp file and os.Rename.
func WriteSettingsFileAtomic(jaxosHome string, data GeneralSettings) error {
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		return err
	}
	payload, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return err
	}
	payload = append(payload, '\n')
	suffix := make([]byte, 6)
	if _, err := rand.Read(suffix); err != nil {
		return err
	}
	path := settingsPath(jaxosHome)
	tmp := path + "." + hex.EncodeToString(suffix) + ".tmp"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	cleanup := func() {
		_ = f.Close()
		_ = os.Remove(tmp)
	}
	if _, err := f.Write(payload); err != nil {
		cleanup()
		return err
	}
	if err := f.Sync(); err != nil {
		cleanup()
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}
