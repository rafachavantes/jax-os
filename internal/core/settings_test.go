package core

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeSettings(t *testing.T, home, content string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(home, "settings.json"), []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestReadGeneralSettingsMissing(t *testing.T) {
	got, err := ReadGeneralSettings(t.TempDir(), "/home/u")
	if err != nil {
		t.Fatal(err)
	}
	want := DefaultSettings("/home/u")
	if got.OwnerName != want.OwnerName || got.Locale != "en-US" ||
		got.ReposRoot != filepath.Join("/home/u", "repos") || got.VaultPath != nil {
		t.Fatalf("defaults mismatch: %+v", got)
	}
	if got.MonitoredUnits.User == nil || got.MonitoredUnits.System == nil {
		t.Fatal("default arrays must be non-nil")
	}
}

func TestReadGeneralSettingsPartialMergesDefaults(t *testing.T) {
	home := t.TempDir()
	writeSettings(t, home, `{"ownerName":"Ada"}`)
	got, err := ReadGeneralSettings(home, "/home/u")
	if err != nil {
		t.Fatal(err)
	}
	if got.OwnerName != "Ada" || got.Locale != "en-US" || got.ReposRoot != "/home/u/repos" {
		t.Fatalf("got %+v", got)
	}
	if got.VaultPath != nil {
		t.Fatal("vaultPath must default to nil")
	}
	if got.Integrations.Agents != (AgentIntegrations{}) {
		t.Fatalf("agents must default off: %+v", got.Integrations.Agents)
	}
}

func TestParseSettingsMalformed(t *testing.T) {
	cases := map[string]string{
		"non-object":           `[1,2]`,
		"invalid json":         `{`,
		"unknown root":         `{"nope":1}`,
		"unknown nested units": `{"monitoredUnits":{"nope":1}}`,
		"unknown integration":  `{"integrations":{"nope":true}}`,
		"unknown agent":        `{"integrations":{"agents":{"nope":true}}}`,
		"unknown legacy":       `{"integrations":{"subscriptions":{"nope":true}}}`,
		"bad locale":           `{"locale":"fr-FR"}`,
		"bad bool type":        `{"integrations":{"linear":"true"}}`,
		"bad string":           `{"ownerName":5}`,
		"bad units element":    `{"monitoredUnits":{"user":[123]}}`,
		"bad vault type":       `{"vaultPath":5}`,
		"dup root key":         `{"ownerName":"a","ownerName":"b"}`,
	}
	for name, raw := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := ParseSettings([]byte(raw), "/home/u")
			if !errors.Is(err, ErrSettingsMalformed) {
				t.Fatalf("got %v", err)
			}
		})
	}
}

func TestReadGeneralSettingsDirectoryIsUnreadable(t *testing.T) {
	home := t.TempDir()
	if err := os.Mkdir(filepath.Join(home, "settings.json"), 0o700); err != nil {
		t.Fatal(err)
	}
	_, err := ReadGeneralSettings(home, "/home/u")
	if !errors.Is(err, ErrSettingsUnreadable) {
		t.Fatalf("got %v", err)
	}
}

func TestLegacySubscriptionsMapToAgents(t *testing.T) {
	got, err := ParseSettings([]byte(`{"integrations":{"subscriptions":{"claude":true,"codex":false,"opencodeGo":true}}}`), "/h")
	if err != nil {
		t.Fatal(err)
	}
	want := AgentIntegrations{Claude: true, Codex: false, Opencode: true, Agy: false}
	if got.Integrations.Agents != want {
		t.Fatalf("got %+v", got.Integrations.Agents)
	}
}

func TestHermesTokensAcceptedOnReadDroppedOnWrite(t *testing.T) {
	home := t.TempDir()
	writeSettings(t, home, `{"integrations":{"hermesTokens":{"x":1},"agents":{"claude":true}}}`)
	got, err := ReadGeneralSettings(home, "/h")
	if err != nil {
		t.Fatal(err)
	}
	if !got.Integrations.Agents.Claude {
		t.Fatal("agents must parse")
	}
	if err := WriteSettingsFileAtomic(home, got); err != nil {
		t.Fatal(err)
	}
	out, err := os.ReadFile(filepath.Join(home, "settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(out), "hermesTokens") || strings.Contains(string(out), "subscriptions") {
		t.Fatalf("legacy keys must not be written: %s", out)
	}
}

func TestAgentsPresentWinsOverSubscriptions(t *testing.T) {
	got, err := ParseSettings([]byte(`{"integrations":{"agents":{"codex":true},"subscriptions":"junk"}}`), "/h")
	if err != nil {
		t.Fatal(err)
	}
	if !got.Integrations.Agents.Codex {
		t.Fatal("agents must be parsed")
	}
	if _, err := ParseSettings([]byte(`{"integrations":{"agents":{"claude":"yes"},"subscriptions":{"claude":true}}}`), "/h"); !errors.Is(err, ErrSettingsMalformed) {
		t.Fatalf("agents must be strict, got %v", err)
	}
}

func TestSubscriptionsIndependentFromAgents(t *testing.T) {
	raw := `{"integrations":{"agents":{"claude":true,"codex":false},"subscriptions":{"claude":false,"codex":true,"opencodeGo":false,"agy":true}}}`
	got, err := ParseSettings([]byte(raw), "/h")
	if err != nil {
		t.Fatal(err)
	}
	if !got.Integrations.Agents.Claude || got.Integrations.Agents.Codex {
		t.Fatalf("agents = %+v", got.Integrations.Agents)
	}
	want := SubscriptionIntegrations{Claude: false, Codex: true, OpencodeGo: false, Agy: true}
	if got.Integrations.Subscriptions == nil || *got.Integrations.Subscriptions != want {
		t.Fatalf("subscriptions = %+v", got.Integrations.Subscriptions)
	}
	if eff := got.Integrations.EffectiveSubscriptions(); eff != want {
		t.Fatalf("effective = %+v", eff)
	}

	home := t.TempDir()
	if err := WriteSettingsFileAtomic(home, got); err != nil {
		t.Fatal(err)
	}
	round, err := ReadGeneralSettings(home, "/h")
	if err != nil {
		t.Fatal(err)
	}
	if round.Integrations.Subscriptions == nil || *round.Integrations.Subscriptions != want {
		t.Fatalf("round-trip subscriptions = %+v", round.Integrations.Subscriptions)
	}
}

func TestEffectiveSubscriptionsFallsBackToAgents(t *testing.T) {
	got, err := ParseSettings([]byte(`{"integrations":{"agents":{"claude":true,"codex":true,"opencode":true,"agy":false}}}`), "/h")
	if err != nil {
		t.Fatal(err)
	}
	if got.Integrations.Subscriptions != nil {
		t.Fatal("subscriptions must stay nil")
	}
	want := SubscriptionIntegrations{Claude: true, Codex: true, OpencodeGo: true, Agy: false}
	if eff := got.Integrations.EffectiveSubscriptions(); eff != want {
		t.Fatalf("effective = %+v", eff)
	}
}

func TestSubscriptionsObjectStrictWithAgents(t *testing.T) {
	cases := map[string]string{
		"unknown key": `{"integrations":{"agents":{"claude":true},"subscriptions":{"nope":true}}}`,
		"non-bool":    `{"integrations":{"agents":{"claude":true},"subscriptions":{"claude":"false"}}}`,
		"null member": `{"integrations":{"agents":{"claude":true},"subscriptions":{"claude":null}}}`,
		"duplicate":   `{"integrations":{"agents":{"claude":true},"subscriptions":{"claude":true,"claude":false}}}`,
		"bad json":    `{"integrations":{"agents":{"claude":true},"subscriptions":{"claude":}}}`,
		"bad agy":     `{"integrations":{"agents":{"claude":true},"subscriptions":{"agy":1}}}`,
	}
	for name, raw := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := ParseSettings([]byte(raw), "/h"); !errors.Is(err, ErrSettingsMalformed) {
				t.Fatalf("got %v", err)
			}
		})
	}
	// A non-object legacy value stays ignored even with agents present.
	got, err := ParseSettings([]byte(`{"integrations":{"agents":{"claude":true},"subscriptions":"junk"}}`), "/h")
	if err != nil || got.Integrations.Subscriptions != nil || !got.Integrations.Agents.Claude {
		t.Fatalf("legacy value must be ignored: %+v %v", got.Integrations, err)
	}
}

func TestMergeSettingsPutBody(t *testing.T) {
	base := DefaultSettings("/h")
	base.OwnerName = "Ada"
	body := map[string]json.RawMessage{
		"ownerName":    json.RawMessage(`"Grace"`),
		"hax":          json.RawMessage(`1`),
		"integrations": json.RawMessage(`{"agents":{"claude":true}}`),
	}
	got, err := MergeSettingsPutBody(base, body, "/h")
	if err != nil {
		t.Fatal(err)
	}
	if got.OwnerName != "Grace" {
		t.Fatalf("ownerName = %q", got.OwnerName)
	}
	if !got.Integrations.Agents.Claude || got.Integrations.Agents.Codex {
		t.Fatalf("agents = %+v", got.Integrations.Agents)
	}
	if _, err := MergeSettingsPutBody(base, map[string]json.RawMessage{
		"monitoredUnits": json.RawMessage(`{"user":[1]}`),
	}, "/h"); !errors.Is(err, ErrSettingsMalformed) {
		t.Fatalf("nested body must be validated, got %v", err)
	}
}

func TestWriteSettingsFileAtomic(t *testing.T) {
	home := t.TempDir()
	data := DefaultSettings("/h")
	data.OwnerName = "Ada"
	if err := WriteSettingsFileAtomic(home, data); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(home, "settings.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	text := string(raw)
	if !strings.HasPrefix(text, "{\n  \"ownerName\": \"Ada\",\n") || !strings.HasSuffix(text, "\n") {
		t.Fatalf("unexpected formatting: %q", text)
	}
	var parsed GeneralSettings
	if err := json.Unmarshal(raw, &parsed); err != nil {
		t.Fatal(err)
	}
	leftovers, err := filepath.Glob(filepath.Join(home, "*.tmp"))
	if err != nil {
		t.Fatal(err)
	}
	if len(leftovers) != 0 {
		t.Fatalf("leftover tmp files: %v", leftovers)
	}
}

func TestSettingsFileExistsStat(t *testing.T) {
	home := t.TempDir()
	if exists, err := SettingsFileExistsStat(home); exists || err != nil {
		t.Fatalf("got (%v,%v)", exists, err)
	}
	writeSettings(t, home, `{}`)
	if exists, err := SettingsFileExistsStat(home); !exists || err != nil {
		t.Fatalf("got (%v,%v)", exists, err)
	}
}
