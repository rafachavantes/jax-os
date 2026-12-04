package agentsettings

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestDecodeAgentSettingsStrict(t *testing.T) {
	valid := `{"schema_version":1,"revision":"0123456789abcdef0123456789abcdef","reviewers":{"claude":{"model":"sonnet","effort":"xhigh"},"codex":{"model":"gpt-5.6-luna","effort":"xhigh"}},"builders":{"default":{"connection":"c","model":"m","effort":null,"credential":{"kind":"native"},"routing":null},"fallback":{"connection":"c","model":"m","effort":null,"credential":{"kind":"native"},"routing":null}},"source_revisions":{"opencode.json":"absent","opencode.jsonc":"absent"}}`
	if _, err := DecodeAgentSettings([]byte(valid)); err != nil {
		t.Fatalf("valid settings refused: %v", err)
	}
	cases := []string{
		strings.Replace(valid, `"schema_version":1`, `"schema_version":2`, 1),
		strings.Replace(valid, `"revision":"0123456789abcdef0123456789abcdef"`, `"revision":"nope"`, 1),
		strings.Replace(valid, `"effort":"xhigh"`, `"effort":"bogus"`, 1),
		strings.Replace(valid, `"routing":null`, `"routing":{"sort":"price","allow_fallbacks":true,"only":["a"],"ignore":["a"]}`, 1),
		`{"schema_version":1,"schema_version":1}`,
	}
	for _, raw := range cases {
		if _, err := DecodeAgentSettings([]byte(raw)); err == nil {
			t.Fatalf("expected refusal for %s", raw)
		}
	}
}

func TestValidateBaseURLBlocksSSRF(t *testing.T) {
	allowed := []string{"https://api.example.com/v1", "https://openrouter.ai/api"}
	for _, url := range allowed {
		if !ValidateBaseURL(url) {
			t.Fatalf("expected allowed: %s", url)
		}
	}
	blocked := []string{
		"http://api.example.com", "https://localhost/v1", "https://foo.localhost",
		"https://metadata.google.internal", "https://127.0.0.1", "https://10.0.0.1",
		"https://192.168.1.1", "https://169.254.169.254", "https://[::1]",
		"https://user:pass@example.com", "https://example.com/?q=1", "https://example.com/#x",
	}
	for _, url := range blocked {
		if ValidateBaseURL(url) {
			t.Fatalf("expected blocked: %s", url)
		}
	}
}

func TestValidateModelInputCrossField(t *testing.T) {
	valid := map[string]any{"id": "m", "reasoning": true, "tool_call": true, "effort_template": "reasoning", "limit": map[string]any{"context": 10, "output": 2}, "efforts": []any{"low"}}
	if !ValidateModelInput(valid) {
		t.Fatal("valid model refused")
	}
	bad := []map[string]any{
		{"id": "jaxflow-builder-default"},
		{"id": "m", "context": 1, "limit": map[string]any{"context": 1, "output": 1}},
		{"id": "m", "reasoning": false, "effort_template": "reasoning", "tool_call": true, "limit": map[string]any{"context": 1, "output": 1}, "efforts": []any{"low"}},
		{"id": "m", "effort_template": "none", "reasoning": true, "tool_call": true, "limit": map[string]any{"context": 1, "output": 1}},
	}
	for _, model := range bad {
		if ValidateModelInput(model) {
			t.Fatalf("expected refusal: %#v", model)
		}
	}
}

func TestParseEditorRevisionStrict(t *testing.T) {
	body := func(s string) any {
		var value any
		if err := json.Unmarshal([]byte(s), &value); err != nil {
			t.Fatal(err)
		}
		return value
	}
	valid := body(`{"settings":"absent","sources":{"opencode.json":"absent","opencode.jsonc":"absent"}}`)
	if _, ok := ParseEditorRevision(valid); !ok {
		t.Fatal("valid revision refused")
	}
	for _, raw := range []string{
		`{"settings":"nope","sources":{"opencode.json":"absent","opencode.jsonc":"absent"}}`,
		`{"settings":"absent","sources":{"opencode.json":"absent"}}`,
		`{"settings":"absent","sources":{"opencode.json":"abc","opencode.jsonc":"absent"}}`,
	} {
		if _, ok := ParseEditorRevision(body(raw)); ok {
			t.Fatalf("expected refusal: %s", raw)
		}
	}
}

func TestValidateBaseURLRejectsAmbiguousNumericHosts(t *testing.T) {
	rejected := []string{
		"https://127.1",
		"https://2130706433",
		"https://0x7f000001",
		"https://0177.0.0.1",
		"https://[::ffff:127.0.0.1]",
		"https://10.1",
		"https://0x7f.0.0.1",
	}
	for _, raw := range rejected {
		if ValidateBaseURL(raw) {
			t.Fatalf("%s should be rejected", raw)
		}
	}
	for _, raw := range []string{"https://8.8.8.8/v1", "https://provider.example/v1"} {
		if !ValidateBaseURL(raw) {
			t.Fatalf("%s should be accepted", raw)
		}
	}
}
