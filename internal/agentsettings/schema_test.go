package agentsettings

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

func TestDecodeAgentSettingsStrict(t *testing.T) {
	valid := `{"schema_version":1,"revision":"0123456789abcdef0123456789abcdef","reviewers":{"claude":{"model":"sonnet","effort":"xhigh"},"codex":{"model":"gpt-5.6-luna","effort":"xhigh"}},"builders":{"default":{"connection":"c","model":"m","effort":null,"credential":{"kind":"native"},"routing":null},"fallback":{"connection":"c","model":"m","effort":null,"credential":{"kind":"native"},"routing":null}},"source_revisions":{"opencode.json":"absent","opencode.jsonc":"absent"}}`
	if _, err := DecodeAgentSettings([]byte(valid)); err != nil {
		t.Fatalf("valid settings refused: %v", err)
	}
	cases := []string{
		strings.Replace(valid, `"schema_version":1`, `"schema_version":3`, 1),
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

func TestDecodeAgentSettingsValidationCorpus(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "workflow", "fixtures", "agent-settings-validation.json"))
	if err != nil {
		t.Fatal(err)
	}
	var corpus struct {
		Cases []struct {
			Name        string  `json:"name"`
			Expect      *string `json:"expect"`
			Kind        string  `json:"kind"`
			Path        string  `json:"path"`
			Text        string  `json:"text"`
			Hex         string  `json:"hex"`
			Byte        byte    `json:"byte"`
			Count       int     `json:"count"`
			SuffixHex   string  `json:"suffix_hex"`
			SuffixCount int     `json:"suffix_count"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &corpus); err != nil {
		t.Fatal(err)
	}
	for _, c := range corpus.Cases {
		t.Run(c.Name, func(t *testing.T) {
			var input []byte
			switch c.Kind {
			case "file":
				data, err := os.ReadFile(filepath.Join("..", "..", "workflow", "fixtures", c.Path))
				if err != nil {
					t.Fatal(err)
				}
				input = data
			case "utf8":
				input = []byte(c.Text)
			case "hex":
				data, err := hex.DecodeString(c.Hex)
				if err != nil {
					t.Fatal(err)
				}
				input = data
			case "fill":
				input = bytes.Repeat([]byte{c.Byte}, c.Count)
			case "repeat":
				unit, err := hex.DecodeString(c.Hex)
				if err != nil {
					t.Fatal(err)
				}
				suffix, err := hex.DecodeString(c.SuffixHex)
				if err != nil {
					t.Fatal(err)
				}
				input = append(bytes.Repeat(unit, c.Count), bytes.Repeat(suffix, c.SuffixCount)...)
			default:
				t.Fatalf("unknown corpus kind %q", c.Kind)
			}
			settings, err := DecodeAgentSettings(input)
			if c.Expect == nil {
				if err != nil {
					t.Fatalf("expected valid decode, got %v", err)
				}
				if settings.SchemaVersion == 1 {
					if settings.Reviewers.Agy != (ReviewerSpec{Model: "gemini-4-neon", Effort: "high"}) {
						t.Fatalf("v1 agy not normalized: %#v", settings.Reviewers.Agy)
					}
					wantRouting := ReviewerRouting{Claude: "codex", Codex: "claude", Agy: "codex"}
					if settings.ReviewerRouting != wantRouting {
						t.Fatalf("v1 routing not normalized: %#v", settings.ReviewerRouting)
					}
					if settings.Builders == nil {
						t.Fatal("v1 builders must be non-nil")
					}
				}
				if c.Name == "valid-v2-null-builders" && settings.Builders != nil {
					t.Fatalf("expected null builders, got %#v", settings.Builders)
				}
				if c.Name == "valid-v2-file" && settings.Builders == nil {
					t.Fatal("expected builders from v2 fixture")
				}
				return
			}
			if err == nil {
				t.Fatalf("expected refusal %q, got success", *c.Expect)
			}
			code, _ := configedit.CodeOf(err)
			if code != *c.Expect {
				t.Fatalf("code = %q, want %q (%v)", code, *c.Expect, err)
			}
		})
	}
}

func TestBootstrapDraftMatchesModelDefaultsFixture(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "workflow", "fixtures", "model-defaults-v2.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fixture struct {
		Reviewers       Reviewers       `json:"reviewers"`
		ReviewerRouting ReviewerRouting `json:"reviewer_routing"`
	}
	if err := json.Unmarshal(raw, &fixture); err != nil {
		t.Fatal(err)
	}
	draft := BootstrapDraft()
	if !reflect.DeepEqual(draft.Reviewers, fixture.Reviewers) {
		t.Fatalf("reviewers mismatch: got %#v want %#v", draft.Reviewers, fixture.Reviewers)
	}
	if !reflect.DeepEqual(draft.ReviewerRouting, fixture.ReviewerRouting) {
		t.Fatalf("routing mismatch: got %#v want %#v", draft.ReviewerRouting, fixture.ReviewerRouting)
	}
	for name, profile := range map[string]BuilderProfile{"default": draft.Builders.Default, "fallback": draft.Builders.Fallback} {
		if profile.Connection != "" || profile.Model != "" || profile.Effort != nil ||
			profile.Credential.Kind != "native" || profile.Routing != nil {
			t.Fatalf("bootstrap builder %s not empty: %#v", name, profile)
		}
	}
}

func TestDefaultReviewerRoutingMatrix(t *testing.T) {
	cases := []struct {
		claude, codex, agy bool
		want               ReviewerRouting
	}{
		{false, false, false, ReviewerRouting{Claude: "codex", Codex: "claude", Agy: "codex"}},
		{true, false, false, ReviewerRouting{Claude: "claude", Codex: "claude", Agy: "claude"}},
		{false, true, false, ReviewerRouting{Claude: "codex", Codex: "codex", Agy: "codex"}},
		{true, true, false, ReviewerRouting{Claude: "codex", Codex: "claude", Agy: "codex"}},
		{false, false, true, ReviewerRouting{Claude: "agy", Codex: "agy", Agy: "agy"}},
		{true, false, true, ReviewerRouting{Claude: "agy", Codex: "claude", Agy: "claude"}},
		{false, true, true, ReviewerRouting{Claude: "codex", Codex: "agy", Agy: "codex"}},
		{true, true, true, ReviewerRouting{Claude: "codex", Codex: "claude", Agy: "codex"}},
	}
	for _, c := range cases {
		got := DefaultReviewerRouting(core.AgentIntegrations{Claude: c.claude, Codex: c.codex, Agy: c.agy})
		if got != c.want {
			t.Fatalf("agents(claude=%v codex=%v agy=%v): got %#v want %#v", c.claude, c.codex, c.agy, got, c.want)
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
