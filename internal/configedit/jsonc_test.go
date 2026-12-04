package configedit

import (
	"strings"
	"testing"
)

func TestJSONCMalformed(t *testing.T) {
	cases := []struct {
		name  string
		src   string
		jsonc bool
	}{
		{"comment rejected in strict", "{\n // hi\n \"a\": 1\n}", false},
		{"trailing comma rejected in strict", "{\"a\":1,}", false},
		{"duplicate nested key", "{\"a\":{\"b\":1,\"b\":2}}", true},
		{"non-object root", "[1,2]", true},
		{"invalid utf8", string([]byte{'{', '"', 'a', '"', ':', 0xff, '}'}), true},
	}
	for _, tc := range cases {
		if _, err := ParseJSONObject(tc.src, tc.jsonc); err == nil {
			t.Fatalf("%s: expected refusal", tc.name)
		}
	}
	if _, err := ParseJSONObject(`{"a": 1, // ok
"b": 2,}`, true); err != nil {
		t.Fatalf("jsonc should accept comments and trailing comma: %v", err)
	}
}

func TestApplyJSONEditsPreservesCommentsAndEOL(t *testing.T) {
	src := "{\r\n  // keep me\r\n  \"provider\": {\r\n    \"x\": {\r\n      \"npm\": \"old\" // trailing\r\n    }\r\n  }\r\n}\r\n"
	text, value, err := ApplyJSONEdits(src, []JSONEdit{
		{Path: []string{"provider", "x", "npm"}, Value: "new"},
		{Path: []string{"provider", "x", "models", "m"}, Value: Object{{Key: "id", Value: "m"}}},
	}, true)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, "// keep me") || !strings.Contains(text, "// trailing") {
		t.Fatalf("comments lost: %q", text)
	}
	if !strings.Contains(text, "\r\n") {
		t.Fatalf("CRLF not preserved: %q", text)
	}
	if value["provider"].(map[string]any)["x"].(map[string]any)["npm"] != "new" {
		t.Fatalf("edit not applied: %#v", value)
	}
	reparsed, err := ParseJSONObject(text, true)
	if err != nil {
		t.Fatal(err)
	}
	models := reparsed["provider"].(map[string]any)["x"].(map[string]any)["models"].(map[string]any)
	if models["m"].(map[string]any)["id"] != "m" {
		t.Fatalf("nested insert not applied: %#v", models)
	}
}

func TestApplyJSONEditsRemoveLastAndMiddle(t *testing.T) {
	src := "{\n  \"a\": 1,\n  \"b\": 2,\n  \"c\": 3\n}\n"
	text, value, err := ApplyJSONEdits(src, []JSONEdit{
		{Path: []string{"b"}, Remove: true},
		{Path: []string{"c"}, Remove: true},
	}, false)
	if err != nil {
		t.Fatal(err)
	}
	if text != "{\n  \"a\": 1\n}\n" {
		t.Fatalf("unexpected removal text: %q", text)
	}
	if _, ok := value["b"]; ok {
		t.Fatalf("b still present")
	}
}

func TestApplyJSONEditsCreatesPathInEmptyObject(t *testing.T) {
	text, value, err := ApplyJSONEdits("{}", []JSONEdit{{Path: []string{"permission", "skill", "x"}, Value: "deny"}}, true)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, "\"permission\"") {
		t.Fatalf("missing permission: %q", text)
	}
	perm := value["permission"].(map[string]any)
	if perm["skill"].(map[string]any)["x"] != "deny" {
		t.Fatalf("unexpected value: %#v", value)
	}
}

func TestApplyJSONEditsRemoveSoleMemberWithTrailingComma(t *testing.T) {
	text, value, err := ApplyJSONEdits(`{"a":1,}`, []JSONEdit{{Path: []string{"a"}, Remove: true}}, true)
	if err != nil {
		t.Fatal(err)
	}
	if text != "{}" {
		t.Fatalf("unexpected text: %q", text)
	}
	if len(value) != 0 {
		t.Fatalf("unexpected value: %#v", value)
	}
}

func TestApplyJSONEditsRemoveMemberWithCommentBeforeComma(t *testing.T) {
	cases := []string{
		`{"a": 1 /* trailing */, "b": 2}`,
		"{\"a\": 1 // trailing\n, \"b\": 2}",
	}
	for _, src := range cases {
		text, value, err := ApplyJSONEdits(src, []JSONEdit{{Path: []string{"a"}, Remove: true}}, true)
		if err != nil {
			t.Fatalf("%q: %v", src, err)
		}
		if text != `{"b": 2}` {
			t.Fatalf("%q: unexpected text %q", src, text)
		}
		if _, ok := value["a"]; ok {
			t.Fatalf("%q: a still present", src)
		}
	}
}

func TestApplyJSONEditsRemoveFirstMiddleLast(t *testing.T) {
	src := "{\n  \"a\": 1,\n  \"b\": 2,\n  \"c\": 3\n}\n"
	text, _, err := ApplyJSONEdits(src, []JSONEdit{{Path: []string{"a"}, Remove: true}}, false)
	if err != nil {
		t.Fatal(err)
	}
	text, _, err = ApplyJSONEdits(text, []JSONEdit{{Path: []string{"b"}, Remove: true}}, false)
	if err != nil {
		t.Fatal(err)
	}
	value, err := ParseJSONObject(text, false)
	if err != nil {
		t.Fatalf("invalid result %q: %v", text, err)
	}
	if _, exists := value["a"]; exists {
		t.Fatalf("a still present: %q", text)
	}
	if _, exists := value["b"]; exists {
		t.Fatalf("b still present: %q", text)
	}
	if value["c"].(int64) != 3 {
		t.Fatalf("c lost: %q", text)
	}
}
