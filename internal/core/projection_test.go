package core

import "testing"

func TestProjectPayloadDropsLocalOnlyKeys(t *testing.T) {
	cases := map[string][]string{
		"attention-needed": {"excerpt"},
		"question":         {"tool_use_id", "tmux_target"},
		"turn-stopped":     {"message_tail", "merge_head_sha"},
	}
	for eventType, keys := range cases {
		payload := map[string]any{"keep": "yes", "also": 1.0}
		for _, k := range keys {
			payload[k] = "secret"
		}
		got := ProjectPayload(eventType, payload)
		if got["keep"] != "yes" || got["also"] != 1.0 {
			t.Fatalf("%s kept fields lost: %v", eventType, got)
		}
		for _, k := range keys {
			if _, ok := got[k]; ok {
				t.Fatalf("%s kept %s", eventType, k)
			}
		}
		if _, ok := payload[keys[0]]; !ok {
			t.Fatalf("%s mutated input payload", eventType)
		}
	}
}

func TestProjectPayloadOtherTypesUnchanged(t *testing.T) {
	payload := map[string]any{"excerpt": "kept", "tool_use_id": "kept"}
	got := ProjectPayload("run-finished", payload)
	if got["excerpt"] != "kept" || got["tool_use_id"] != "kept" {
		t.Fatalf("got %v", got)
	}
	if ProjectPayload("question", nil) != nil {
		t.Fatal("nil payload must stay nil")
	}
}
