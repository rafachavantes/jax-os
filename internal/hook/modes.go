package hook

import (
	"encoding/json"
	"regexp"
	"strconv"
	"strings"
	"sync"
)

var uuidRe = sync.OnceValue(func() *regexp.Regexp {
	return regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)
})

const (
	toolNameMax  = 64
	agentIDMax   = 128
	agentTypeMax = 64
)

var allModes = map[string]struct{}{
	"claude-pretool": {}, "claude-posttool": {}, "claude-notification": {},
	"claude-stop": {}, "claude-userprompt": {}, "claude-callback": {},
	"claude-toolused": {}, "claude-subagentstart": {}, "claude-subagentstop": {},
	"codex-stop": {}, "codex-permission": {}, "codex-userprompt": {},
	"codex-toolused": {}, "codex-subagentstart": {}, "codex-subagentstop": {},
	"agy-pretool": {}, "agy-posttool": {}, "agy-stop": {},
	"agy-userprompt": {}, "agy-toolused": {},
}

var codexModes = map[string]struct{}{
	"codex-stop": {}, "codex-permission": {}, "codex-userprompt": {},
	"codex-toolused": {}, "codex-subagentstart": {}, "codex-subagentstop": {},
}

var agyModes = map[string]struct{}{
	"agy-pretool": {}, "agy-posttool": {}, "agy-stop": {},
	"agy-userprompt": {}, "agy-toolused": {},
}

var toolusedModes = map[string]struct{}{
	"claude-toolused": {}, "codex-toolused": {}, "agy-toolused": {},
}

func isMode(mode string) bool {
	_, ok := allModes[mode]
	return ok
}

func isCodexMode(mode string) bool {
	_, ok := codexModes[mode]
	return ok
}

func isAgyMode(mode string) bool {
	_, ok := agyModes[mode]
	return ok
}

func isToolused(mode string) bool {
	_, ok := toolusedModes[mode]
	return ok
}

func roleFor(session string) string {
	if strings.HasSuffix(session, "-lead") {
		return "lead"
	}
	return "adhoc"
}

// eventFromInput translates one hook mode's stdin payload into the hub event
// shape. A nil result means the payload does not describe an event.
func eventFromInput(mode, project, pane, session string, payload map[string]any, run Runner) map[string]any {
	base := map[string]any{"project": project, "role": roleFor(session)}
	if pane != "" {
		base["pane"] = pane
	}
	if harness, ok := payload["session_id"].(string); ok && len(harness) > 0 && len(harness) <= 128 {
		base["harness_session"] = harness
	}
	if isAgyMode(mode) {
		if conversation, ok := payload["conversationId"].(string); ok && uuidRe().MatchString(conversation) {
			base["harness_session"] = conversation
		}
		toolCall := objectField(payload, "toolCall")
		toolUseID := stringField(toolCall, "id")
		toolName := stringField(toolCall, "name")
		switch mode {
		case "agy-pretool":
			if toolName != "ask_question" || toolUseID == "" {
				return nil
			}
			questions, ok := agyQuestions(toolCall["args"])
			if !ok {
				return nil
			}
			return withFields(base, map[string]any{
				"type": "question", "source": "deterministic", "emitter": "agy-pretool",
				"payload": map[string]any{"tool_use_id": toolUseID, "questions": questions},
			})
		case "agy-posttool":
			if toolName != "ask_question" || toolUseID == "" {
				return nil
			}
			return withFields(base, map[string]any{
				"type": "question-resolved", "source": "deterministic", "emitter": "agy-posttool",
				"payload": map[string]any{"tool_use_id": toolUseID},
			})
		case "agy-toolused":
			if toolName == "ask_question" || toolName == "" {
				return nil
			}
			return withFields(base, map[string]any{
				"type": "tool-used", "source": "deterministic", "emitter": "agy-toolused",
				"payload": map[string]any{"tool": truncateRunes(toolName, toolNameMax)},
			})
		case "agy-userprompt":
			return withFields(base, map[string]any{
				"type": "turn-started", "source": "deterministic", "emitter": "agy-userprompt",
				"payload": map[string]any{},
			})
		case "agy-stop":
			text, _ := agyLastAssistantText(stringField(payload, "transcriptPath"), "", 0)
			stopInput := copyMap(payload)
			stopInput["last_assistant_message"] = text
			eventPayload, source := stopPayload(mode, stopInput, run)
			return withFields(base, map[string]any{
				"type": "turn-stopped", "source": source, "emitter": "agy-stop",
				"payload": eventPayload,
			})
		}
		return nil
	}
	switch mode {
	case "claude-pretool":
		if stringField(payload, "tool_name") != "AskUserQuestion" {
			return nil
		}
		toolUseID := stringField(payload, "tool_use_id")
		toolInput := objectField(payload, "tool_input")
		questions, ok := toolInput["questions"].([]any)
		if toolUseID == "" || !ok {
			return nil
		}
		return withFields(base, map[string]any{
			"type": "question", "source": "deterministic", "emitter": "claude-pretool",
			"payload": map[string]any{"tool_use_id": toolUseID, "questions": questions},
		})
	case "claude-posttool":
		if stringField(payload, "tool_name") != "AskUserQuestion" {
			return nil
		}
		toolUseID := stringField(payload, "tool_use_id")
		if toolUseID == "" {
			return nil
		}
		return withFields(base, map[string]any{
			"type": "question-resolved", "source": "deterministic", "emitter": "claude-posttool",
			"payload": map[string]any{"tool_use_id": toolUseID},
		})
	case "claude-notification":
		if stringField(payload, "notification_type") != "agent_needs_input" {
			return nil
		}
		return withFields(base, map[string]any{
			"type": "attention-needed", "source": "behavioral", "emitter": "claude-notification",
			"payload": map[string]any{"reason": "agent_needs_input"},
		})
	case "claude-stop":
		eventPayload, source := stopPayload(mode, payload, run)
		return withFields(base, map[string]any{
			"type": "turn-stopped", "source": source, "emitter": "claude-stop",
			"payload": eventPayload,
		})
	case "codex-stop":
		eventPayload, source := stopPayload(mode, payload, run)
		return withFields(base, map[string]any{
			"type": "turn-stopped", "source": source, "emitter": "codex-stop",
			"payload": eventPayload,
		})
	case "codex-permission":
		return withFields(base, map[string]any{
			"type": "attention-needed", "source": "deterministic", "emitter": "codex-permission",
			"payload": map[string]any{"reason": "permission_request"},
		})
	case "claude-userprompt", "codex-userprompt":
		return withFields(base, map[string]any{
			"type": "turn-started", "source": "deterministic", "emitter": mode,
			"payload": map[string]any{},
		})
	}
	if isToolused(mode) {
		tool := stringField(payload, "tool_name")
		if tool == "" {
			return nil
		}
		return withFields(base, map[string]any{
			"type": "tool-used", "source": "deterministic", "emitter": mode,
			"payload": map[string]any{"tool": truncateRunes(tool, toolNameMax)},
		})
	}
	switch mode {
	case "claude-subagentstart", "codex-subagentstart":
		agentID := stringField(payload, "agent_id")
		agentType := stringField(payload, "agent_type")
		if agentID == "" || agentType == "" {
			return nil
		}
		return withFields(base, map[string]any{
			"type": "subagent-started", "source": "deterministic", "emitter": mode,
			"payload": map[string]any{
				"agent_id":   truncateRunes(agentID, agentIDMax),
				"agent_type": truncateRunes(agentType, agentTypeMax),
			},
		})
	case "claude-subagentstop", "codex-subagentstop":
		agentID := stringField(payload, "agent_id")
		if agentID == "" {
			return nil
		}
		return withFields(base, map[string]any{
			"type": "subagent-stopped", "source": "deterministic", "emitter": mode,
			"payload": map[string]any{"agent_id": truncateRunes(agentID, agentIDMax)},
		})
	}
	return nil
}

func withFields(base, extra map[string]any) map[string]any {
	out := make(map[string]any, len(base)+len(extra))
	for k, v := range base {
		out[k] = v
	}
	for k, v := range extra {
		out[k] = v
	}
	return out
}

func copyMap(in map[string]any) map[string]any {
	out := make(map[string]any, len(in)+1)
	for k, v := range in {
		out[k] = v
	}
	return out
}

func agyQuestions(raw any) ([]any, bool) {
	args, ok := raw.(map[string]any)
	if !ok {
		return nil, false
	}
	list, ok := args["questions"].([]any)
	if !ok || len(list) == 0 {
		return nil, false
	}
	out := make([]any, 0, len(list))
	for _, item := range list {
		question, ok := item.(map[string]any)
		if !ok {
			return nil, false
		}
		text, ok := question["question"].(string)
		if !ok || text == "" {
			return nil, false
		}
		options, ok := question["options"].([]any)
		if !ok || len(options) == 0 {
			return nil, false
		}
		mapped := make([]any, 0, len(options))
		for _, option := range options {
			switch value := option.(type) {
			case string:
				if value == "" {
					return nil, false
				}
				mapped = append(mapped, map[string]any{"label": value})
			case map[string]any:
				label, ok := value["label"].(string)
				if !ok || label == "" {
					return nil, false
				}
				entry := map[string]any{"label": label}
				if description, ok := value["description"].(string); ok && description != "" {
					entry["description"] = description
				}
				mapped = append(mapped, entry)
			default:
				return nil, false
			}
		}
		entry := map[string]any{"question": text, "options": mapped}
		if multi, ok := question["is_multi_select"].(bool); ok && multi {
			entry["multiSelect"] = true
		}
		out = append(out, entry)
	}
	return out, true
}

func stringField(m map[string]any, key string) string {
	value, _ := m[key].(string)
	return value
}

func objectField(m map[string]any, key string) map[string]any {
	value, _ := m[key].(map[string]any)
	if value == nil {
		return map[string]any{}
	}
	return value
}

func asInt(value any) (int, bool) {
	switch number := value.(type) {
	case int:
		return number, true
	case int64:
		return int(number), true
	case float64:
		if number == float64(int(number)) {
			return int(number), true
		}
	case json.Number:
		parsed, err := strconv.ParseInt(string(number), 10, 64)
		if err == nil {
			return int(parsed), true
		}
	}
	return 0, false
}

func asIntEqual(value any, want int) bool {
	got, ok := asInt(value)
	return ok && got == want
}

func isNumberOne(value any) bool {
	return asIntEqual(value, 1)
}

func truncateRunes(s string, limit int) string {
	runes := []rune(s)
	if len(runes) > limit {
		return string(runes[:limit])
	}
	return s
}
