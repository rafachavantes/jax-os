package usage

import (
	"encoding/json"

	"github.com/rafachavantes/jax-os/internal/db"
)

// ParseCodexLine normalizes one Codex JSONL line or its turn context.
func ParseCodexLine(line, fileIdentity string, nowSec int64) (*db.NativeUsageItem, *db.NativeContext, string) {
	var rawValue any
	if json.Unmarshal([]byte(line), &rawValue) != nil {
		return nil, nil, "malformed"
	}
	raw, ok := obj(rawValue)
	if !ok {
		return nil, nil, "unsupported"
	}
	payload, ok := obj(raw["payload"])
	if !ok {
		return nil, nil, "unsupported"
	}

	if raw["type"] == "turn_context" || payload["type"] == "turn_context" {
		turnValue := payload["turn_id"]
		if turnValue == nil {
			turnValue = payload["turnId"]
		}
		rootValue := payload["root_turn_id"]
		if rootValue == nil {
			rootValue = payload["rootTurnId"]
		}
		if rootValue == nil {
			rootValue = turnValue
		}
		turnID, ok := ValidID(turnValue)
		if !ok {
			return nil, nil, "unsupported"
		}
		rootTurnID, ok := ValidID(rootValue)
		if !ok {
			return nil, nil, "unsupported"
		}
		model, ok := payload["model"].(string)
		if !ok || model == "" {
			return nil, nil, "unsupported"
		}
		return nil, &db.NativeContext{
			FileIdentity: fileIdentity, TurnID: turnID, RootTurnID: rootTurnID,
			Model: model, Cwd: ValidCwd(payload["cwd"]),
		}, ""
	}

	var usage map[string]any
	if value, present := payload["usage"]; present {
		parsed, ok := obj(value)
		if !ok {
			return nil, nil, "unsupported"
		}
		usage = parsed
	} else if payload["type"] == "token_count" {
		info, ok := obj(payload["info"])
		if !ok {
			return nil, nil, "unsupported"
		}
		last, ok := obj(info["last_token_usage"])
		if !ok {
			return nil, nil, "unsupported"
		}
		usage = last
	} else if raw["type"] == "token_usage_record" || payload["type"] == "token_usage_record" {
		return nil, nil, "unsupported"
	}
	if usage == nil {
		return nil, nil, "non-usage"
	}

	sessionID, ok := ValidID(payload["session_id"])
	if !ok {
		return nil, nil, "bad-identity"
	}
	threadID, ok := ValidID(payload["thread_id"])
	if !ok {
		return nil, nil, "bad-identity"
	}
	responseID, ok := ValidID(payload["response_id"])
	if !ok {
		return nil, nil, "bad-identity"
	}
	if !validIDOrNull(payload["turn_id"]) || !validIDOrNull(payload["root_turn_id"]) {
		return nil, nil, "bad-identity"
	}
	ts := ParseTimestamp(raw["timestamp"], nowSec)
	if ts == nil {
		return nil, nil, "bad-timestamp"
	}
	input := jsonCount(usage["input_tokens"])
	output := jsonCount(usage["output_tokens"])
	total := jsonCount(usage["total_tokens"])
	if input == nil || output == nil || total == nil {
		return nil, nil, "bad-counter"
	}
	cached := int64(0)
	if value, present := usage["cached_input_tokens"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, nil, "bad-counter"
		}
		cached = *parsed
	}
	reasoning := int64(0)
	if value, present := usage["reasoning_output_tokens"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, nil, "bad-counter"
		}
		reasoning = *parsed
	}
	cacheWrite := int64(0)
	if value, present := usage["cache_write_input_tokens"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, nil, "bad-counter"
		}
		cacheWrite = *parsed
	}
	sum, ok := safeAdd(*input, *output)
	if !ok || *total != sum || cached > *input || reasoning > *output {
		return nil, nil, "bad-constraint"
	}

	var turnID *string
	if value, ok := payload["turn_id"].(string); ok {
		turnID = &value
	}
	rootTurnID := turnID
	if value, ok := payload["root_turn_id"].(string); ok {
		rootTurnID = &value
	}
	return &db.NativeUsageItem{
		Harness: "codex", ItemID: threadID + "|" + responseID, SessionID: threadID,
		Provenance: sessionID, Agent: "Codex",
		Ts: *ts, UpdatedTs: *ts, Day: db.UtcDay(*ts),
		AllInput: *input, AllOutput: *output,
		Details: db.NativeItemDetails{
			Input: input, Output: output, CacheRead: &cached, CacheWrite: &cacheWrite, Reasoning: &reasoning,
		},
		FileIdentity: &fileIdentity, TurnID: turnID, RootTurnID: rootTurnID,
	}, nil, ""
}
