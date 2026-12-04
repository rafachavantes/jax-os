package usage

import (
	"encoding/json"

	"github.com/rafachavantes/jax-os/internal/db"
)

// ParseClaudeLine normalizes one Claude Code JSONL line.
func ParseClaudeLine(line string, child bool, nowSec int64) (*db.NativeUsageItem, string) {
	var rawValue any
	if json.Unmarshal([]byte(line), &rawValue) != nil {
		return nil, "malformed"
	}
	raw, ok := obj(rawValue)
	if !ok {
		return nil, "not-assistant"
	}
	message, ok := obj(raw["message"])
	if !ok {
		return nil, "not-assistant"
	}
	if value, present := raw["type"]; present && value != "assistant" {
		return nil, "not-assistant"
	}
	if value, present := message["role"]; present && value != "assistant" {
		return nil, "not-assistant"
	}
	messageID, ok := ValidID(message["id"])
	if !ok {
		return nil, "bad-identity"
	}
	sessionValue := raw["sessionId"]
	if sessionValue == nil {
		sessionValue = raw["session_id"]
	}
	sessionID, ok := ValidID(sessionValue)
	if !ok {
		return nil, "bad-identity"
	}

	var childID *string
	if child {
		agentValue := raw["agentId"]
		if agentValue == nil {
			agentValue = message["agentId"]
		}
		agentID, ok := ValidID(agentValue)
		if !ok {
			return nil, "bad-child-identity"
		}
		childID = &agentID
	}

	ts := ParseTimestamp(raw["timestamp"], nowSec)
	if ts == nil {
		return nil, "bad-timestamp"
	}
	usage, ok := obj(message["usage"])
	if !ok {
		return nil, "no-usage"
	}
	input := jsonCount(usage["input_tokens"])
	output := jsonCount(usage["output_tokens"])
	if input == nil || output == nil {
		return nil, "bad-counter"
	}
	cacheRead := int64(0)
	if value, present := usage["cache_read_input_tokens"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, "bad-counter"
		}
		cacheRead = *parsed
	}
	cacheWrite := int64(0)
	if value, present := usage["cache_creation_input_tokens"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, "bad-counter"
		}
		cacheWrite = *parsed
	}
	allInput, ok := safeAdd(*input, cacheRead)
	if !ok {
		return nil, "bad-counter"
	}
	if allInput, ok = safeAdd(allInput, cacheWrite); !ok {
		return nil, "bad-counter"
	}
	model, modelConflict := modelFrom(message["model"], raw["requestedModel"])
	cwd := ValidCwd(raw["cwd"])
	provenance := "lead"
	if child {
		provenance = "child"
	}
	readCount := cacheRead
	writeCount := cacheWrite
	return &db.NativeUsageItem{
		Harness: "claude", ItemID: messageID, SessionID: sessionID,
		ChildID: childID, IsChild: child, Provenance: provenance, Agent: "Claude Code",
		Model: model, ModelConflict: modelConflict,
		Ts: *ts, UpdatedTs: *ts, Day: db.UtcDay(*ts),
		AllInput: allInput, AllOutput: *output,
		Details: db.NativeItemDetails{
			Input: input, Output: output, CacheRead: &readCount, CacheWrite: &writeCount,
		},
		Cwd: cwd,
	}, ""
}
