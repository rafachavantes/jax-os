package usage

import (
	"database/sql"
	"math"
	"math/big"

	"github.com/rafachavantes/jax-os/internal/db"
)

type openCodeMeta struct {
	id          sql.NullString
	sessionID   sql.NullString
	parentID    sql.NullString
	eventType   sql.NullString
	timeCreated sql.NullInt64
	timeUpdated sql.NullInt64
}

func compareRowIDs(a, b string) int {
	ai, _ := new(big.Int).SetString(a, 10)
	bi, _ := new(big.Int).SetString(b, 10)
	if ai == nil || bi == nil {
		return 0
	}
	return ai.Cmp(bi)
}

// ParseOpenCodeRow normalizes one bounded OpenCode projection row.
func ParseOpenCodeRow(raw map[string]any, nowSec int64) (*db.NativeUsageItem, string) {
	projection, _ := raw["projection"].(string)
	if projection != "v1" && projection != "v2" {
		return nil, "unsupported"
	}
	if value, ok := raw["session_id"].(string); ok && unicodeLength(value) > openCodeMaxID {
		return nil, "id-too-long"
	}
	if value, ok := raw["message_id"].(string); ok && unicodeLength(value) > openCodeMaxID {
		return nil, "id-too-long"
	}
	sessionID, ok := ValidID(raw["session_id"])
	if !ok {
		return nil, "bad-identity"
	}
	messageID, ok := ValidID(raw["message_id"])
	if !ok {
		return nil, "bad-identity"
	}
	if !validIDOrNull(raw["parent_session_id"]) {
		return nil, "bad-identity"
	}
	ts := ParseTimestamp(raw["created"], nowSec)
	if ts == nil {
		return nil, "bad-timestamp"
	}
	updated := ParseTimestamp(raw["updated"], nowSec)

	input := jsonCount(raw["input"])
	output := jsonCount(raw["output"])
	if input == nil || output == nil {
		return nil, "bad-counter"
	}
	reasoning := int64(0)
	if value, present := raw["reasoning"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, "bad-counter"
		}
		reasoning = *parsed
	}
	cacheRead := int64(0)
	if value, present := raw["cache_read"]; present {
		parsed := jsonCount(value)
		if parsed == nil {
			return nil, "bad-counter"
		}
		cacheRead = *parsed
	}
	cacheWrite := int64(0)
	if value, present := raw["cache_write"]; present {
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
	allOutput, ok := safeAdd(*output, reasoning)
	if !ok {
		return nil, "bad-counter"
	}

	var parentID *string
	if value, ok := raw["parent_session_id"].(string); ok && value != "" {
		parentID = &value
	}
	var cost *db.UsageCost
	if value, ok := raw["cost"].(float64); ok && !math.IsNaN(value) && !math.IsInf(value, 0) && value >= 0 {
		cost = &db.UsageCost{Amount: value, Provenance: "source-reported"}
	}
	modelID, _ := raw["model_id"].(string)
	providerID, _ := raw["provider_id"].(string)
	var model *string
	if modelID != "" {
		value := modelID
		if providerID != "" {
			value = providerID + "/" + modelID
		}
		model = &value
	}
	cwd := ValidCwd(raw["cwd"])
	updatedTs := *ts
	if updated != nil && *updated > updatedTs {
		updatedTs = *updated
	}
	var childID *string
	if parentID != nil {
		childID = &sessionID
	}
	return &db.NativeUsageItem{
		Harness: "opencode", ItemID: sessionID + "|" + messageID + "|" + projection,
		SessionID: sessionID, ChildID: childID, ParentID: parentID, IsChild: parentID != nil,
		Provenance: projection, Agent: "OpenCode", Model: model, RawModel: model, Cwd: cwd,
		Ts: *ts, UpdatedTs: updatedTs, Day: db.UtcDay(*ts),
		AllInput: allInput, AllOutput: allOutput,
		Details: db.NativeItemDetails{
			Input: input, Output: output, CacheRead: &cacheRead, CacheWrite: &cacheWrite, Reasoning: &reasoning,
		},
		Cost: cost, Projection: &projection,
	}, ""
}

func idOK(value string) bool {
	return value != "" && unicodeLength(value) <= openCodeMaxID
}

func safeCountValue(value any) *int64 {
	number, ok := value.(float64)
	if !ok || math.IsNaN(number) || math.IsInf(number, 0) {
		return nil
	}
	if number < 0 || number > float64(db.MaxSafeInt) || math.Trunc(number) != number {
		return nil
	}
	result := int64(number)
	return &result
}

func projectionObject(value any) map[string]any {
	object, _ := value.(map[string]any)
	if object == nil {
		return map[string]any{}
	}
	return object
}

func projectOpenCode(projection string, meta openCodeMeta, data map[string]any) (map[string]any, string) {
	if !meta.id.Valid || !meta.sessionID.Valid || !idOK(meta.id.String) || !idOK(meta.sessionID.String) {
		return nil, "overlength"
	}
	tokens, ok := obj(data["tokens"])
	if !ok {
		return nil, "unsupported"
	}
	pathObject, _ := obj(data["path"])
	cwd := ""
	if value, ok := pathObject["cwd"].(string); ok {
		cwd = value
	}
	var modelID, providerID, agent string
	var created *int64
	var cost *float64
	if value, ok := data["agent"].(string); ok {
		agent = value
	}
	if value, ok := data["cost"].(float64); ok && !math.IsNaN(value) && !math.IsInf(value, 0) && value >= 0 {
		cost = &value
	}
	var input, output, reasoning, cacheRead, cacheWrite *int64
	if projection == "v2" {
		model := projectionObject(data["model"])
		timing := projectionObject(data["time"])
		if value, ok := model["id"].(string); ok {
			modelID = value
		}
		if value, ok := model["providerID"].(string); ok {
			providerID = value
		}
		if value, ok := timing["created"].(float64); ok {
			created = safeCountValue(value)
		} else if meta.timeCreated.Valid {
			value := meta.timeCreated.Int64
			created = &value
		}
		cache := projectionObject(tokens["cache"])
		input = safeCountValue(tokens["input"])
		output = safeCountValue(tokens["output"])
		reasoning = int64PointerDefault(tokens, "reasoning")
		cacheRead = int64PointerDefault(cache, "read")
		cacheWrite = int64PointerDefault(cache, "write")
	} else {
		if data["role"] != "assistant" {
			return nil, ""
		}
		if value, ok := data["modelID"].(string); ok {
			modelID = value
		}
		if value, ok := data["providerID"].(string); ok {
			providerID = value
		}
		if value, ok := data["created"].(float64); ok {
			created = safeCountValue(value)
		} else if meta.timeCreated.Valid {
			value := meta.timeCreated.Int64
			created = &value
		}
		input = safeCountValue(tokens["input"])
		output = safeCountValue(tokens["output"])
		reasoning = int64PointerDefault(tokens, "reasoning")
		cacheRead = int64PointerDefault(tokens, "read")
		cacheWrite = int64PointerDefault(tokens, "write")
	}
	if input == nil || output == nil || reasoning == nil || cacheRead == nil || cacheWrite == nil {
		return nil, "unsupported"
	}
	if created == nil || *created <= 0 {
		return nil, "unsupported"
	}
	updated := *created
	if meta.timeUpdated.Valid {
		updated = meta.timeUpdated.Int64
	}
	row := map[string]any{
		"projection":        projection,
		"session_id":        meta.sessionID.String,
		"message_id":        meta.id.String,
		"parent_session_id": nullableValue(meta.parentID),
		"model_id":          nil,
		"provider_id":       nil,
		"agent":             nil,
		"cwd":               nil,
		"created":           *created,
		"updated":           updated,
		"cost":              nil,
		"input":             *input,
		"output":            *output,
		"reasoning":         *reasoning,
		"cache_read":        *cacheRead,
		"cache_write":       *cacheWrite,
	}
	if modelID != "" {
		row["model_id"] = modelID
	}
	if providerID != "" {
		row["provider_id"] = providerID
	}
	if agent != "" {
		row["agent"] = agent
	}
	if cwd != "" {
		row["cwd"] = cwd
	}
	if cost != nil {
		row["cost"] = *cost
	}
	return row, ""
}

func nullableValue(value sql.NullString) any {
	if !value.Valid {
		return nil
	}
	return value.String
}

func int64PointerDefault(object map[string]any, key string) *int64 {
	value, present := object[key]
	if !present {
		zero := int64(0)
		return &zero
	}
	return safeCountValue(value)
}
