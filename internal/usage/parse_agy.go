package usage

import (
	"database/sql"
	"encoding/json"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/rafachavantes/jax-os/internal/db"
)

// AgyConversationMeta is the optional parent/cwd metadata from the summaries DB.
type AgyConversationMeta struct {
	ParentID *string
	Cwd      *string
}

// ParseAgyLine normalizes one Antigravity transcript line.
func ParseAgyLine(line, transcriptConversationID string, meta *AgyConversationMeta, nowSec int64) (*db.NativeUsageItem, string) {
	var rawValue any
	if json.Unmarshal([]byte(line), &rawValue) != nil {
		return nil, "malformed"
	}
	raw, ok := obj(rawValue)
	if !ok {
		return nil, "unsupported"
	}
	if raw["source"] != "MODEL" || raw["type"] != "PLANNER_RESPONSE" {
		return nil, "non-usage"
	}
	step := jsonCount(raw["step_index"])
	if step == nil {
		return nil, "bad-identity"
	}
	ts := ParseTimestamp(raw["created_at"], nowSec)
	if ts == nil {
		return nil, "bad-timestamp"
	}
	_, hasInput := raw["input_tokens"]
	_, hasOutput := raw["output_tokens"]
	_, hasCache := raw["cache_read_tokens"]
	if !hasInput && !hasOutput && !hasCache {
		return nil, "no-usage"
	}
	input := int64(0)
	if hasInput {
		parsed := jsonCount(raw["input_tokens"])
		if parsed == nil {
			return nil, "bad-counter"
		}
		input = *parsed
	}
	output := int64(0)
	if hasOutput {
		parsed := jsonCount(raw["output_tokens"])
		if parsed == nil {
			return nil, "bad-counter"
		}
		output = *parsed
	}
	cacheRead := int64(0)
	if hasCache {
		parsed := jsonCount(raw["cache_read_tokens"])
		if parsed == nil {
			return nil, "bad-counter"
		}
		cacheRead = *parsed
	}
	allInput, ok := safeAdd(input, cacheRead)
	if !ok {
		return nil, "bad-counter"
	}
	var parentID *string
	var cwd *string
	if meta != nil {
		parentID = meta.ParentID
		cwd = meta.Cwd
	}
	isChild := parentID != nil
	sessionID := transcriptConversationID
	var childID *string
	if isChild {
		sessionID = *parentID
		childID = &transcriptConversationID
	}
	provenance := "lead"
	if isChild {
		provenance = "child"
	}
	var model *string
	if value, ok := raw["model"].(string); ok && value != "" {
		model = &value
	}
	return &db.NativeUsageItem{
		Harness: "agy", ItemID: transcriptConversationID + ":" + strconv.FormatInt(*step, 10),
		SessionID: sessionID, ChildID: childID, ParentID: parentID, IsChild: isChild,
		Provenance: provenance, Agent: "Antigravity", Model: model,
		Ts: *ts, UpdatedTs: *ts, Day: db.UtcDay(*ts),
		AllInput: allInput, AllOutput: output,
		Details: db.NativeItemDetails{Input: &input, Output: &output, CacheRead: &cacheRead},
		Cwd:     cwd,
	}, ""
}

func agyWorkspaceCwd(raw string) *string {
	if raw == "" {
		return nil
	}
	candidates := []any{}
	var parsed any
	if json.Unmarshal([]byte(raw), &parsed) == nil {
		if list, ok := parsed.([]any); ok {
			candidates = list
		} else {
			candidates = []any{parsed}
		}
	} else {
		for _, part := range strings.FieldsFunc(raw, func(r rune) bool { return r == '\n' || r == ',' }) {
			candidates = append(candidates, part)
		}
	}
	for _, candidate := range candidates {
		text, ok := candidate.(string)
		if !ok {
			continue
		}
		trimmed := strings.TrimSpace(text)
		if !strings.HasPrefix(trimmed, "file://") {
			continue
		}
		parsedURL, err := url.Parse(trimmed)
		if err != nil || parsedURL.Scheme != "file" {
			continue
		}
		if parsedURL.Host != "" && parsedURL.Host != "localhost" {
			continue
		}
		if cwd := ValidCwd(parsedURL.Path); cwd != nil {
			return cwd
		}
	}
	return nil
}

// ReadAgySummaries reads the optional conversation metadata map read-only. Any
// missing, corrupt, or escaping database yields an empty map silently.
func ReadAgySummaries(dbPath, allowedRoot string) map[string]AgyConversationMeta {
	empty := map[string]AgyConversationMeta{}
	if allowedRoot == "" {
		allowedRoot = filepath.Dir(dbPath)
	}
	info, err := os.Lstat(dbPath)
	if err != nil || !info.Mode().IsRegular() {
		return empty
	}
	realRoot, err := filepath.EvalSymlinks(allowedRoot)
	if err != nil {
		return empty
	}
	realDB, err := filepath.EvalSymlinks(dbPath)
	if err != nil {
		return empty
	}
	if realDB != realRoot && !strings.HasPrefix(realDB, realRoot+string(filepath.Separator)) {
		return empty
	}
	dsn := (&url.URL{Scheme: "file", Path: realDB, RawQuery: "mode=ro&_pragma=busy_timeout(200)"}).String()
	conn, err := sql.Open("sqlite", dsn)
	if err != nil {
		return empty
	}
	defer func() { _ = conn.Close() }()
	rows, err := conn.Query(
		"SELECT conversation_id, workspace_uris, parent_conversation_id FROM conversation_summaries")
	if err != nil {
		return empty
	}
	defer func() { _ = rows.Close() }()
	out := map[string]AgyConversationMeta{}
	for rows.Next() {
		var conversationID string
		var workspaceURIs, parentConversationID sql.NullString
		if err := rows.Scan(&conversationID, &workspaceURIs, &parentConversationID); err != nil {
			return empty
		}
		if _, ok := ValidID(conversationID); !ok {
			continue
		}
		var parentID *string
		if parentConversationID.Valid && parentConversationID.String != "" {
			value := parentConversationID.String
			parentID = &value
		}
		var cwd *string
		if workspaceURIs.Valid {
			cwd = agyWorkspaceCwd(workspaceURIs.String)
		}
		out[conversationID] = AgyConversationMeta{ParentID: parentID, Cwd: cwd}
	}
	if rows.Err() != nil {
		return empty
	}
	return out
}
