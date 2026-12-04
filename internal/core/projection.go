package core

// ProjectPayload is the single filter between a stored workflow payload and
// every consumer outside the DB layer. It drops the LOCAL_ONLY keys for the
// three event types that carry them and returns nil for a nil payload.
func ProjectPayload(eventType string, payload map[string]any) map[string]any {
	if payload == nil {
		return nil
	}
	var drop []string
	switch eventType {
	case "attention-needed":
		drop = []string{"excerpt"}
	case "question":
		drop = []string{"tool_use_id", "tmux_target"}
	case "turn-stopped":
		drop = []string{"message_tail", "merge_head_sha"}
	}
	if len(drop) == 0 {
		return payload
	}
	out := make(map[string]any, len(payload))
	for k, v := range payload {
		out[k] = v
	}
	for _, k := range drop {
		delete(out, k)
	}
	return out
}
