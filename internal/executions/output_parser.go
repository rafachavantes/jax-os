package executions

import (
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	outputMaxScanBytes         int64 = 128 << 20
	outputReadMaxBytes         int64 = 2 << 20
	outputCaptureHeadCap       int64 = 40 << 20
	outputScanChunkBytes             = 64 << 10
	outputMaxEvents                  = 500
	outputMaxOpenCodex               = 4096
	outputEventIDMaxBytes            = 128
	outputEventToolMaxBytes          = 64
	outputEventTitleMaxBytes         = 240
	outputEventReasonMaxBytes        = 64
	outputEventFieldMaxBytes         = 16 << 10
	outputTotalBodyBudgetBytes       = 512 << 10
	outputMaxResponseJSONBytes       = 1 << 20
	outputRawBucketLines       int64 = 40
	outputMaxStepCostUSD             = 10_000.0
	outputMaxTotalCostUSD            = 1_000_000.0
)

var (
	allowedToolDuringPEM = map[string]struct{}{
		"bash": {}, "read": {}, "edit": {}, "write": {}, "grep": {}, "glob": {},
		"todowrite": {}, "mcp": {}, "file_change": {}, "webfetch": {}, "websearch": {},
		"task": {}, "apply_patch": {},
	}
	allowedReasonDuringPEM = map[string]struct{}{
		"stop": {}, "tool-calls": {}, "length": {}, "end_turn": {},
		"error": {}, "cancelled": {}, "unknown": {},
	}
)

type OutputTokens struct {
	Input      int64 `json:"input,omitempty"`
	Output     int64 `json:"output,omitempty"`
	Reasoning  int64 `json:"reasoning,omitempty"`
	CacheRead  int64 `json:"cacheRead,omitempty"`
	CacheWrite int64 `json:"cacheWrite,omitempty"`
}

type OutputEvent struct {
	ID            string        `json:"id"`
	Kind          string        `json:"kind"`
	TimestampMs   *int64        `json:"timestampMs,omitempty"`
	Tool          string        `json:"tool,omitempty"`
	Title         string        `json:"title,omitempty"`
	Status        string        `json:"status,omitempty"`
	ExitCode      *int          `json:"exitCode,omitempty"`
	DurationMs    *int64        `json:"durationMs,omitempty"`
	Input         string        `json:"input,omitempty"`
	Output        string        `json:"output,omitempty"`
	Text          string        `json:"text,omitempty"`
	Reason        string        `json:"reason,omitempty"`
	Tokens        *OutputTokens `json:"tokens,omitempty"`
	CostUSD       *float64      `json:"costUsd,omitempty"`
	Truncated     bool          `json:"truncated,omitempty"`
	DetailOmitted bool          `json:"detailOmitted,omitempty"`
}

type RunOutputSummary struct {
	ToolCalls    int          `json:"toolCalls"`
	ToolErrors   int          `json:"toolErrors"`
	Messages     int          `json:"messages"`
	Thinking     int          `json:"thinking"`
	Errors       int          `json:"errors"`
	Steps        int          `json:"steps"`
	Tokens       OutputTokens `json:"tokens"`
	TotalCostUSD float64      `json:"totalCostUsd,omitempty"`
}

var (
	minInt64Float = math.Ldexp(-1, 63) // -2^63 (exact in float64)
	maxInt64Float = math.Ldexp(1, 63)  // +2^63 (exact in float64; exclusive upper bound)
)

func jsonInt64(v any) (int64, bool) {
	switch x := v.(type) {
	case nil:
		return 0, false
	case json.Number:
		numStr := x.String()
		if i, err := strconv.ParseInt(numStr, 10, 64); err == nil {
			return i, true
		}
		if !strings.ContainsAny(numStr, ".eE") {
			return 0, false
		}
		f, err := x.Float64()
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f != math.Trunc(f) || f < minInt64Float || f >= maxInt64Float {
			return 0, false
		}
		return int64(f), true
	case int64:
		return x, true
	case int:
		return int64(x), true
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) || x != math.Trunc(x) || x < minInt64Float || x >= maxInt64Float {
			return 0, false
		}
		return int64(x), true
	default:
		return 0, false
	}
}

func jsonFiniteFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case nil:
		return 0, false
	case json.Number:
		f, err := x.Float64()
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, false
		}
		return f, true
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return 0, false
		}
		return x, true
	case int64:
		return float64(x), true
	case int:
		return float64(x), true
	default:
		return 0, false
	}
}

func int64Ptr(v any) *int64 {
	if n, ok := jsonInt64(v); ok {
		return &n
	}
	return nil
}

func intPtr(v any) *int {
	if n, ok := jsonInt64(v); ok {
		i := int(n)
		return &i
	}
	return nil
}

func durationFromTimeMap(v any) *int64 {
	m, ok := v.(map[string]any)
	if !ok {
		return nil
	}
	start, okStart := jsonInt64(m["start"])
	end, okEnd := jsonInt64(m["end"])
	if !okStart || !okEnd || end < start || (start < 0 && end > math.MaxInt64+start) {
		return nil
	}
	d := end - start
	return &d
}

func collapseWhitespace(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func truncateUTF8Bytes(s string, maxBytes int) (string, bool) {
	if len(s) <= maxBytes {
		return s, false
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut], true
}

func normalizeSingleLineTitle(s string) string {
	line := collapseWhitespace(s)
	out, _ := truncateUTF8Bytes(line, outputEventTitleMaxBytes)
	return out
}

func firstLineText(s string) string {
	if idx := strings.IndexByte(s, '\n'); idx >= 0 {
		s = s[:idx]
	}
	return s
}

func firstNonEmptyString(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

type openCodexEntry struct {
	itemHash        string
	inRing          bool
	seq             int64
	id              string
	kind            string
	countedError    bool
	countedInWindow bool
	fifoPrev        *openCodexEntry
	fifoNext        *openCodexEntry
	idPrev          *openCodexEntry
	idNext          *openCodexEntry
}

type openCodexBucket struct {
	head *openCodexEntry
	tail *openCodexEntry
}

type ringSlot struct {
	seq int64
	ev  OutputEvent
}

type outputStreamParser struct {
	running        bool
	pem            pemState
	pendingAssign  bool
	jaxflowOmitted bool
	sawStructured  bool
	sawAnyContent  bool

	ring              []ringSlot
	ringHead          int
	ringCount         int
	ringIndex         map[int64]int
	nextSeq           int64
	eventsTruncated   bool
	totalEventsParsed int
	summary           RunOutputSummary

	openCodex      map[string]*openCodexBucket
	openCodexTotal int
	fifoHead       *openCodexEntry
	fifoTail       *openCodexEntry
	seqToCodex     map[int64]*openCodexEntry

	rawActive          bool
	rawBucket          int64
	rawSpanStart       int64
	rawLines           []string
	rawEmittedWithheld bool
}

func newOutputStreamParser(running bool) *outputStreamParser {
	return &outputStreamParser{
		running:    running,
		ring:       make([]ringSlot, outputMaxEvents),
		ringIndex:  make(map[int64]int),
		openCodex:  make(map[string]*openCodexBucket),
		seqToCodex: make(map[int64]*openCodexEntry),
	}
}

func (p *outputStreamParser) format(outputState string) string {
	if outputState != "present" || p.totalEventsParsed == 0 {
		return "empty"
	}
	if p.sawStructured {
		return "structured"
	}
	return "plain-text"
}

func (p *outputStreamParser) events() []OutputEvent {
	out := make([]OutputEvent, 0, p.ringCount)
	for i := 0; i < p.ringCount; i++ {
		slot := p.ring[(p.ringHead+i)%len(p.ring)]
		if slot.seq == 0 {
			continue
		}
		out = append(out, slot.ev)
	}
	return out
}

func (p *outputStreamParser) appendEvent(ev OutputEvent) int64 {
	p.nextSeq++
	seq := p.nextSeq
	capacity := len(p.ring)
	if p.ringCount == capacity {
		old := p.ring[p.ringHead]
		if old.seq != 0 {
			p.eventsTruncated = true
			delete(p.ringIndex, old.seq)
			if entry, ok := p.seqToCodex[old.seq]; ok {
				entry.inRing = false
				delete(p.seqToCodex, old.seq)
			}
		}
		p.ring[p.ringHead] = ringSlot{seq: seq, ev: ev}
		p.ringIndex[seq] = p.ringHead
		p.ringHead = (p.ringHead + 1) % capacity
		return seq
	}
	idx := (p.ringHead + p.ringCount) % capacity
	p.ring[idx] = ringSlot{seq: seq, ev: ev}
	p.ringIndex[seq] = idx
	p.ringCount++
	return seq
}

func (p *outputStreamParser) updateEvent(seq int64, mutate func(*OutputEvent)) {
	idx, ok := p.ringIndex[seq]
	if !ok {
		return
	}
	mutate(&p.ring[idx].ev)
}

func (p *outputStreamParser) addSummary(ev OutputEvent) {
	switch ev.Kind {
	case "tool":
		p.summary.ToolCalls++
		if ev.Status == "error" {
			p.summary.ToolErrors++
		}
	case "message":
		p.summary.Messages++
	case "thinking":
		p.summary.Thinking++
	case "error":
		p.summary.Errors++
	case "step":
		if ev.Status == "finish" {
			p.summary.Steps++
			if ev.Tokens != nil {
				p.summary.Tokens.Input += ev.Tokens.Input
				p.summary.Tokens.Output += ev.Tokens.Output
				p.summary.Tokens.Reasoning += ev.Tokens.Reasoning
				p.summary.Tokens.CacheRead += ev.Tokens.CacheRead
				p.summary.Tokens.CacheWrite += ev.Tokens.CacheWrite
			}
			if ev.CostUSD != nil {
				total := p.summary.TotalCostUSD + *ev.CostUSD
				if total > outputMaxTotalCostUSD || math.IsInf(total, 0) || math.IsNaN(total) {
					total = outputMaxTotalCostUSD
				}
				p.summary.TotalCostUSD = total
			}
		}
	}
}

func (p *outputStreamParser) emitEvent(ev OutputEvent) {
	ev.ID = capEventID(ev.ID)
	p.appendEvent(ev)
	p.totalEventsParsed++
	p.addSummary(ev)
}

func capEventID(id string) string {
	if len(id) > outputEventIDMaxBytes {
		return id[:outputEventIDMaxBytes]
	}
	return id
}

func (p *outputStreamParser) flushRaw() {
	lines := p.rawLines
	bucket := p.rawBucket
	spanStart := p.rawSpanStart
	p.rawLines = nil
	p.rawActive = false
	p.rawEmittedWithheld = false
	if len(lines) == 0 {
		return
	}
	joined := core.RedactSecrets(strings.Join(lines, "\n"))
	if strings.TrimSpace(joined) == "" {
		return
	}
	text, truncated := truncateUTF8Bytes(joined, outputEventFieldMaxBytes)
	ev := OutputEvent{
		ID:        "raw-" + strconv.FormatInt(bucket, 10) + "-" + strconv.FormatInt(spanStart, 10),
		Kind:      "raw",
		Text:      text,
		Truncated: truncated,
	}
	p.emitEvent(ev)
	p.sawAnyContent = true
}

func (p *outputStreamParser) processLine(line string, lineOffset int64, lineIndex int64, emit bool) {
	line = strings.TrimSuffix(line, "\r")
	trimmed := strings.TrimSpace(line)
	if strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[") {
		if decoded, ok := decodeJSONStrict(trimmed); ok {
			if obj, isObj := decoded.(map[string]any); isObj {
				if runtime, ok := detectRuntime(obj); ok {
					p.processRuntimeEvent(obj, runtime, lineOffset, emit)
					return
				}
			}
			p.processNonRuntimeJSON(decoded, lineOffset, lineIndex, emit)
			return
		}
	}
	p.processPlainLine(line, lineOffset, lineIndex, emit)
}

func (p *outputStreamParser) processNonRuntimeJSON(decoded any, lineOffset int64, lineIndex int64, emit bool) {
	scrubbed := redactJSONValueWithMode(decoded, true)
	b, err := json.Marshal(scrubbed)
	if err != nil {
		b = []byte(outputRedactedLiteral)
	}
	p.processRawTextLine(string(b), lineOffset, lineIndex, emit)
}

func (p *outputStreamParser) processPlainLine(line string, lineOffset int64, lineIndex int64, emit bool) {
	rem := line
	consumed := 0
	sawMarker := false
	for {
		start, end, marker, ok := findOmissionMarker(rem, p.running)
		if !ok {
			break
		}
		sawMarker = true
		p.flushRaw()
		prefix := rem[:start]
		if consumed > 0 && strings.TrimSpace(prefix) != "" {
			_, _ = redactPEM(prefix, &p.pem)
		}
		wasSensitiveContext := p.pendingAssign || p.pem.inPrivateKey() || p.pem.inPrivateKeyUncertain || endsWithCanonicalAssign(prefix)
		p.jaxflowOmitted = true
		p.pem.inPrivateKeyUncertain = true
		p.pendingAssign = false
		if emit {
			if wasSensitiveContext && !strings.HasPrefix(marker, "[jaxflow:") {
				marker = outputRedactedLiteral + " bytes omitted]"
			}
			text := marker
			if strings.TrimSpace(prefix) != "" {
				text = "[REDACTED: partial line before capture omission] " + marker
			}
			p.emitEvent(OutputEvent{
				ID:   "omit-" + strconv.FormatInt(lineOffset+int64(consumed+start), 10),
				Kind: "omitted",
				Text: text,
			})
			p.sawAnyContent = true
		}
		consumed += end
		rem = rem[end:]
	}
	if sawMarker {
		if strings.TrimSpace(rem) != "" {
			p.processRawTextLine(rem, lineOffset, lineIndex, emit)
		}
		return
	}
	p.processRawTextLine(line, lineOffset, lineIndex, emit)
}

func (p *outputStreamParser) processRawTextLine(text string, lineOffset int64, lineIndex int64, emit bool) {
	bucket := lineIndex / outputRawBucketLines
	if p.rawActive && p.rawBucket != bucket {
		p.flushRaw()
	}
	if !p.rawActive {
		p.rawActive = true
		p.rawBucket = bucket
		p.rawSpanStart = lineIndex
		p.rawEmittedWithheld = false
	}
	out, withheld := redactPEM(text, &p.pem)
	if withheld {
		p.pendingAssign = false
		if emit && !p.rawEmittedWithheld {
			p.rawLines = append(p.rawLines, outputWithheldAfterGapText)
			p.rawEmittedWithheld = true
		}
		return
	}
	p.rawEmittedWithheld = false
	if p.pendingAssign {
		if strings.TrimSpace(out) != "" {
			reopens := endsWithCanonicalAssign(out)
			out = outputRedactedLiteral
			p.pendingAssign = reopens
		}
	} else if endsWithCanonicalAssign(out) {
		p.pendingAssign = true
	}
	if emit {
		p.rawLines = append(p.rawLines, out)
	}
}

func detectRuntime(obj map[string]any) (string, bool) {
	typ, _ := obj["type"].(string)
	if typ == "" {
		return "", false
	}
	_, hasTs := jsonFiniteFloat64(obj["timestamp"])
	_, hasPart := obj["part"].(map[string]any)
	_, hasErr := obj["error"].(map[string]any)
	switch typ {
	case "thread.started", "turn.started", "item.started", "item.completed", "turn.completed", "turn.failed":
		return "codex", true
	case "step_start", "reasoning", "tool_use", "text", "step_finish":
		if hasTs && hasPart {
			return "opencode", true
		}
		return "", false
	case "error":
		if hasTs && hasErr {
			return "opencode", true
		}
		return "codex", true
	}
	if hasTs && (hasPart || hasErr) {
		return "opencode", true
	}
	return "", false
}

func (p *outputStreamParser) processRuntimeEvent(obj map[string]any, runtime string, lineOffset int64, emit bool) {
	p.flushRaw()
	p.pendingAssign = false
	if runtime == "opencode" {
		p.processOpenCode(obj, lineOffset, emit)
		return
	}
	p.processCodex(obj, lineOffset, emit)
}

type structuredFields struct {
	explicitTitle string
	input         string
	output        string
	text          string
	tool          string
	reason        string
}

func scrubFieldValue(p *outputStreamParser, s string, pemActive *bool) string {
	if s == "" {
		return ""
	}
	out := scrubEmbeddedJSONOnlyWithMode(s, true)
	out, withheld := redactPEM(out, &p.pem)
	if !withheld {
		out = core.RedactSecrets(out)
	}
	*pemActive = *pemActive || p.pem.inPrivateKey() || p.pem.inPrivateKeyUncertain
	return out
}

func scrubToolValue(raw string, pemActive bool) string {
	if raw == "" {
		return ""
	}
	v := collapseWhitespace(redactStatelessString(raw))
	if v != "" && containsPEMDelimiter(v) {
		v = outputRedactedLiteral
	}
	if pemActive && v != "" {
		if _, ok := allowedToolDuringPEM[strings.ToLower(v)]; !ok {
			v = outputRedactedLiteral
		}
	}
	v, _ = truncateUTF8Bytes(v, outputEventToolMaxBytes)
	return v
}

func scrubReasonValue(raw string, pemActive bool) string {
	if raw == "" {
		return ""
	}
	v := collapseWhitespace(redactStatelessString(raw))
	if v != "" && containsPEMDelimiter(v) {
		v = outputRedactedLiteral
	}
	if pemActive && v != "" {
		if _, ok := allowedReasonDuringPEM[strings.ToLower(v)]; !ok {
			v = outputRedactedLiteral
		}
	}
	v, _ = truncateUTF8Bytes(v, outputEventReasonMaxBytes)
	return v
}

func (p *outputStreamParser) finalizeStructured(ev OutputEvent, f structuredFields, derive func(structuredFields) string) OutputEvent {
	pemActive := p.pem.inPrivateKey() || p.pem.inPrivateKeyUncertain
	f.explicitTitle = scrubFieldValue(p, f.explicitTitle, &pemActive)
	f.input = scrubFieldValue(p, f.input, &pemActive)
	f.output = scrubFieldValue(p, f.output, &pemActive)
	f.text = scrubFieldValue(p, f.text, &pemActive)
	f.tool = scrubToolValue(f.tool, pemActive)
	f.reason = scrubReasonValue(f.reason, pemActive)

	if f.explicitTitle != "" {
		ev.Title = normalizeSingleLineTitle(f.explicitTitle)
	} else if derive != nil {
		ev.Title = normalizeSingleLineTitle(derive(f))
	}
	ev.Tool = f.tool
	ev.Reason = f.reason

	input, t1 := truncateUTF8Bytes(f.input, outputEventFieldMaxBytes)
	output, t2 := truncateUTF8Bytes(f.output, outputEventFieldMaxBytes)
	text, t3 := truncateUTF8Bytes(f.text, outputEventFieldMaxBytes)
	ev.Input, ev.Output, ev.Text = input, output, text
	ev.Truncated = ev.Truncated || t1 || t2 || t3
	return ev
}

func statelessValueString(v any) string {
	switch x := v.(type) {
	case nil:
		return ""
	case string:
		return x
	case json.Number:
		return x.String()
	case bool:
		if x {
			return "true"
		}
		return "false"
	default:
		b, err := json.Marshal(redactJSONValueWithMode(x, true))
		if err != nil {
			return outputRedactedLiteral
		}
		return string(b)
	}
}

func formatToolInput(tool string, input any) string {
	if input == nil {
		return ""
	}
	scrubbed := redactJSONValueWithMode(input, true)
	m, isMap := scrubbed.(map[string]any)
	if !isMap {
		b, err := json.Marshal(scrubbed)
		if err != nil {
			return outputRedactedLiteral
		}
		return string(b)
	}
	str := func(k string) string {
		v, _ := m[k].(string)
		return v
	}
	switch strings.ToLower(tool) {
	case "bash":
		cmd := str("command")
		if cmd != "" {
			if wd := str("workdir"); wd != "" {
				return cmd + "\n" + wd
			}
			return cmd
		}
	case "read", "edit", "write":
		if fp := firstNonEmptyString(str("filePath"), str("file_path"), str("path")); fp != "" {
			return fp
		}
	case "grep", "glob":
		pattern := str("pattern")
		if pattern != "" {
			if path := str("path"); path != "" {
				return pattern + "\n" + path
			}
			return pattern
		}
	}
	b, err := json.Marshal(m)
	if err != nil {
		return outputRedactedLiteral
	}
	return string(b)
}

func openCodeToolStatus(state map[string]any, exit *int) string {
	status := ""
	if state != nil {
		status, _ = state["status"].(string)
	}
	if status == "error" {
		return "error"
	}
	if exit != nil && *exit != 0 {
		return "error"
	}
	if status == "pending" || status == "running" {
		return "running"
	}
	return "completed"
}

func openCodeTokens(part map[string]any) *OutputTokens {
	if part == nil {
		return nil
	}
	raw, ok := part["tokens"].(map[string]any)
	if !ok {
		return nil
	}
	tokens := OutputTokens{}
	any_ := false
	if v, ok := jsonInt64(raw["input"]); ok {
		tokens.Input = v
		any_ = any_ || v != 0
	}
	if v, ok := jsonInt64(raw["output"]); ok {
		tokens.Output = v
		any_ = any_ || v != 0
	}
	if v, ok := jsonInt64(raw["reasoning"]); ok {
		tokens.Reasoning = v
		any_ = any_ || v != 0
	}
	if cache, ok := raw["cache"].(map[string]any); ok {
		if v, ok := jsonInt64(cache["read"]); ok {
			tokens.CacheRead = v
			any_ = any_ || v != 0
		}
		if v, ok := jsonInt64(cache["write"]); ok {
			tokens.CacheWrite = v
			any_ = any_ || v != 0
		}
	}
	if !any_ {
		return nil
	}
	return &tokens
}

func codexTokens(obj map[string]any) *OutputTokens {
	raw, ok := obj["usage"].(map[string]any)
	if !ok {
		raw = obj
	}
	tokens := OutputTokens{}
	any_ := false
	pick := func(key string) int64 {
		v, ok := jsonInt64(raw[key])
		if !ok {
			return 0
		}
		any_ = any_ || v != 0
		return v
	}
	tokens.Input = pick("input_tokens")
	tokens.Output = pick("output_tokens")
	tokens.Reasoning = pick("reasoning_output_tokens")
	tokens.CacheRead = pick("cached_input_tokens")
	tokens.CacheWrite = pick("cache_write_input_tokens")
	if !any_ {
		return nil
	}
	return &tokens
}

func (p *outputStreamParser) processOpenCode(obj map[string]any, lineOffset int64, emit bool) {
	typ, _ := obj["type"].(string)
	part, _ := obj["part"].(map[string]any)
	timestamp := int64Ptr(obj["timestamp"])
	id := "off-" + strconv.FormatInt(lineOffset, 10)
	if part != nil {
		if pid, ok := part["id"].(string); ok && pid != "" {
			id = "oc-" + sha256Hex16(pid) + "-o" + strconv.FormatInt(lineOffset, 10)
		}
	}
	switch typ {
	case "step_start":
		ev := OutputEvent{ID: id, Kind: "step", Status: "start", TimestampMs: timestamp}
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
	case "reasoning":
		text := ""
		if part != nil {
			text, _ = part["text"].(string)
		}
		if strings.TrimSpace(text) == "" {
			return
		}
		ev := OutputEvent{ID: id, Kind: "thinking", TimestampMs: timestamp}
		if part != nil {
			ev.DurationMs = durationFromTimeMap(part["time"])
		}
		ev = p.finalizeStructured(ev, structuredFields{text: text}, nil)
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
	case "tool_use":
		tool := ""
		if part != nil {
			tool, _ = part["tool"].(string)
		}
		if tool == "" {
			return
		}
		state, _ := part["state"].(map[string]any)
		explicitTitle := ""
		var inputRaw any
		output := ""
		var exit *int
		if state != nil {
			explicitTitle, _ = state["title"].(string)
			inputRaw = state["input"]
			output = statelessValueString(state["output"])
			if output == "" {
				output = statelessValueString(state["error"])
			}
			if metadata, ok := state["metadata"].(map[string]any); ok {
				exit = intPtr(metadata["exit"])
			}
		}
		ev := OutputEvent{ID: id, Kind: "tool", TimestampMs: timestamp, ExitCode: exit}
		if state != nil {
			ev.DurationMs = durationFromTimeMap(state["time"])
		}
		ev.Status = openCodeToolStatus(state, exit)
		f := structuredFields{
			explicitTitle: explicitTitle,
			input:         formatToolInput(tool, inputRaw),
			output:        output,
			tool:          tool,
		}
		ev = p.finalizeStructured(ev, f, func(sf structuredFields) string {
			if line := firstLineText(sf.input); strings.TrimSpace(line) != "" {
				return line
			}
			return sf.tool
		})
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
	case "text":
		text := ""
		if part != nil {
			text, _ = part["text"].(string)
		}
		if strings.TrimSpace(text) == "" {
			return
		}
		ev := OutputEvent{ID: id, Kind: "message", TimestampMs: timestamp}
		ev = p.finalizeStructured(ev, structuredFields{text: text}, nil)
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
	case "step_finish":
		reason := ""
		if part != nil {
			reason, _ = part["reason"].(string)
		}
		ev := OutputEvent{ID: id, Kind: "step", Status: "finish", TimestampMs: timestamp}
		if part != nil {
			ev.Tokens = openCodeTokens(part)
			if cost, ok := jsonFiniteFloat64(part["cost"]); ok && cost > 0 && cost <= outputMaxStepCostUSD {
				ev.CostUSD = &cost
			}
		}
		ev = p.finalizeStructured(ev, structuredFields{reason: reason}, nil)
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
	case "error":
		errObj, _ := obj["error"].(map[string]any)
		title := ""
		text := ""
		if errObj != nil {
			title, _ = errObj["name"].(string)
			text, _ = errObj["message"].(string)
			if data, ok := errObj["data"].(map[string]any); ok {
				text = firstNonEmptyString(statelessValueString(data["message"]), text)
			}
		}
		ev := OutputEvent{ID: id, Kind: "error", TimestampMs: timestamp}
		ev = p.finalizeStructured(ev, structuredFields{explicitTitle: title, text: text}, nil)
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
	}
}

func (p *outputStreamParser) codexItemFields(item map[string]any) (OutputEvent, structuredFields, func(structuredFields) string, bool) {
	itemType, _ := item["type"].(string)
	status, _ := item["status"].(string)
	switch itemType {
	case "command_execution":
		exit := intPtr(item["exit_code"])
		ev := OutputEvent{Kind: "tool", Tool: "bash", ExitCode: exit}
		switch {
		case status == "in_progress":
			ev.Status = "running"
		case status == "failed" || (exit != nil && *exit != 0):
			ev.Status = "error"
		default:
			ev.Status = "completed"
		}
		f := structuredFields{
			input:  statelessValueString(item["command"]),
			output: statelessValueString(item["aggregated_output"]),
			tool:   "bash",
		}
		return ev, f, func(sf structuredFields) string { return firstLineText(sf.input) }, true
	case "mcp_tool_call":
		server, _ := item["server"].(string)
		toolName, _ := item["tool"].(string)
		title := strings.TrimPrefix(server+"/"+toolName, "/")
		ev := OutputEvent{Kind: "tool", Tool: "mcp"}
		switch status {
		case "in_progress":
			ev.Status = "running"
		case "failed":
			ev.Status = "error"
		default:
			ev.Status = "completed"
		}
		output := statelessValueString(item["result"])
		if output == "" {
			output = statelessValueString(item["error"])
		}
		f := structuredFields{
			explicitTitle: title,
			input:         statelessValueString(item["arguments"]),
			output:        output,
			tool:          "mcp",
		}
		return ev, f, nil, true
	case "file_change":
		ev := OutputEvent{Kind: "tool", Tool: "file_change"}
		switch status {
		case "in_progress":
			ev.Status = "running"
		case "failed":
			ev.Status = "error"
		default:
			ev.Status = "completed"
		}
		f := structuredFields{
			input: formatCodexFileChanges(item["changes"]),
			tool:  "file_change",
		}
		return ev, f, func(sf structuredFields) string { return firstLineText(sf.input) }, true
	case "reasoning":
		text := statelessValueString(item["text"])
		if strings.TrimSpace(text) == "" {
			return OutputEvent{}, structuredFields{}, nil, false
		}
		return OutputEvent{Kind: "thinking"}, structuredFields{text: text}, nil, true
	case "agent_message":
		text := statelessValueString(item["text"])
		if strings.TrimSpace(text) == "" {
			return OutputEvent{}, structuredFields{}, nil, false
		}
		return OutputEvent{Kind: "message"}, structuredFields{text: text}, nil, true
	case "error":
		text := statelessValueString(item["message"])
		return OutputEvent{Kind: "error"}, structuredFields{text: text}, nil, true
	default:
		return OutputEvent{}, structuredFields{}, nil, false
	}
}

func (p *outputStreamParser) processCodex(obj map[string]any, lineOffset int64, emit bool) {
	typ, _ := obj["type"].(string)
	switch typ {
	case "thread.started":
		ev := OutputEvent{ID: "off-" + strconv.FormatInt(lineOffset, 10), Kind: "step", Status: "start", Title: "Session started"}
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
		return
	case "turn.started":
		ev := OutputEvent{ID: "off-" + strconv.FormatInt(lineOffset, 10), Kind: "step", Status: "start", Title: "Turn started"}
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
		return
	case "turn.completed":
		ev := OutputEvent{ID: "off-" + strconv.FormatInt(lineOffset, 10), Kind: "step", Status: "finish"}
		ev.Tokens = codexTokens(obj)
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
		return
	case "turn.failed", "error":
		text := statelessValueString(obj["message"])
		if errObj, ok := obj["error"].(map[string]any); ok {
			text = firstNonEmptyString(statelessValueString(errObj["message"]), text)
		}
		ev := OutputEvent{ID: "off-" + strconv.FormatInt(lineOffset, 10), Kind: "error"}
		ev = p.finalizeStructured(ev, structuredFields{text: text}, nil)
		if emit {
			p.emitEvent(ev)
			p.sawStructured = true
			p.sawAnyContent = true
		}
		return
	case "item.started", "item.completed":
	default:
		return
	}
	item, _ := obj["item"].(map[string]any)
	if item == nil {
		return
	}
	itemID, _ := item["id"].(string)
	startOffset := lineOffset
	ev, fields, derive, ok := p.codexItemFields(item)
	if !ok {
		return
	}
	ev = p.finalizeStructured(ev, fields, derive)
	itemHash := ""
	if itemID != "" {
		itemHash = sha256Hex16(itemID)
	}

	if typ == "item.started" {
		if itemID != "" {
			ev.ID = "cx-" + itemHash + "-o" + strconv.FormatInt(startOffset, 10)
		} else {
			ev.ID = "off-" + strconv.FormatInt(lineOffset, 10)
		}
		if !emit {
			if itemID != "" {
				p.pushOpenCodex(&openCodexEntry{
					itemHash: itemHash,
					inRing:   false,
					id:       ev.ID,
					kind:     ev.Kind,
				})
			}
			return
		}
		ev.ID = capEventID(ev.ID)
		seq := p.appendEvent(ev)
		p.totalEventsParsed++
		p.addSummary(ev)
		p.sawStructured = true
		p.sawAnyContent = true
		if itemID != "" {
			entry := &openCodexEntry{
				itemHash:        itemHash,
				inRing:          true,
				seq:             seq,
				id:              ev.ID,
				kind:            ev.Kind,
				countedError:    ev.Kind == "tool" && ev.Status == "error",
				countedInWindow: true,
			}
			p.pushOpenCodex(entry)
			p.seqToCodex[seq] = entry
		}
		return
	}

	// item.completed
	if itemID != "" {
		if entry := p.popOpenCodex(itemHash); entry != nil {
			if !emit {
				return
			}
			ev.ID = entry.id
			if entry.inRing {
				p.updateEvent(entry.seq, func(slot *OutputEvent) {
					updateCodexCompletedEvent(slot, ev)
				})
			} else {
				ev.ID = capEventID(ev.ID)
				p.appendEvent(ev)
			}
			if !entry.countedInWindow {
				p.totalEventsParsed++
				p.addSummary(ev)
			} else if ev.Kind == "tool" && ev.Status == "error" && !entry.countedError {
				p.summary.ToolErrors++
			}
			p.sawStructured = true
			p.sawAnyContent = true
			return
		}
		ev.ID = "cx-" + itemHash + "-o" + strconv.FormatInt(lineOffset, 10)
	} else {
		ev.ID = "off-" + strconv.FormatInt(lineOffset, 10)
	}
	if !emit {
		return
	}
	ev.ID = capEventID(ev.ID)
	p.appendEvent(ev)
	p.totalEventsParsed++
	p.addSummary(ev)
	p.sawStructured = true
	p.sawAnyContent = true
}

func updateCodexCompletedEvent(slot *OutputEvent, completed OutputEvent) {
	if completed.Status != "" {
		slot.Status = completed.Status
	}
	if completed.ExitCode != nil {
		slot.ExitCode = completed.ExitCode
	}
	if completed.DurationMs != nil {
		slot.DurationMs = completed.DurationMs
	}
	if completed.Tokens != nil {
		slot.Tokens = completed.Tokens
	}
	if completed.CostUSD != nil {
		slot.CostUSD = completed.CostUSD
	}
	if completed.Output != "" {
		slot.Output = completed.Output
	}
	if completed.Text != "" {
		slot.Text = completed.Text
	}
	if completed.Title != "" {
		slot.Title = completed.Title
	}
	if completed.Input != "" {
		slot.Input = completed.Input
	}
	slot.Truncated = slot.Truncated || completed.Truncated
}

func formatCodexFileChanges(v any) string {
	arr, ok := v.([]any)
	if !ok || len(arr) == 0 {
		return ""
	}
	lines := make([]string, 0, len(arr))
	for _, elem := range arr {
		m, ok := elem.(map[string]any)
		if !ok {
			continue
		}
		kind, _ := m["kind"].(string)
		path, _ := m["path"].(string)
		kind = redactStatelessStringWithMode(kind, true)
		path = redactStatelessStringWithMode(path, true)
		switch {
		case kind != "" && path != "":
			lines = append(lines, kind+" "+path)
		case path != "":
			lines = append(lines, path)
		case kind != "":
			lines = append(lines, kind)
		}
	}
	return strings.Join(lines, "\n")
}

func (p *outputStreamParser) pushOpenCodex(entry *openCodexEntry) {
	if entry.itemHash != "" {
		bucket := p.openCodex[entry.itemHash]
		if bucket == nil {
			bucket = &openCodexBucket{head: entry, tail: entry}
			p.openCodex[entry.itemHash] = bucket
		} else {
			entry.idPrev = bucket.tail
			bucket.tail.idNext = entry
			bucket.tail = entry
		}
	}
	entry.fifoPrev = p.fifoTail
	if p.fifoTail != nil {
		p.fifoTail.fifoNext = entry
	}
	p.fifoTail = entry
	if p.fifoHead == nil {
		p.fifoHead = entry
	}
	p.openCodexTotal++
	for p.openCodexTotal > outputMaxOpenCodex && p.fifoHead != nil {
		p.evictOldestOpenCodex()
	}
}

func (p *outputStreamParser) evictOldestOpenCodex() {
	entry := p.fifoHead
	if entry == nil {
		return
	}
	p.unlinkOpenCodexFIFO(entry)
	p.unlinkOpenCodexID(entry)
	if entry.inRing {
		if slot, ok := p.seqToCodex[entry.seq]; ok && slot == entry {
			delete(p.seqToCodex, entry.seq)
		}
	}
	p.openCodexTotal--
}

func (p *outputStreamParser) popOpenCodex(itemHash string) *openCodexEntry {
	bucket := p.openCodex[itemHash]
	if bucket == nil || bucket.head == nil {
		return nil
	}
	entry := bucket.head
	p.unlinkOpenCodexID(entry)
	p.unlinkOpenCodexFIFO(entry)
	if entry.inRing {
		delete(p.seqToCodex, entry.seq)
	}
	p.openCodexTotal--
	return entry
}

func (p *outputStreamParser) unlinkOpenCodexFIFO(entry *openCodexEntry) {
	if entry.fifoPrev != nil {
		entry.fifoPrev.fifoNext = entry.fifoNext
	} else if p.fifoHead == entry {
		p.fifoHead = entry.fifoNext
	}
	if entry.fifoNext != nil {
		entry.fifoNext.fifoPrev = entry.fifoPrev
	} else if p.fifoTail == entry {
		p.fifoTail = entry.fifoPrev
	}
	entry.fifoPrev = nil
	entry.fifoNext = nil
}

func (p *outputStreamParser) unlinkOpenCodexID(entry *openCodexEntry) {
	if entry.itemHash == "" {
		return
	}
	bucket := p.openCodex[entry.itemHash]
	if bucket != nil {
		if entry.idPrev != nil {
			entry.idPrev.idNext = entry.idNext
		} else if bucket.head == entry {
			bucket.head = entry.idNext
		}
		if entry.idNext != nil {
			entry.idNext.idPrev = entry.idPrev
		} else if bucket.tail == entry {
			bucket.tail = entry.idPrev
		}
		if bucket.head == nil {
			delete(p.openCodex, entry.itemHash)
		}
	}
	entry.idPrev = nil
	entry.idNext = nil
}

func applyBodyBudget(events []OutputEvent, budget int) {
	used := 0
	for i := len(events) - 1; i >= 0; i-- {
		ev := &events[i]
		size := len(ev.Input) + len(ev.Output) + len(ev.Text)
		if used+size <= budget {
			used += size
			continue
		}
		ev.Input = ""
		ev.Output = ""
		ev.Text = ""
		ev.Truncated = false
		ev.DetailOmitted = true
	}
}

func coverageHintFor(runtime, role string) string {
	if runtime == "claude" && role == "reviewer" {
		return "stderr-only"
	}
	if runtime == "codex" || strings.HasPrefix(runtime, "opencode") {
		return "structured"
	}
	return "plain-text"
}
