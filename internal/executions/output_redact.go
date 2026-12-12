package executions

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"regexp"
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	outputRedactedLiteral      = "[REDACTED]"
	outputWithheldAfterGapText = "[REDACTED: withheld after capture gap]"
	outputOverflowOverlapBytes = 128
	pemMaxNestingDepth         = 16
	pemBeginPrefix             = "-----BEGIN "
	pemEndPrefix               = "-----END "
	pemSuffix                  = "PRIVATE KEY-----"
	pemMaxLabelLen             = 60
)

var (
	sensitiveJSONKeyRe    = regexp.MustCompile(`(?i)^(?:api[_-]?key|token|password|passwd|secret|authorization|cookie|set[_-]?cookie|credentials?|private[_-]?key|access[_-]?key|client[_-]?secret|session(?:[_-]?id)?|sid|.+[_-](?:key|secret|token|password|passwd|credentials?)|[a-z0-9]+(?:apikey|token|password|passwd|secret|credential|credentials|privatekey|accesskey))$`)
	omissionMarkerRe      = regexp.MustCompile(`\[jaxflow: \d{1,12} bytes omitted\]`)
	damagedOmissionRe     = regexp.MustCompile(`(?:\[REDACTED\]\s+\d{1,12} bytes omitted\]|(?:^|\s)\d{1,12} bytes omitted\])`)
	canonicalAssignTailRe = regexp.MustCompile(`(?i)(?:api[_-]?key|token|password|secret|authorization|cookie|session(?:id)?|sid|credential|[a-z][a-z0-9_-]*(?:api[_-]?key|token|password|secret|[_-](?:key|secret|credential)))\s*[:=]\s*(?:bearer\s*)?$`)
)

type pemState struct {
	activeLabels          []string // bounded stack of open PEM labels (len > 0 == inside private key)
	inPrivateKeyUncertain bool     // post-gap, overlapping/mismatched PEM, or stack depth overflow
	depthOverflowed       bool     // true if activeLabels ever exceeded pemMaxNestingDepth (fail-closed until EOF)
}

func (s *pemState) inPrivateKey() bool {
	return s.depthOverflowed || len(s.activeLabels) > 0
}

type pemToken struct {
	start int
	end   int
	isEnd bool
	label string
}

func matchPEMAt(s string, start int) (pemToken, bool) {
	rest := s[start:]
	var isEnd bool
	var prefixLen int
	switch {
	case strings.HasPrefix(rest, pemBeginPrefix):
		prefixLen = len(pemBeginPrefix)
	case strings.HasPrefix(rest, pemEndPrefix):
		isEnd = true
		prefixLen = len(pemEndPrefix)
	default:
		return pemToken{}, false
	}
	afterPrefix := rest[prefixLen:]
	limit := len(afterPrefix)
	if limit > pemMaxLabelLen+len(pemSuffix) {
		limit = pemMaxLabelLen + len(pemSuffix)
	}
	for i := 0; i <= pemMaxLabelLen && i+len(pemSuffix) <= limit; i++ {
		if strings.HasPrefix(afterPrefix[i:], pemSuffix) {
			return pemToken{
				start: start,
				end:   start + prefixLen + i + len(pemSuffix),
				isEnd: isEnd,
				label: afterPrefix[:i],
			}, true
		}
		c := afterPrefix[i]
		if (c < 'A' || c > 'Z') && c != ' ' {
			return pemToken{}, false
		}
	}
	return pemToken{}, false
}

// scanPEMTokens scans s in a single O(N) forward pass for bounded
// -----BEGIN ([A-Z ]{0,60})PRIVATE KEY----- and -----END ([A-Z ]{0,60})PRIVATE KEY-----
// delimiters with zero regex NFA overhead or backtracking.
func scanPEMTokens(s string) []pemToken {
	if !strings.Contains(s, pemSuffix) {
		return nil
	}
	var tokens []pemToken
	for pos := 0; pos < len(s); {
		idx := strings.Index(s[pos:], "-----")
		if idx < 0 {
			break
		}
		at := pos + idx
		if tok, ok := matchPEMAt(s, at); ok {
			tokens = append(tokens, tok)
			pos = tok.end
			continue
		}
		pos = at + 1
	}
	return tokens
}

func containsPEMDelimiter(s string) bool {
	return len(scanPEMTokens(s)) > 0
}

// applyPEMToken applies the unified bounded-stack PEM transitions shared by redactPEM,
// redactInlinePEMInternal, and advancePEMOverflowChunk.
func applyPEMToken(st *pemState, tok pemToken, allowClearUncertain bool) {
	if st.depthOverflowed {
		return
	}
	if !tok.isEnd {
		if len(st.activeLabels) >= pemMaxNestingDepth {
			st.depthOverflowed = true
			st.inPrivateKeyUncertain = true
			return
		}
		if len(st.activeLabels) > 0 {
			st.inPrivateKeyUncertain = true
		}
		st.activeLabels = append(st.activeLabels, tok.label)
		return
	}
	if len(st.activeLabels) > 0 {
		if st.activeLabels[len(st.activeLabels)-1] == tok.label {
			st.activeLabels = st.activeLabels[:len(st.activeLabels)-1]
		} else {
			st.inPrivateKeyUncertain = true
		}
		return
	}
	if allowClearUncertain && st.inPrivateKeyUncertain {
		st.inPrivateKeyUncertain = false
	}
}

func sha256Hex16(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:8])
}

// decodeJSONStrict decodes a single complete JSON object or array using json.Number so
// oversized numbers (e.g. 1e400) never fail JSON decoding and bypass key-aware scrubbing.
func decodeJSONStrict(raw string) (any, bool) {
	trimmed := strings.TrimSpace(raw)
	if len(trimmed) < 2 || (trimmed[0] != '{' && trimmed[0] != '[') {
		return nil, false
	}
	dec := json.NewDecoder(strings.NewReader(trimmed))
	dec.UseNumber()
	var val any
	if err := dec.Decode(&val); err != nil {
		return nil, false
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return nil, false
	}
	switch val.(type) {
	case map[string]any, []any:
		return val, true
	default:
		return nil, false
	}
}

// redactJSONValue is strictly pure and stateless; it never reads or mutates pemState.
func redactJSONValue(v any) any {
	return redactJSONValueWithMode(v, false)
}

func redactJSONValueWithMode(v any, preserveUnclosedPEM bool) any {
	switch x := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			if sensitiveJSONKeyRe.MatchString(k) {
				if preserveUnclosedPEM {
					out[k] = redactedSensitiveValueWithPEM(val)
				} else {
					out[k] = outputRedactedLiteral
				}
				continue
			}
			out[k] = redactJSONValueWithMode(val, preserveUnclosedPEM)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, item := range x {
			out[i] = redactJSONValueWithMode(item, preserveUnclosedPEM)
		}
		return out
	case string:
		return redactStatelessStringWithMode(x, preserveUnclosedPEM)
	default:
		return v
	}
}

func redactedSensitiveValueWithPEM(val any) string {
	var st pemState
	collectPEMStateFromValue(val, &st)
	if !st.inPrivateKey() && !st.inPrivateKeyUncertain {
		return outputRedactedLiteral
	}
	return outputRedactedLiteral + syntheticPEMMarkers(st)
}

func collectPEMStateFromValue(v any, st *pemState) {
	if st.depthOverflowed {
		return
	}
	switch x := v.(type) {
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			collectPEMStateFromValue(x[k], st)
			if st.depthOverflowed {
				return
			}
		}
	case []any:
		for _, item := range x {
			collectPEMStateFromValue(item, st)
			if st.depthOverflowed {
				return
			}
		}
	case string:
		if decoded, ok := decodeJSONStrict(x); ok {
			collectPEMStateFromValue(decoded, st)
			return
		}
		if strings.Contains(x, "\n") && strings.ContainsAny(x, "{[") {
			for _, line := range strings.Split(x, "\n") {
				if decoded, ok := decodeJSONStrict(line); ok {
					collectPEMStateFromValue(decoded, st)
				} else {
					for _, tok := range scanPEMTokens(line) {
						applyPEMToken(st, tok, false)
					}
				}
				if st.depthOverflowed {
					return
				}
			}
			return
		}
		for _, tok := range scanPEMTokens(x) {
			applyPEMToken(st, tok, false)
		}
	}
}

func syntheticPEMMarkers(st pemState) string {
	var b strings.Builder
	if st.depthOverflowed {
		for i := 0; i <= pemMaxNestingDepth; i++ {
			b.WriteString(pemBeginPrefix)
			b.WriteString(pemSuffix)
		}
		return b.String()
	}
	if len(st.activeLabels) > 0 {
		for _, label := range st.activeLabels {
			b.WriteString(pemBeginPrefix)
			b.WriteString(label)
			b.WriteString(pemSuffix)
		}
		if st.inPrivateKeyUncertain && len(st.activeLabels) == 1 {
			mismatch := "X "
			if st.activeLabels[0] == mismatch {
				mismatch = "Y "
			}
			b.WriteString(pemEndPrefix)
			b.WriteString(mismatch)
			b.WriteString(pemSuffix)
		}
		return b.String()
	}
	if st.inPrivateKeyUncertain {
		b.WriteString(pemBeginPrefix)
		b.WriteString(pemSuffix)
		b.WriteString(pemEndPrefix)
		b.WriteString("X ")
		b.WriteString(pemSuffix)
		b.WriteString(pemEndPrefix)
		b.WriteString(pemSuffix)
	}
	return b.String()
}

func tryScrubJSONStringWithMode(raw string, preserveUnclosedPEM bool) (string, bool) {
	parsed, ok := decodeJSONStrict(raw)
	if !ok {
		return "", false
	}
	scrubbed := redactJSONValueWithMode(parsed, preserveUnclosedPEM)
	b, err := json.Marshal(scrubbed)
	if err != nil {
		return outputRedactedLiteral, true
	}
	return string(b), true
}

// redactInlinePEMAndSecrets replaces complete inline PEM spans in a single O(N) pass using
// the unified bounded label stack so nested/interleaved BEGIN/END spans never leak the
// outer body, while leaving any unclosed, mismatched, or depth-overflowed trailing BEGIN
// verbatim for stateful Layer 3 redactPEM without letting core.RedactSecrets strip BEGIN.
func redactInlinePEMAndSecrets(s string) string {
	tokens := scanPEMTokens(s)
	if len(tokens) == 0 {
		return core.RedactSecrets(s)
	}
	var b strings.Builder
	var st pemState
	pos := 0
	spanStart := -1
	for _, tok := range tokens {
		if !st.inPrivateKey() {
			if tok.isEnd {
				continue
			}
			if tok.start > pos {
				b.WriteString(core.RedactSecrets(s[pos:tok.start]))
			}
			spanStart = tok.start
			applyPEMToken(&st, tok, false)
			continue
		}
		applyPEMToken(&st, tok, false)
		if !st.inPrivateKey() {
			b.WriteString(outputRedactedLiteral)
			pos = tok.end
			spanStart = -1
		}
	}
	if st.inPrivateKey() {
		// Unclosed, mismatched, or depth-overflowed BEGIN: leave verbatim for Layer 3
		// stateful redactPEM without letting core.RedactSecrets strip the BEGIN.
		b.WriteString(s[spanStart:])
	} else if pos < len(s) {
		b.WriteString(core.RedactSecrets(s[pos:]))
	}
	return b.String()
}

func redactStatelessString(s string) string {
	return redactStatelessStringWithMode(s, false)
}

func redactStatelessStringWithMode(s string, preserveUnclosedPEM bool) string {
	if s == "" {
		return ""
	}
	if scrubbed, ok := tryScrubJSONStringWithMode(s, preserveUnclosedPEM); ok {
		s = scrubbed
	}
	return redactInlinePEMAndSecrets(s)
}

// scrubEmbeddedJSONOnly runs Layer 2 JSON-in-string normalization (full string or per-line
// JSON objects/arrays) without stripping unclosed PEMs or mutating pemState.
func scrubEmbeddedJSONOnly(s string) string {
	return scrubEmbeddedJSONOnlyWithMode(s, false)
}

func scrubEmbeddedJSONOnlyWithMode(s string, preserveUnclosedPEM bool) string {
	if s == "" {
		return ""
	}
	if scrubbed, ok := tryScrubJSONStringWithMode(s, preserveUnclosedPEM); ok {
		return scrubbed
	}
	if strings.ContainsAny(s, "{[") {
		lines := strings.Split(s, "\n")
		changed := false
		for i, line := range lines {
			if scrubbed, ok := tryScrubJSONStringWithMode(line, preserveUnclosedPEM); ok {
				lines[i] = scrubbed
				changed = true
			}
		}
		if changed {
			return strings.Join(lines, "\n")
		}
	}
	return s
}

// redactTextStateless runs Layer 2 JSON-in-string scrubbing (full string or per-line JSON)
// followed by core.RedactSecrets, without mutating pemState.
func redactTextStateless(s string) string {
	if s == "" {
		return ""
	}
	return core.RedactSecrets(scrubEmbeddedJSONOnly(s))
}

// redactPEM applies the bounded-stack label-aware PEM and post-gap state machine
// (Spec §3.4 Layer 3) in a single O(N) forward pass with zero backtracking.
func redactPEM(s string, st *pemState) (string, bool) {
	if s == "" {
		return "", false
	}
	tokens := scanPEMTokens(s)
	var out strings.Builder
	hasCleanPrefix := false
	pos := 0
	idx := 0

	for {
		// Rule 2: inside an unclosed PEM private-key block (or depth-overflowed).
		if st.inPrivateKey() {
			for idx < len(tokens) && st.inPrivateKey() {
				applyPEMToken(st, tokens[idx], false)
				pos = tokens[idx].end
				idx++
			}
			if st.inPrivateKey() {
				out.WriteString(outputRedactedLiteral)
				return out.String(), false
			}
			if strings.TrimSpace(s[pos:]) == "" {
				out.WriteString(outputRedactedLiteral)
				return out.String(), false
			}
			if !st.inPrivateKeyUncertain {
				out.WriteString(outputRedactedLiteral)
				continue
			}
			// Closed with inPrivateKeyUncertain == true and non-empty remainder: enter Rule 3.
		}

		// Rule 3: post-gap / ambiguous uncertainty (!st.inPrivateKey() && st.inPrivateKeyUncertain).
		if st.inPrivateKeyUncertain {
			if idx < len(tokens) && tokens[idx].isEnd {
				// Very first remaining token is an unmatched leading END: clears uncertainty.
				applyPEMToken(st, tokens[idx], true)
				pos = tokens[idx].end
				idx++
				out.WriteString(outputRedactedLiteral)
				if strings.TrimSpace(s[pos:]) == "" {
					return out.String(), false
				}
				continue
			}
			// No unmatched leading END: withhold remainder, preserve uncertainty, and advance
			// st through all remaining tokens with the unified bounded stack transitions.
			for ; idx < len(tokens); idx++ {
				applyPEMToken(st, tokens[idx], false)
			}
			if !hasCleanPrefix {
				return outputWithheldAfterGapText, true
			}
			out.WriteString(outputWithheldAfterGapText)
			return out.String(), false
		}

		// Rule 4: clean state (!st.inPrivateKey() && !st.inPrivateKeyUncertain).
		for idx < len(tokens) && tokens[idx].isEnd {
			idx++
		}
		if idx >= len(tokens) {
			if pos < len(s) {
				out.WriteString(s[pos:])
			}
			return out.String(), false
		}
		if tokens[idx].start > pos {
			out.WriteString(s[pos:tokens[idx].start])
			hasCleanPrefix = true
		}
		applyPEMToken(st, tokens[idx], false)
		pos = tokens[idx].end
		idx++
	}
}

// advancePEMOverflowChunk scans buf in O(N) for PEM delimiters whose end > prevChunkEnd
// so markers split across 64 KiB chunks are processed exactly once. It never clears
// inPrivateKeyUncertain inside an overflow line (every >2 MiB line stays conservatively uncertain).
func advancePEMOverflowChunk(buf string, prevChunkEnd int, st *pemState) {
	for _, tok := range scanPEMTokens(buf) {
		if tok.end <= prevChunkEnd {
			continue
		}
		applyPEMToken(st, tok, false)
	}
}

// endsWithOmissionMarker reports whether the trailing <= 128-byte tail of an overflow line
// ends immediately (ignoring optional trailing '\r') with a jaxflow omission marker.
func endsWithOmissionMarker(tail string, running bool) bool {
	trimmed := strings.TrimRight(tail, "\r")
	if locs := omissionMarkerRe.FindAllStringIndex(trimmed, -1); len(locs) > 0 && locs[len(locs)-1][1] == len(trimmed) {
		return true
	}
	if !running {
		if locs := damagedOmissionRe.FindAllStringIndex(trimmed, -1); len(locs) > 0 && locs[len(locs)-1][1] == len(trimmed) {
			return true
		}
	}
	return false
}

// findOmissionMarker returns the earliest omission marker on line (when !running, earliest
// of intact vs damaged, tie-breaking on the longer/intact match).
func findOmissionMarker(line string, running bool) (start, end int, matched string, ok bool) {
	intact := omissionMarkerRe.FindStringIndex(line)
	var damaged []int
	if !running {
		damaged = damagedOmissionRe.FindStringIndex(line)
		if damaged != nil {
			for damaged[0] < damaged[1] {
				c := line[damaged[0]]
				if c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\f' && c != '\v' {
					break
				}
				damaged[0]++
			}
		}
	}
	var chosen []int
	isDamaged := false
	switch {
	case intact != nil && damaged != nil:
		if intact[0] < damaged[0] || (intact[0] == damaged[0] && intact[1] >= damaged[1]) {
			chosen = intact
		} else {
			chosen = damaged
			isDamaged = true
		}
	case intact != nil:
		chosen = intact
	case damaged != nil:
		chosen = damaged
		isDamaged = true
	default:
		return 0, 0, "", false
	}
	matched = line[chosen[0]:chosen[1]]
	if isDamaged && endsWithCanonicalAssign(line[:chosen[0]]) {
		matched = outputRedactedLiteral + " bytes omitted]"
	}
	return chosen[0], chosen[1], matched, true
}

func endsWithCanonicalAssign(line string) bool {
	trimmed := strings.TrimSpace(line)
	if trimmed == "" {
		return false
	}
	return canonicalAssignTailRe.MatchString(trimmed)
}
