package workflow

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	codexProjectTitleLimit  = 24
	codexProjectTitlePrefix = 21
	codexTitleByteCap       = 1024
	codexSessionByteCap     = 256
)

// GraphemeClusters approximates Intl.Segmenter grapheme clustering for the
// cases the Codex title rule needs: combining marks, variation selectors, emoji
// modifiers, ZWJ sequences, regional indicator pairs and CRLF.
func GraphemeClusters(s string) []string {
	out := make([]string, 0, len(s))
	joinNext := false
	prevRegional := false
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		part := s[i : i+size]
		i += size
		startNew := len(out) == 0
		if !startNew {
			switch {
			case joinNext:
				startNew = false
			case r == '\n' && trailingRune(out[len(out)-1]) == '\r':
				startNew = false
			case isCombiningMark(r), isVariationSelector(r), isEmojiModifier(r), r == 0x200d:
				startNew = false
			case isRegionalIndicator(r):
				startNew = !prevRegional
			default:
				startNew = true
			}
		}
		if startNew {
			out = append(out, part)
		} else {
			out[len(out)-1] += part
		}
		joinNext = r == 0x200d
		if isRegionalIndicator(r) {
			prevRegional = startNew
		} else {
			prevRegional = false
		}
	}
	return out
}

func trailingRune(s string) rune {
	r, _ := utf8.DecodeLastRuneInString(s)
	return r
}

func isCombiningMark(r rune) bool {
	return unicode.Is(unicode.Mn, r) || unicode.Is(unicode.Mc, r)
}

func isVariationSelector(r rune) bool { return r >= 0xFE00 && r <= 0xFE0F }

func isEmojiModifier(r rune) bool { return r >= 0x1F3FB && r <= 0x1F3FF }

func isRegionalIndicator(r rune) bool { return r >= 0x1F1E6 && r <= 0x1F1FF }

func projectTitle(owner string) string {
	parts := GraphemeClusters(owner)
	if len(parts) <= codexProjectTitleLimit {
		return owner
	}
	out := ""
	for _, part := range parts[:codexProjectTitlePrefix] {
		out += part
	}
	return out + "..."
}

func hasControlByte(value string) bool {
	for _, r := range value {
		if r <= 0x1f || r == 0x7f {
			return true
		}
	}
	return false
}

func boundedCodexTitle(value string) bool {
	return value != "" && len(value) <= codexTitleByteCap && !hasControlByte(value)
}

func boundedCodexSession(value string) bool {
	return value != "" && len(value) <= codexSessionByteCap && !hasControlByte(value)
}

// CodexTerminalBindings is the ONE rule binding a native Codex thread to its
// existing physical tmux pane, mirroring src/server/collectors/codex-tmux.ts.
func CodexTerminalBindings(snapshot *core.CodexSnapshot, rows []core.CodexTerminalObservation) map[string]core.CodexTerminalBinding {
	result := make(map[string]core.CodexTerminalBinding)
	if snapshot == nil || !snapshot.Ok || snapshot.Truncated || snapshot.LoadedThreadIDs == nil {
		return result
	}
	ids := snapshot.LoadedThreadIDs
	seen := make(map[string]struct{}, len(ids))
	for _, id := range ids {
		if !core.UUIDRe.MatchString(id) {
			return result
		}
		if _, dup := seen[id]; dup {
			return result
		}
		seen[id] = struct{}{}
	}
	if len(rows) == 0 {
		return result
	}
	incarnations := make(map[string]struct{})
	for _, row := range rows {
		incarnations[row.TmuxIncarnation] = struct{}{}
	}
	if len(incarnations) != 1 || !core.IncarnationRe.MatchString(rows[0].TmuxIncarnation) {
		return result
	}
	paneCounts := make(map[string]int)
	for _, row := range rows {
		paneCounts[row.Pane]++
	}
	candidates := make(map[string][]core.CodexTerminalBinding)
	for _, row := range rows {
		if !row.Eligible || row.Dead || paneCounts[row.Pane] != 1 || !core.PaneRe.MatchString(row.Pane) || !IsCodexCommand(row.Command) {
			continue
		}
		if !boundedCodexSession(row.Session) || !boundedCodexTitle(row.Title) {
			continue
		}
		parts := strings.Split(row.Title, " | ")
		if len(parts) < 2 {
			continue
		}
		segment := parts[len(parts)-1]
		matches := make([]string, 0, 1)
		for _, id := range ids {
			if segment == id || segment == id[:29]+"..." {
				matches = append(matches, id)
			}
		}
		if len(matches) != 1 {
			continue
		}
		id := matches[0]
		roots := make([]core.CodexThread, 0, 1)
		for _, thread := range snapshot.Threads {
			if thread.ThreadID == id {
				roots = append(roots, thread)
			}
		}
		if len(roots) != 1 {
			continue
		}
		root := roots[0]
		if root.Owner == nil || *root.Owner == "" || !isCodexThreadSource(root.Source) || !isCodexThreadStatus(root.Status) {
			continue
		}
		if parts[len(parts)-2] != projectTitle(*root.Owner) {
			continue
		}
		candidates[id] = append(candidates[id], core.CodexTerminalBinding{
			Project: *root.Owner,
			Terminal: core.CodexTerminal{
				Pane:            row.Pane,
				TmuxIncarnation: row.TmuxIncarnation,
				Session:         row.Session,
			},
		})
	}
	for id, bindings := range candidates {
		if len(bindings) == 1 {
			result[id] = bindings[0]
		}
	}
	return result
}

func isCodexThreadSource(source string) bool {
	return source == "cli" || source == "vscode" || source == "appServer"
}

func isCodexThreadStatus(status string) bool {
	return status == "active" || status == "idle"
}
