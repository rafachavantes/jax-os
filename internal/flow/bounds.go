package flow

import (
	"strings"
	"unicode/utf8"
)

// flatBound mirrors jaxflow_run._bound: control characters become spaces, then the
// first `limit` code points are kept.
func flatBound(text string, limit int) string {
	cleaned := strings.Map(func(r rune) rune {
		if r < 32 {
			return ' '
		}
		return r
	}, text)
	runes := []rune(cleaned)
	if len(runes) > limit {
		runes = runes[:limit]
	}
	return string(runes)
}

func flatBoundBytes(text string, limit int) string {
	cleaned := strings.Map(func(r rune) rune {
		if r < 32 {
			return ' '
		}
		return r
	}, text)
	if len(cleaned) <= limit {
		return cleaned
	}
	cut := cleaned[:limit]
	for len(cut) > 0 && !utf8.ValidString(cut) {
		cut = cut[:len(cut)-1]
	}
	return cut
}

func flattenDiagnostic(text string) string {
	cleaned := strings.Map(func(r rune) rune {
		if r < 32 {
			return ' '
		}
		return r
	}, text)
	return strings.Join(strings.Fields(cleaned), " ")
}
