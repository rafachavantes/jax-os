package core

import (
	"regexp"
	"strings"
)

// jsWS is the ECMAScript whitespace character-class body (WhiteSpace +
// LineTerminator). Go RE2's \s is ASCII-only, so every pattern that mirrors a
// JS \s interpolates this set instead.
const jsWS = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"

// IsJSWhitespace reports whether r is ECMAScript whitespace.
func IsJSWhitespace(r rune) bool {
	switch r {
	case '\t', '\n', '\v', '\f', '\r', ' ',
		'\u00a0', '\u1680',
		'\u2028', '\u2029', '\u202f', '\u205f', '\u3000', '\ufeff':
		return true
	}
	return r >= '\u2000' && r <= '\u200a'
}

// TrimJSWhitespace trims exactly the ECMAScript whitespace set, never
// strings.TrimSpace (which also trims \u0085 and other Go-only runes).
func TrimJSWhitespace(s string) string {
	return strings.TrimFunc(s, IsJSWhitespace)
}

// UTF16Len matches JS String.prototype.length (surrogate pairs count as 2).
func UTF16Len(s string) int {
	n := 0
	for _, r := range s {
		if r > 0xFFFF {
			n += 2
		} else {
			n++
		}
	}
	return n
}

var (
	privateKeyRe = regexp.MustCompile(`(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----`)
	secretRe     = regexp.MustCompile(`(?i)\b((?:api[_-]?key|token|password|secret|[a-z][a-z0-9_-]*(?:api[_-]?key|token|password|secret)[a-z0-9_-]*))[` + jsWS + `]*([:=])[` + jsWS + `]*([^` + jsWS + `,;]+)`)
	bearerRe     = regexp.MustCompile(`(?i)\b(authorization[` + jsWS + `]*:[` + jsWS + `]*bearer[` + jsWS + `]+)([^` + jsWS + `,;]+)`)
	cookieRe     = regexp.MustCompile(`(?i)\b((?:cookie[` + jsWS + `]*:[` + jsWS + `]*)?(?:session|sessionid|sid)[` + jsWS + `]*=[` + jsWS + `]*)([^;` + jsWS + `,]+)`)
	rawKeyRe     = regexp.MustCompile(`\b(?:AIza[A-Za-z0-9_-]{35}|sk-[A-Za-z0-9_-]{20,})\b`)
	jwtRe        = regexp.MustCompile(`\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b`)
	credURLRe    = regexp.MustCompile(`\b[a-zA-Z][a-zA-Z0-9+.-]*://[^` + jsWS + `/@:]+:[^` + jsWS + `/@]+@`)
	providerRe   = regexp.MustCompile(`\b(?:AKIA[0-9A-Z]{16}|(?:ghp_|gho_|ghu_|ghs_|github_pat_|xox[baprs]-|npm_)[A-Za-z0-9_-]{10,})\b`)
	genericKeyRe = regexp.MustCompile(`(?i)\b([a-z][a-z0-9_-]*[_-](?:key|secret|credential))[` + jsWS + `]*([:=])[` + jsWS + `]*([^` + jsWS + `,;]+)`)
)

// RedactSecrets applies the same nine patterns, in the same order, as
// src/server/collectors/redact.ts.
func RedactSecrets(text string) string {
	t := privateKeyRe.ReplaceAllString(text, "[REDACTED]")
	t = secretRe.ReplaceAllString(t, "$1$2[REDACTED]")
	t = bearerRe.ReplaceAllString(t, "$1[REDACTED]")
	t = cookieRe.ReplaceAllString(t, "$1[REDACTED]")
	t = rawKeyRe.ReplaceAllString(t, "[REDACTED]")
	t = jwtRe.ReplaceAllString(t, "[REDACTED]")
	t = credURLRe.ReplaceAllString(t, "[REDACTED@]")
	t = providerRe.ReplaceAllString(t, "[REDACTED]")

	// Pattern 9 only redacts values of >= 8 UTF-16 code units; index-based
	// replacement keeps shorter values untouched.
	matches := genericKeyRe.FindAllStringSubmatchIndex(t, -1)
	if len(matches) == 0 {
		return t
	}
	var b strings.Builder
	last := 0
	for _, m := range matches {
		b.WriteString(t[last:m[0]])
		value := t[m[6]:m[7]]
		if UTF16Len(value) >= 8 {
			b.WriteString(t[m[2]:m[3]])
			b.WriteString(t[m[4]:m[5]])
			b.WriteString("[REDACTED]")
		} else {
			b.WriteString(t[m[0]:m[1]])
		}
		last = m[1]
	}
	b.WriteString(t[last:])
	return b.String()
}
