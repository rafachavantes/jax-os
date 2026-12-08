package update

import (
	"regexp"
	"strings"
)

// Canonical strict SemVer 2.0 grammar (Spec §3.1): no leading zeros in core
// numbers or numeric prerelease identifiers, no empty segments.
var (
	strictSemVerTokenRe = regexp.MustCompile(`^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(\.(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$`)
	strictReleaseTagRe  = regexp.MustCompile(`^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(\.(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?$`)
)

// SemVer keeps numeric components as strings so arbitrarily long identifiers
// compare exactly without integer overflow.
type SemVer struct {
	Major      string
	Minor      string
	Patch      string
	Prerelease []string
	Build      []string
}

// ParseSemVer accepts the full-token grammar (optional leading v, optional
// -prerelease and +build metadata) and rejects anything else.
func ParseSemVer(raw string) (SemVer, bool) {
	if !strictSemVerTokenRe.MatchString(raw) {
		return SemVer{}, false
	}
	token := strings.TrimPrefix(raw, "v")
	var build []string
	if idx := strings.IndexByte(token, '+'); idx >= 0 {
		build = strings.Split(token[idx+1:], ".")
		token = token[:idx]
	}
	core := token
	var pre []string
	if idx := strings.IndexByte(core, '-'); idx >= 0 {
		pre = strings.Split(core[idx+1:], ".")
		core = core[:idx]
	}
	parts := strings.Split(core, ".")
	if len(parts) != 3 {
		return SemVer{}, false
	}
	return SemVer{Major: parts[0], Minor: parts[1], Patch: parts[2], Prerelease: pre, Build: build}, true
}

// IsValidReleaseTag reports whether tag is a strict v-prefixed release tag
// (mandatory v, no build metadata).
func IsValidReleaseTag(tag string) bool {
	return strictReleaseTagRe.MatchString(tag)
}

// ExtractCLIVersion takes the first non-empty line's whitespace-delimited
// tokens and returns the first token whose entire value is strict SemVer.
func ExtractCLIVersion(output string) (SemVer, bool) {
	for _, line := range strings.Split(output, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		for _, token := range strings.Fields(line) {
			if semver, ok := ParseSemVer(token); ok {
				return semver, true
			}
		}
		return SemVer{}, false
	}
	return SemVer{}, false
}

// CompareSemVer implements SemVer 2.0 precedence (build metadata ignored).
func CompareSemVer(a, b SemVer) int {
	if c := compareNumeric(a.Major, b.Major); c != 0 {
		return c
	}
	if c := compareNumeric(a.Minor, b.Minor); c != 0 {
		return c
	}
	if c := compareNumeric(a.Patch, b.Patch); c != 0 {
		return c
	}
	return comparePrerelease(a.Prerelease, b.Prerelease)
}

func compareNumeric(a, b string) int {
	if len(a) != len(b) {
		if len(a) < len(b) {
			return -1
		}
		return 1
	}
	if a == b {
		return 0
	}
	if a < b {
		return -1
	}
	return 1
}

func comparePrerelease(a, b []string) int {
	if len(a) == 0 && len(b) == 0 {
		return 0
	}
	if len(a) == 0 {
		return 1
	}
	if len(b) == 0 {
		return -1
	}
	for i := 0; i < len(a) && i < len(b); i++ {
		x, y := a[i], b[i]
		xNum, yNum := isNumericIdentifier(x), isNumericIdentifier(y)
		switch {
		case xNum && yNum:
			if c := compareNumeric(x, y); c != 0 {
				return c
			}
		case xNum:
			return -1
		case yNum:
			return 1
		default:
			if x != y {
				if x < y {
					return -1
				}
				return 1
			}
		}
	}
	if len(a) < len(b) {
		return -1
	}
	if len(a) > len(b) {
		return 1
	}
	return 0
}

func isNumericIdentifier(value string) bool {
	if value == "" {
		return false
	}
	for _, r := range value {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// Normalized renders the version without leading v, preserving prerelease and
// omitting build metadata.
func (v SemVer) Normalized() string {
	out := v.Major + "." + v.Minor + "." + v.Patch
	if len(v.Prerelease) > 0 {
		out += "-" + strings.Join(v.Prerelease, ".")
	}
	return out
}
