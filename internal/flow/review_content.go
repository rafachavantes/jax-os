package flow

import (
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/core"
)

// maxReviewSourceBytes caps the committed blob inspected in a pinned diff.
const maxReviewSourceBytes = 1 << 20

var reviewSourceSuffixes = []string{
	".py", ".pyi", ".go", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
	".rs", ".java", ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".rb", ".php",
	".sh", ".swift", ".kt", ".kts",
}

var reviewSensitiveNames = []string{
	"password", "secret", "token", "credential", "credentials", "apikey",
}

// shortcut: this is lexical screening, not language parsing. A parser is only
// warranted if the agreed policy later expands beyond this bounded rule.
var (
	reviewAssignRe  = regexp.MustCompile(`(?i)(?:\b([a-z0-9_-]+)|["']([a-z0-9_-]+)["']\s*\]?)(?::[ \t]*[a-z_][a-z0-9_.\[\], |]*)?[ \t]*(?::=|=|:)[ \t]*`)
	reviewLiteralRe = regexp.MustCompile(`(?i)^(?:br|rb|fr|rf|r|u|b|f)?(?:"""[\s\S]+?"""|'''[\s\S]+?'''|"[^"\r\n]+"|'[^'\r\n]+')`)
	// An empty triple-quoted literal: without this check its closing quotes would
	// be read as content and the match would run on to the next docstring.
	reviewEmptyTripleRe = regexp.MustCompile(`(?i)^(?:br|rb|fr|rf|r|u|b|f)?(?:""""""|'''''')`)
)

const zeroReviewOID = "0000000000000000000000000000000000000000"

type reviewDiffSide struct {
	present bool
	mode    string
	oid     string
}

type reviewDiffEntry struct {
	index int
	path  string
	base  reviewDiffSide
	head  reviewDiffSide
}

const (
	reviewPathAllow = iota
	reviewPathBlocked
	reviewPathUnsupported
	reviewPathInspect
)

func validReviewMode(mode string) bool {
	if len(mode) != 6 {
		return false
	}
	for i := 0; i < len(mode); i++ {
		if mode[i] < '0' || mode[i] > '7' {
			return false
		}
	}
	return true
}

func validReviewOID(oid string) bool {
	if len(oid) != 40 {
		return false
	}
	for i := 0; i < len(oid); i++ {
		c := oid[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

func parseRawReviewEntry(header, path string) (reviewDiffEntry, bool) {
	if path == "" || !strings.HasPrefix(header, ":") {
		return reviewDiffEntry{}, false
	}
	parts := strings.Split(header[1:], " ")
	if len(parts) != 5 {
		return reviewDiffEntry{}, false
	}
	oldMode, newMode, oldOID, newOID, status := parts[0], parts[1], parts[2], parts[3], parts[4]
	if !validReviewMode(oldMode) || !validReviewMode(newMode) || !validReviewOID(oldOID) || !validReviewOID(newOID) {
		return reviewDiffEntry{}, false
	}
	if status != "A" && status != "D" && status != "M" && status != "T" {
		return reviewDiffEntry{}, false
	}
	baseAbsent := oldMode == "000000"
	headAbsent := newMode == "000000"
	if baseAbsent != (oldOID == zeroReviewOID) || headAbsent != (newOID == zeroReviewOID) {
		return reviewDiffEntry{}, false
	}
	switch status {
	case "A":
		if !baseAbsent || headAbsent {
			return reviewDiffEntry{}, false
		}
	case "D":
		if baseAbsent || !headAbsent {
			return reviewDiffEntry{}, false
		}
	default:
		if baseAbsent || headAbsent {
			return reviewDiffEntry{}, false
		}
	}
	return reviewDiffEntry{
		path: path,
		base: reviewDiffSide{present: !baseAbsent, mode: oldMode, oid: oldOID},
		head: reviewDiffSide{present: !headAbsent, mode: newMode, oid: newOID},
	}, true
}

func parseRawReviewDiff(out string) ([]reviewDiffEntry, bool) {
	if out == "" {
		return nil, true
	}
	if !strings.HasSuffix(out, "\x00") {
		return nil, false
	}
	fields := strings.Split(out[:len(out)-1], "\x00")
	if len(fields) == 0 || len(fields)%2 != 0 {
		return nil, false
	}
	entries := make([]reviewDiffEntry, 0, len(fields)/2)
	for i := 0; i < len(fields); i += 2 {
		entry, ok := parseRawReviewEntry(fields[i], fields[i+1])
		if !ok {
			return nil, false
		}
		entry.index = i/2 + 1
		entries = append(entries, entry)
	}
	return entries, true
}

func reviewSourceSuffix(name string) bool {
	for _, suffix := range reviewSourceSuffixes {
		if strings.HasSuffix(name, suffix) {
			return true
		}
	}
	return false
}

func classifyReviewPath(path, mode string) int {
	base := strings.ToLower(filepath.Base(path))
	if publicEnvTemplates[base] {
		return reviewPathAllow
	}
	if strings.HasPrefix(base, ".env") {
		return reviewPathBlocked
	}
	for _, suffix := range secretSuffixes {
		if strings.HasSuffix(base, suffix) {
			return reviewPathBlocked
		}
	}
	if strings.HasPrefix(base, "id_rsa") || strings.HasPrefix(base, "id_ed25519") {
		return reviewPathBlocked
	}
	if !strings.Contains(base, "credentials") && !strings.Contains(base, "secret") {
		return reviewPathAllow
	}
	if mode != "100644" && mode != "100755" {
		return reviewPathBlocked
	}
	if !reviewSourceSuffix(base) {
		return reviewPathUnsupported
	}
	return reviewPathInspect
}

func sensitiveReviewName(raw string) bool {
	name := strings.NewReplacer("_", "", "-", "").Replace(strings.ToLower(raw))
	for _, sensitive := range reviewSensitiveNames {
		if name == sensitive || strings.HasSuffix(name, sensitive) {
			return true
		}
	}
	return false
}

func hasReviewSecret(text string) bool {
	if core.HasRecognizedSecret(text) {
		return true
	}
	for pos := 0; pos < len(text); {
		match := reviewAssignRe.FindStringSubmatchIndex(text[pos:])
		if match == nil {
			return false
		}
		nameStart, nameEnd := match[2], match[3]
		if nameStart < 0 {
			nameStart, nameEnd = match[4], match[5]
		}
		value := text[pos+match[1]:]
		if sensitiveReviewName(text[pos+nameStart:pos+nameEnd]) &&
			!reviewEmptyTripleRe.MatchString(value) && reviewLiteralRe.MatchString(value) {
			return true
		}
		// Resume right after the name, not after the whole match: the optional
		// annotation can swallow the next candidate (`{ key: token = "x" }`).
		pos += nameEnd
	}
	return false
}

func readReviewSource(e *Env, worktree, oid string) (string, bool) {
	sizeResult := e.run([]string{"git", "cat-file", "-s", oid}, worktree)
	if sizeResult.Code != 0 {
		return "", false
	}
	sizeText := strings.TrimSpace(sizeResult.Stdout)
	if sizeText == "" {
		return "", false
	}
	for i := 0; i < len(sizeText); i++ {
		if sizeText[i] < '0' || sizeText[i] > '9' {
			return "", false
		}
	}
	size, err := strconv.Atoi(sizeText)
	if err != nil || size > maxReviewSourceBytes {
		return "", false
	}
	blob := e.run([]string{"git", "cat-file", "blob", oid}, worktree)
	if blob.Code != 0 || len(blob.Stdout) != size {
		return "", false
	}
	if !utf8.ValidString(blob.Stdout) || strings.IndexByte(blob.Stdout, 0) >= 0 {
		return "", false
	}
	return blob.Stdout, true
}

func diffRefusalHint(cause, action string, entry int, side string) string {
	reproduce := "reproduce with `git diff --raw -z --no-renames --no-abbrev <base> <head>` using the pinned review SHAs"
	if entry > 0 {
		where := "diff entry " + strconv.Itoa(entry)
		if side != "" {
			where += " (" + side + " side)"
		}
		return cause + " at " + where + "; " + action + "; " + reproduce
	}
	return cause + "; " + action + "; " + reproduce
}

func checkDiffSecrets(e *Env, worktree, baseSHA, headSHA string) error {
	diff := e.run([]string{"git", "diff", "--raw", "-z", "--no-renames", "--no-abbrev", baseSHA, headSHA}, worktree)
	if diff.Code != 0 {
		return Refuse("diff-read-failed", diffRefusalHint(
			"the pinned diff inventory could not be read",
			"verify both pinned commits exist in the worktree", 0, ""))
	}
	entries, ok := parseRawReviewDiff(diff.Stdout)
	if !ok {
		return Refuse("diff-read-failed", diffRefusalHint(
			"the pinned diff inventory was malformed",
			"verify both pinned commits exist in the worktree", 0, ""))
	}
	inspected := map[string]bool{}
	for _, entry := range entries {
		sides := []struct {
			name string
			side reviewDiffSide
		}{{"base", entry.base}, {"head", entry.head}}
		for _, current := range sides {
			if !current.side.present {
				continue
			}
			switch classifyReviewPath(entry.path, current.side.mode) {
			case reviewPathAllow:
				continue
			case reviewPathBlocked:
				return Refuse("secret-detected", diffRefusalHint(
					"a credential store, key file or non-regular credential-named path is in the reviewed range",
					"remove it or split the review range", entry.index, current.name))
			case reviewPathUnsupported:
				return Refuse("secret-detected", diffRefusalHint(
					"a credential-named file has an unsupported (non-source) extension",
					"give legitimate source a conventional source name or split the review range", entry.index, current.name))
			}
			secret, cached := inspected[current.side.oid]
			if !cached {
				text, readOK := readReviewSource(e, worktree, current.side.oid)
				if !readOK {
					return Refuse("secret-check-unavailable", diffRefusalHint(
						"a credential-named source file could not be inspected safely",
						"verify the pinned objects are present, or split the review range", entry.index, current.name))
				}
				secret = hasReviewSecret(text)
				inspected[current.side.oid] = secret
			}
			if secret {
				return Refuse("secret-detected", diffRefusalHint(
					"recognized credential material is in a credential-named source file",
					"remove the material or split the review range", entry.index, current.name))
			}
		}
	}
	return nil
}
