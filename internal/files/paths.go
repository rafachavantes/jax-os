package files

import (
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// Root identifies one of the two allowlisted file roots.
type Root string

const (
	RootRepos Root = "repos"
	RootVault Root = "vault"
)

// Roots carries the resolved dynamic root paths for one request.
type Roots struct {
	Repos string
	Vault *string
}

// ScopeKind is the search/index scope selector.
type ScopeKind string

const (
	ScopeAll       ScopeKind = "all"
	ScopeVault     ScopeKind = "vault"
	ScopeRepo      ScopeKind = "repo"
	ScopeReposOnly ScopeKind = "reposOnly"
)

// Scope is a parsed search/index scope.
type Scope struct {
	Kind ScopeKind
	Name string
}

// Excludes lists directory names never listed or walked.
var Excludes = map[string]struct{}{
	"node_modules": {},
	".git":         {},
	".next":        {},
	"dist":         {},
	"build":        {},
	".jax-trash":   {},
}

// SensitiveBasenameRe matches paths whose basename must never reach a ZIP or a
// content search (case-insensitive, mirrors src/server/collectors/files.ts).
var SensitiveBasenameRe = regexp.MustCompile(`(?i)^\.env(\..+)?$|\.(pem|key|p12|pfx|jks)$|^id_rsa|^id_ed25519|^credentials|^secrets`)

var (
	ErrOutsideAllowlist = errors.New("outside allowlist")
	ErrBadName          = errors.New("bad name")
	ErrSymlinkSource    = errors.New("symlink source")
	ErrDestExists       = errors.New("destination exists")
	ErrChangedOnDisk    = errors.New("changed on disk")
	ErrTooLarge         = errors.New("too large")
	ErrDisabled         = errors.New("disabled")
)

// RejectedError is a deliberate, user-visible refusal from the files layer.
type RejectedError struct {
	Message string
}

func (e *RejectedError) Error() string { return e.Message }

// IsValidRoot reports whether raw names one of the allowlisted roots.
func IsValidRoot(raw string) bool {
	return raw == string(RootRepos) || raw == string(RootVault)
}

// GateVaultRoot reports whether a vault-root request must be refused.
func GateVaultRoot(root Root, vaultUsable bool) bool {
	return root == RootVault && !vaultUsable
}

// GateVaultScope refuses the vault scope and narrows all to repos-only when
// the vault is unusable. The second result is false for a refusal.
func GateVaultScope(scope Scope, vaultUsable bool) (Scope, bool) {
	if vaultUsable {
		return scope, true
	}
	if scope.Kind == ScopeVault {
		return scope, false
	}
	if scope.Kind == ScopeAll {
		return Scope{Kind: ScopeReposOnly}, true
	}
	return scope, true
}

// ValidRel bounds a root-relative path: at most 4096 UTF-8 bytes, no NUL, and
// non-empty unless allowEmpty.
func ValidRel(s string, allowEmpty bool) bool {
	if len(s) > 4096 || strings.ContainsRune(s, 0) {
		return false
	}
	return allowEmpty || s != ""
}

// ValidBasename bounds a single path component: 1..255 UTF-8 bytes, no "/",
// no "..", no NUL.
func ValidBasename(s string) bool {
	if s == "" || len(s) > 255 || strings.Contains(s, "/") || strings.Contains(s, "..") || strings.ContainsRune(s, 0) {
		return false
	}
	return true
}

// StrictRel rejects traversal-shaped relative paths lexically: NUL, backslash,
// a leading slash, and empty/"."/".." segments.
func StrictRel(s string, allowEmpty bool) bool {
	if strings.ContainsRune(s, 0) || strings.Contains(s, "\\") || strings.HasPrefix(s, "/") {
		return false
	}
	if s == "" {
		return allowEmpty
	}
	for _, segment := range strings.Split(s, "/") {
		if segment == "" || segment == "." || segment == ".." {
			return false
		}
	}
	return true
}

// ParseScope parses the scope selector and validates repo:<name> against the
// immediate non-symlink, non-excluded directories of reposDir.
func ParseScope(raw, reposDir string) (Scope, bool) {
	if raw == "" || raw == "all" {
		return Scope{Kind: ScopeAll}, true
	}
	if raw == "vault" {
		return Scope{Kind: ScopeVault}, true
	}
	if !strings.HasPrefix(raw, "repo:") {
		return Scope{}, false
	}
	name := strings.TrimPrefix(raw, "repo:")
	if name == "" || strings.Contains(name, "/") || strings.Contains(name, "\\") || name == "." || name == ".." {
		return Scope{}, false
	}
	entries, err := os.ReadDir(reposDir)
	if err != nil {
		return Scope{}, false
	}
	for _, entry := range entries {
		if entry.Name() != name || entry.Type()&os.ModeSymlink != 0 || !entry.IsDir() {
			continue
		}
		if _, excluded := Excludes[name]; excluded {
			return Scope{}, false
		}
		return Scope{Kind: ScopeRepo, Name: name}, true
	}
	return Scope{}, false
}

// ResolveWithin canonicalizes base+rel and requires the result to stay inside
// the canonical base. A symlink or ".." escape returns ErrOutsideAllowlist.
func ResolveWithin(base, rel string) (string, error) {
	canonBase, err := filepath.EvalSymlinks(base)
	if err != nil {
		return "", err
	}
	canon, err := filepath.EvalSymlinks(filepath.Join(base, rel))
	if err != nil {
		return "", err
	}
	if canon != canonBase && !strings.HasPrefix(canon, canonBase+string(filepath.Separator)) {
		return "", ErrOutsideAllowlist
	}
	return canon, nil
}

// RelativeWithin is the inverse containment check: it returns the
// root-relative path only when absPath canonicalizes inside base.
func RelativeWithin(base, absPath string) (string, bool) {
	canonBase, err := filepath.EvalSymlinks(base)
	if err != nil {
		return "", false
	}
	canon, err := filepath.EvalSymlinks(absPath)
	if err != nil {
		return "", false
	}
	if canon == canonBase {
		return "", true
	}
	prefix := canonBase + string(filepath.Separator)
	if !strings.HasPrefix(canon, prefix) {
		return "", false
	}
	return strings.TrimPrefix(canon, prefix), true
}

// IsExcludedRel reports whether any slash-separated segment is an excluded
// directory name or a sensitive basename.
func IsExcludedRel(rel string) bool {
	for _, segment := range strings.Split(rel, "/") {
		if _, excluded := Excludes[segment]; excluded {
			return true
		}
		if SensitiveBasenameRe.MatchString(segment) {
			return true
		}
	}
	return false
}

// HasExcludedOrSensitiveSegment is the shared lexical check for ZIP planning
// and content-search post-filtering.
func HasExcludedOrSensitiveSegment(rel string) bool {
	return IsExcludedRel(rel)
}
