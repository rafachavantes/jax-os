package core

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"golang.org/x/sys/unix"
)

// MaskedLine is one policy line with fenced, commented and blockquoted spans
// masked away. Offset is the byte offset of the line start in the source text.
type MaskedLine struct {
	Offset int
	Line   string
	Active bool
}

const maxPolicyBytes = 1 << 20

var (
	ErrPolicyOutsideAllowlist = errors.New("policy path outside allowlist")
	ErrPolicyInvalid          = errors.New("policy file invalid or unreadable")
	ErrPolicyTooLarge         = errors.New("policy file exceeds maximum size")
)

var profileNameRe = regexp.MustCompile(`^[a-z0-9]+(?:-[a-z0-9]+)*$`)

var deployPolicyHeadingRe = regexp.MustCompile(`(?i)^##[ \t]+Deploy policy$`)

var level1Or2HeadingRe = regexp.MustCompile(`^#{1,2}[ \t]+`)

var activePresetLineRe = regexp.MustCompile("^\\*\\*Preset: `([a-z0-9]+(?:-[a-z0-9]+)*)`\\*\\*")

// MaskedPolicyLines masks fenced code blocks (closing only on the same fence
// character of at least the opening length), multi-line HTML comments, and
// blockquote lines.
func MaskedPolicyLines(text string) []MaskedLine {
	var out []MaskedLine
	var fenceChar byte
	fenceLen := 0
	inComment := false
	offset := 0
	remaining := text
	for len(remaining) > 0 {
		var raw string
		if idx := strings.IndexByte(remaining, '\n'); idx >= 0 {
			raw = remaining[:idx+1]
			remaining = remaining[idx+1:]
		} else {
			raw = remaining
			remaining = ""
		}
		line := strings.TrimRight(raw, "\r\n")
		stripped := strings.TrimSpace(line)
		masked := MaskedLine{Offset: offset, Line: line, Active: true}
		switch {
		case fenceLen > 0:
			masked.Active = false
			if closesFence(stripped, fenceChar, fenceLen) {
				fenceChar = 0
				fenceLen = 0
			}
		case inComment:
			var visible strings.Builder
			started := true
			saw := false
			scanCommentSpans(line, &inComment, &started, &saw, &visible)
			masked.Line = visible.String()
			masked.Active = strings.TrimSpace(masked.Line) != ""
		default:
			if n, ch := openingFence(stripped); n >= 3 {
				masked.Active = false
				fenceChar = ch
				fenceLen = n
			} else if strings.HasPrefix(stripped, ">") {
				masked.Active = false
			} else {
				started := false
				saw := false
				var visible strings.Builder
				scanCommentSpans(line, &inComment, &started, &saw, &visible)
				if started || saw {
					masked.Line = visible.String()
					masked.Active = strings.TrimSpace(masked.Line) != ""
				}
			}
		}
		out = append(out, masked)
		offset += len(raw)
	}
	return out
}

func openingFence(stripped string) (int, byte) {
	if stripped == "" {
		return 0, 0
	}
	ch := stripped[0]
	if ch != '`' && ch != '~' {
		return 0, 0
	}
	n := 0
	for n < len(stripped) && stripped[n] == ch {
		n++
	}
	if n < 3 {
		return 0, 0
	}
	if ch == '`' && strings.ContainsRune(stripped[n:], '`') {
		return 0, 0
	}
	return n, ch
}

func closesFence(stripped string, ch byte, minLen int) bool {
	n := 0
	for n < len(stripped) && stripped[n] == ch {
		n++
	}
	return n >= minLen && n == len(stripped)
}

func scanCommentSpans(line string, inComment, startedInComment, sawComment *bool, visible *strings.Builder) {
	pos := 0
	for pos <= len(line) {
		if *inComment {
			idx := strings.Index(line[pos:], "-->")
			if idx < 0 {
				return
			}
			pos += idx + 3
			*inComment = false
			continue
		}
		idx := strings.Index(line[pos:], "<!--")
		if idx < 0 {
			visible.WriteString(line[pos:])
			return
		}
		visible.WriteString(line[pos : pos+idx])
		*sawComment = true
		pos += idx + 4
		*inComment = true
	}
}

// ActiveDeployPolicyPresets returns every active preset declared inside an
// exact `## Deploy policy` section.
func ActiveDeployPolicyPresets(text string) []string {
	var presets []string
	inSection := false
	for _, masked := range MaskedPolicyLines(text) {
		if !masked.Active {
			continue
		}
		trimmed := strings.TrimSpace(masked.Line)
		if deployPolicyHeadingRe.MatchString(trimmed) {
			inSection = true
			continue
		}
		if inSection && level1Or2HeadingRe.MatchString(trimmed) {
			inSection = false
			continue
		}
		if inSection {
			if m := activePresetLineRe.FindStringSubmatch(masked.Line); m != nil {
				presets = append(presets, m[1])
			}
		}
	}
	return presets
}

// IsActiveDirectPreset reports whether `direct` is the sole active preset.
func IsActiveDirectPreset(text string) bool {
	presets := ActiveDeployPolicyPresets(text)
	return len(presets) == 1 && presets[0] == "direct"
}

// ValidProfileName reports whether name is a valid profile token.
func ValidProfileName(name string) bool {
	return len(name) >= 1 && len(name) <= 64 && profileNameRe.MatchString(name)
}

// ResolveLoosePath resolves every existing symlink and keeps missing trailing
// components appended.
func ResolveLoosePath(path string) string {
	abs, err := filepath.Abs(path)
	if err != nil {
		return path
	}
	return resolveLooseAbs(abs, 0)
}

func resolveLooseAbs(abs string, depth int) string {
	if depth > 40 {
		return abs
	}
	parts := strings.Split(strings.TrimPrefix(abs, string(filepath.Separator)), string(filepath.Separator))
	cur := string(filepath.Separator)
	for i, part := range parts {
		if part == "" || part == "." {
			continue
		}
		next := filepath.Join(cur, part)
		info, err := os.Lstat(next)
		if err != nil {
			return filepath.Join(append([]string{next}, parts[i+1:]...)...)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			target, err := os.Readlink(next)
			if err != nil {
				return filepath.Join(append([]string{next}, parts[i+1:]...)...)
			}
			if !filepath.IsAbs(target) {
				target = filepath.Join(cur, target)
			}
			combined := target
			if i+1 < len(parts) {
				combined = filepath.Join(append([]string{target}, parts[i+1:]...)...)
			}
			return resolveLooseAbs(filepath.Clean(combined), depth+1)
		}
		cur = next
	}
	return cur
}

func containedPath(path, root string) bool {
	rel, err := filepath.Rel(root, path)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)))
}

// HasGitAncestor reports whether dir or any ancestor carries a `.git` entry,
// failing closed on any stat error other than not-exist.
func HasGitAncestor(dir string) (bool, error) {
	cur := filepath.Clean(dir)
	for {
		_, err := os.Lstat(filepath.Join(cur, ".git"))
		if err == nil {
			return true, nil
		}
		if !errors.Is(err, os.ErrNotExist) {
			return true, err
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return false, nil
		}
		cur = parent
	}
}

func readBoundedRegularFile(path string) ([]byte, error) {
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, ErrPolicyInvalid
	}
	f := os.NewFile(uintptr(fd), path)
	defer func() { _ = f.Close() }()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return nil, ErrPolicyInvalid
	}
	data, err := io.ReadAll(io.LimitReader(f, maxPolicyBytes+1))
	if err != nil {
		return nil, ErrPolicyInvalid
	}
	if len(data) > maxPolicyBytes {
		return nil, ErrPolicyTooLarge
	}
	return data, nil
}

// ReadSafeAgentsPolicy reads <root>/AGENTS.md after enforcing allowlist and
// symlink containment.
func ReadSafeAgentsPolicy(root, allowlistRoot string) (string, bool, error) {
	if root == "" || allowlistRoot == "" {
		return "", false, ErrPolicyOutsideAllowlist
	}
	resolvedRoot := ResolveLoosePath(root)
	resolvedAllow := ResolveLoosePath(allowlistRoot)
	if !containedPath(resolvedRoot, resolvedAllow) {
		return "", false, ErrPolicyOutsideAllowlist
	}
	realAllow, err := filepath.EvalSymlinks(resolvedAllow)
	if err != nil {
		return "", false, ErrPolicyOutsideAllowlist
	}
	realRoot, err := filepath.EvalSymlinks(resolvedRoot)
	if errors.Is(err, os.ErrNotExist) {
		return "", false, nil
	}
	if err != nil {
		return "", false, ErrPolicyInvalid
	}
	if !containedPath(realRoot, realAllow) {
		return "", false, ErrPolicyOutsideAllowlist
	}
	policyPath := filepath.Join(realRoot, "AGENTS.md")
	if _, err := os.Lstat(policyPath); errors.Is(err, os.ErrNotExist) {
		return "", false, nil
	} else if err != nil {
		return "", false, ErrPolicyInvalid
	}
	loosePolicy := ResolveLoosePath(policyPath)
	if !containedPath(loosePolicy, realRoot) || loosePolicy == realRoot {
		return "", false, ErrPolicyOutsideAllowlist
	}
	realPolicy, err := filepath.EvalSymlinks(policyPath)
	if err != nil {
		return "", false, ErrPolicyInvalid
	}
	if !containedPath(realPolicy, realRoot) || realPolicy == realRoot {
		return "", false, ErrPolicyOutsideAllowlist
	}
	data, err := readBoundedRegularFile(realPolicy)
	if err != nil {
		return "", false, err
	}
	return string(data), true, nil
}

// IsNonGitDirectProject reports whether dir is a confirmed non-Git project
// inside allowlistRoot declaring `direct` as its sole active preset.
func IsNonGitDirectProject(dir, allowlistRoot string) bool {
	if dir == "" || allowlistRoot == "" {
		return false
	}
	realAllow, err := filepath.EvalSymlinks(allowlistRoot)
	if err != nil {
		return false
	}
	realDir, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return false
	}
	info, err := os.Stat(realDir)
	if err != nil || !info.IsDir() {
		return false
	}
	rel, err := filepath.Rel(realAllow, realDir)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return false
	}
	hasGit, err := HasGitAncestor(realDir)
	if err != nil || hasGit {
		return false
	}
	agentsPath := filepath.Join(realDir, "AGENTS.md")
	linfo, err := os.Lstat(agentsPath)
	if err != nil || linfo.Mode()&os.ModeSymlink != 0 || !linfo.Mode().IsRegular() {
		return false
	}
	data, err := readBoundedRegularFile(agentsPath)
	if err != nil {
		return false
	}
	return IsActiveDirectPreset(string(data))
}
