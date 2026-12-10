package executions

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/files"
	"github.com/rafachavantes/jax-os/internal/host"
)

const (
	diffGitTimeout          = 10 * time.Second
	diffListMaxBytes        = 8 << 20 // 8 MiB
	diffBlobMaxBytes        = 1 << 20 // 1 MiB
	diffMetaMaxBytes        = 64 << 10
	diffMaxFiles            = 500
	diffPreflightBudget     = 100_000
	diffMaxAlternatesDepth  = 5
	diffEmptyTreeAttrSource = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
)

var (
	errInvalidParams     = errors.New("invalid-params")
	errGitStorageOutside = errors.New("git-storage-outside-allowlist")
	errUnknownBaseRef    = errors.New("unknown-base-ref")
)

// DiffFileEntry is one changed file row returned in DiffSummary.Files.
type DiffFileEntry struct {
	Path            string `json:"path"`
	OldPath         string `json:"oldPath,omitempty"`
	Status          string `json:"status"` // "added" | "modified" | "deleted" | "renamed"
	Added           int    `json:"added"`
	Deleted         int    `json:"deleted"`
	Binary          bool   `json:"binary"`
	Sensitive       bool   `json:"sensitive"`
	UnsupportedPath bool   `json:"unsupportedPath,omitempty"`
}

// DiffSummary is the response payload for GET /api/executions/diff.
type DiffSummary struct {
	Project           string          `json:"project"`
	RunID             string          `json:"runId,omitempty"`
	RunKind           string          `json:"runKind,omitempty"`
	Branch            string          `json:"branch"`
	BaseRef           string          `json:"baseRef,omitempty"`
	BaseSHA           string          `json:"baseSha"`
	HeadSHA           string          `json:"headSha"`
	Available         bool            `json:"available"`
	UnavailableReason string          `json:"unavailableReason,omitempty"`
	TotalAdded        int             `json:"totalAdded"`
	TotalDeleted      int             `json:"totalDeleted"`
	TotalFiles        int             `json:"totalFiles"`
	Truncated         bool            `json:"truncated"`
	Files             []DiffFileEntry `json:"files"`
}

// DiffFileContent is the response payload for GET /api/executions/diff/file.
type DiffFileContent struct {
	Path      string `json:"path"`
	OldPath   string `json:"oldPath,omitempty"`
	Status    string `json:"status"`
	Original  string `json:"original"`
	Modified  string `json:"modified"`
	Binary    bool   `json:"binary"`
	Sensitive bool   `json:"sensitive"`
	TooLarge  bool   `json:"tooLarge"`
	Symlink   bool   `json:"symlink,omitempty"`
	Stale     bool   `json:"stale,omitempty"`
}

// DiffQuery identifies a diff target in either run mode or project mode.
type DiffQuery struct {
	Project string
	RunID   string
	Branch  string
	Base    string
}

// DiffFileQuery identifies one file within a diff target, with optional range
// pins (BaseSHA / HeadSHA) for stale detection.
type DiffFileQuery struct {
	DiffQuery
	Path    string
	BaseSHA string
	HeadSHA string
}

// DiffDeps carries per-request dependencies for DiffService.
type DiffDeps struct {
	ReposRoot string
	DBReader  *db.DbReader
	Now       func() time.Time
	Realpath  func(string) (string, error)
	Budget    *InspectionBudget
}

type attrProbeFlight struct {
	done   chan struct{}
	ok     bool
	err    error
	rawErr error
}

// DiffService collects read-only committed Git diffs using an injected runner
// and per-instance cached Git capability probe.
type DiffService struct {
	runner host.CmdRunner

	attrMu      sync.Mutex
	attrChecked bool
	attrOK      bool
	attrFlight  *attrProbeFlight
}

// NewDiffService returns a DiffService backed by runner (defaulting to host.ExecRunner).
func NewDiffService(runner host.CmdRunner) *DiffService {
	if runner == nil {
		runner = host.ExecRunner{}
	}
	return &DiffService{runner: runner}
}

// IsDiffSensitivePath reports whether any slash-separated segment of rel
// matches files.SensitiveBasenameRe, exempting committed template files
// .env.example, .env.sample, and .env.template.
func IsDiffSensitivePath(rel string) bool {
	for _, seg := range strings.Split(rel, "/") {
		if seg == ".env.example" || seg == ".env.sample" || seg == ".env.template" {
			continue
		}
		if files.SensitiveBasenameRe.MatchString(seg) {
			return true
		}
	}
	return false
}

// --- Pure-Go validation & containment ---------------------------------------

func isValidRefLexical(s string) bool {
	if s == "" || len(s) > 256 || strings.HasPrefix(s, "-") || strings.Contains(s, "..") {
		return false
	}
	for _, r := range s {
		if r <= 0x1f || r == 0x7f || unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

func validateDiffQueryLexical(q DiffQuery) error {
	if !projectLabelRe.MatchString(q.Project) {
		return errInvalidParams
	}
	if q.RunID != "" {
		if !core.RunIDRe.MatchString(q.RunID) {
			return errInvalidParams
		}
		if q.Branch != "" || q.Base != "" {
			return errInvalidParams
		}
		return nil
	}
	if q.Branch != "" && !isValidRefLexical(q.Branch) {
		return errInvalidParams
	}
	if q.Base != "" {
		if !isValidRefLexical(q.Base) {
			return errInvalidParams
		}
		if strings.HasPrefix(q.Base, "refs/") &&
			!strings.HasPrefix(q.Base, "refs/heads/") &&
			!strings.HasPrefix(q.Base, "refs/remotes/") {
			return errInvalidParams
		}
	}
	return nil
}

func resolveControlRepo(project string, deps DiffDeps) (controlRepo, reposCanonical string, err error) {
	now := deps.Now
	if now == nil {
		now = time.Now
	}
	canonicalize := deps.Realpath
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	repos := deps.ReposRoot
	if repos == "" {
		repos = filepath.Join(defaultUserHome(), "repos")
	}
	budget := deps.Budget
	if budget == nil {
		budget = NewInspectionBudget(4, 2*time.Second, now)
	}
	discoveryBudget := budget.Scope(time.Second)
	reposCanonical, err = budgetRealpath(discoveryBudget, 250*time.Millisecond, canonicalize, repos)
	if err != nil {
		return "", "", errors.New("project-discovery-incomplete")
	}
	roots, uncertain, complete := discoverRootsWithUncertainty(reposCanonical, discoveryBudget, defaultScanLimits, ArtifactDeps{
		ReposRoot: reposCanonical,
		Now:       now,
		Realpath:  canonicalize,
	})
	if !complete || uncertain[project] {
		return "", "", errors.New("project-discovery-incomplete")
	}
	candidates := roots[project]
	if len(candidates) == 0 {
		return "", "", errors.New("unknown-project")
	}
	if len(candidates) > 1 {
		return "", "", errors.New("ambiguous-project")
	}
	controlRepo, err = canonicalize(candidates[0].Abs)
	if err != nil || !containedPath(reposCanonical, controlRepo) {
		return "", "", errors.New("outside-allowlist")
	}
	return controlRepo, reposCanonical, nil
}

type validatedGitDirs struct {
	gitDir       string
	gitCommonDir string
	objectsDir   string
}

type preflightState struct {
	budgetRemaining int
	altMaxSubDepth  map[string]int
	visitedWalkDirs map[string]struct{}
}

func (s *preflightState) consume(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if s.budgetRemaining <= 0 {
		return errGitStorageOutside
	}
	s.budgetRemaining--
	return nil
}

// resolvePathPreservingSymlinks resolves targetPath component-by-component
// against baseCanonical without lexically collapsing ".." before symlinks are
// evaluated, matching OS/Git kernel path resolution.
func resolvePathPreservingSymlinks(baseCanonical, targetPath string) (string, error) {
	if targetPath == "" || strings.ContainsRune(targetPath, 0) {
		return "", errGitStorageOutside
	}
	cur := baseCanonical
	rest := targetPath
	if strings.HasPrefix(targetPath, "/") {
		cur = "/"
		rest = strings.TrimPrefix(targetPath, "/")
	}
	for _, seg := range strings.Split(rest, "/") {
		if seg == "" || seg == "." {
			continue
		}
		if st, err := os.Stat(cur); err != nil || !st.IsDir() {
			return "", errGitStorageOutside
		}
		if seg == ".." {
			cur = filepath.Dir(cur)
			continue
		}
		next, err := filepath.EvalSymlinks(filepath.Join(cur, seg))
		if err != nil {
			return "", errGitStorageOutside
		}
		cur = next
	}
	canon, err := filepath.EvalSymlinks(cur)
	if err != nil {
		return "", errGitStorageOutside
	}
	return canon, nil
}

func resolveAndValidateGitDirs(ctx context.Context, controlRepo, reposCanonical string) (validatedGitDirs, error) {
	state := preflightState{
		budgetRemaining: diffPreflightBudget,
		altMaxSubDepth:  make(map[string]int),
		visitedWalkDirs: make(map[string]struct{}),
	}
	var gitDir, gitCommonDir string
	dotGit := filepath.Join(controlRepo, ".git")
	fi, lstatErr := os.Lstat(dotGit)
	if lstatErr != nil {
		if os.IsNotExist(lstatErr) {
			return validatedGitDirs{}, errors.New("not-a-git-repo")
		}
		return validatedGitDirs{}, errGitStorageOutside
	}
	switch {
	case fi.IsDir():
		canon, evalErr := filepath.EvalSymlinks(dotGit)
		if evalErr != nil || !containedPath(reposCanonical, canon) {
			return validatedGitDirs{}, errGitStorageOutside
		}
		gitDir = canon
	case fi.Mode()&os.ModeSymlink != 0:
		canon, evalErr := filepath.EvalSymlinks(dotGit)
		if evalErr != nil || !containedPath(reposCanonical, canon) {
			return validatedGitDirs{}, errGitStorageOutside
		}
		st, statErr := os.Stat(canon)
		if statErr != nil || !st.IsDir() {
			return validatedGitDirs{}, errGitStorageOutside
		}
		gitDir = canon
	case fi.Mode().IsRegular():
		if err := state.consume(ctx); err != nil {
			return validatedGitDirs{}, err
		}
		raw, readErr := readBoundedFile(dotGit, 4<<10)
		if readErr != nil {
			return validatedGitDirs{}, errGitStorageOutside
		}
		line := strings.TrimRight(string(raw), "\r\n")
		if !strings.HasPrefix(line, "gitdir: ") {
			return validatedGitDirs{}, errors.New("not-a-git-repo")
		}
		target := strings.TrimPrefix(line, "gitdir: ")
		if target == "" || strings.ContainsAny(target, "\r\n\x00") {
			return validatedGitDirs{}, errors.New("not-a-git-repo")
		}
		canon, evalErr := resolvePathPreservingSymlinks(controlRepo, target)
		if evalErr != nil || !containedPath(reposCanonical, canon) {
			return validatedGitDirs{}, errGitStorageOutside
		}
		st, statErr := os.Stat(canon)
		if statErr != nil || !st.IsDir() {
			return validatedGitDirs{}, errGitStorageOutside
		}
		gitDir = canon
	default:
		return validatedGitDirs{}, errors.New("not-a-git-repo")
	}

	// Step 2: <gitDir>/commondir (component-order symlink resolution).
	if err := state.consume(ctx); err != nil {
		return validatedGitDirs{}, err
	}
	commonRaw, commonErr := readBoundedFileInsideAllowMissing(gitDir, []string{"commondir"}, 4<<10)
	switch {
	case errors.Is(commonErr, os.ErrNotExist):
		gitCommonDir = gitDir
	case commonErr != nil:
		return validatedGitDirs{}, errGitStorageOutside
	default:
		target := strings.TrimRight(string(commonRaw), "\r\n")
		if target == "" || strings.ContainsAny(target, "\r\n\x00") {
			return validatedGitDirs{}, errGitStorageOutside
		}
		canon, evalErr := resolvePathPreservingSymlinks(gitDir, target)
		if evalErr != nil || !containedPath(reposCanonical, canon) {
			return validatedGitDirs{}, errGitStorageOutside
		}
		st, statErr := os.Stat(canon)
		if statErr != nil || !st.IsDir() {
			return validatedGitDirs{}, errGitStorageOutside
		}
		gitCommonDir = canon
	}

	// Step 3: <gitDir>/HEAD and <gitCommonDir>/objects
	headPath := filepath.Join(gitDir, "HEAD")
	headInfo, headErr := os.Lstat(headPath)
	if headErr != nil {
		if os.IsNotExist(headErr) {
			return validatedGitDirs{}, errors.New("not-a-git-repo")
		}
		return validatedGitDirs{}, errGitStorageOutside
	}
	if headInfo.Mode()&os.ModeSymlink != 0 {
		canonHead, evalErr := filepath.EvalSymlinks(headPath)
		if evalErr != nil || !containedPath(reposCanonical, canonHead) {
			return validatedGitDirs{}, errGitStorageOutside
		}
		st, statErr := os.Stat(canonHead)
		if statErr != nil || !st.Mode().IsRegular() {
			return validatedGitDirs{}, errGitStorageOutside
		}
	} else if !headInfo.Mode().IsRegular() {
		return validatedGitDirs{}, errors.New("not-a-git-repo")
	}

	objectsPath := filepath.Join(gitCommonDir, "objects")
	if _, objLstatErr := os.Lstat(objectsPath); objLstatErr != nil {
		if os.IsNotExist(objLstatErr) {
			return validatedGitDirs{}, errors.New("not-a-git-repo")
		}
		return validatedGitDirs{}, errGitStorageOutside
	}
	canonObjectsDir, objEvalErr := filepath.EvalSymlinks(objectsPath)
	if objEvalErr != nil || !containedPath(reposCanonical, canonObjectsDir) {
		return validatedGitDirs{}, errGitStorageOutside
	}
	if st, statErr := os.Stat(canonObjectsDir); statErr != nil || !st.IsDir() {
		return validatedGitDirs{}, errGitStorageOutside
	}

	// Step 4: Strictly validate repo-local Git configs (fail-closed on includes,
	// core.worktree, BOM/line-continuation tricks, or unparseable syntax).
	type cfgSpec struct {
		dir  string
		name string
	}
	cfgChecks := []cfgSpec{{dir: gitCommonDir, name: "config"}}
	if gitDir != gitCommonDir {
		cfgChecks = append(cfgChecks, cfgSpec{dir: gitDir, name: "config"})
	}
	cfgChecks = append(cfgChecks, cfgSpec{dir: gitDir, name: "config.worktree"})
	for _, cfg := range cfgChecks {
		if err := state.consume(ctx); err != nil {
			return validatedGitDirs{}, err
		}
		raw, readErr := readBoundedFileInsideAllowMissing(cfg.dir, []string{cfg.name}, diffMetaMaxBytes)
		if errors.Is(readErr, os.ErrNotExist) {
			continue
		}
		if readErr != nil {
			return validatedGitDirs{}, errGitStorageOutside
		}
		if err := validateGitConfigFile(raw); err != nil {
			return validatedGitDirs{}, err
		}
	}

	// Step 5: Recursive info/alternates discovery (depth <= 5 along every DAG route, cycle detection).
	inStack := map[string]bool{canonObjectsDir: true}
	altDirs, _, altErr := collectAlternates(ctx, canonObjectsDir, reposCanonical, 0, inStack, &state)
	if altErr != nil {
		return validatedGitDirs{}, altErr
	}

	// Step 6: Bounded non-following walk across gitDir, gitCommonDir, objects, and alternates.
	walkRoots := make([]string, 0, 3+len(altDirs))
	walkRoots = append(walkRoots, gitDir, gitCommonDir, canonObjectsDir)
	walkRoots = append(walkRoots, altDirs...)
	for _, rootDir := range walkRoots {
		if err := validateNoEscapingSymlinks(ctx, rootDir, reposCanonical, &state); err != nil {
			return validatedGitDirs{}, err
		}
	}

	return validatedGitDirs{
		gitDir:       gitDir,
		gitCommonDir: gitCommonDir,
		objectsDir:   canonObjectsDir,
	}, nil
}

func skipGitLineContinuation(raw []byte, i int) (int, bool) {
	if i+1 < len(raw) && raw[i] == '\\' {
		if raw[i+1] == '\n' {
			return i + 2, true
		}
		if raw[i+1] == '\r' && i+2 < len(raw) && raw[i+2] == '\n' {
			return i + 3, true
		}
	}
	return i, false
}

func isGitSectionNameByte(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '.'
}

func isGitKeyStartByte(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

func isGitKeyByte(c byte) bool {
	return isGitKeyStartByte(c) || (c >= '0' && c <= '9') || c == '-'
}

func parseGitConfigSectionHeader(raw []byte, i int) (string, int, error) {
	n := len(raw)
	i++ // skip '['
	var secBuf []byte
	for i < n {
		if next, ok := skipGitLineContinuation(raw, i); ok {
			i = next
			continue
		}
		if isGitSectionNameByte(raw[i]) {
			secBuf = append(secBuf, raw[i])
			i++
			continue
		}
		break
	}
	baseSec, _, _ := strings.Cut(strings.ToLower(string(secBuf)), ".")
	if len(secBuf) == 0 || baseSec == "" {
		return "", 0, errGitStorageOutside
	}
	hasSpace := false
	for i < n {
		if next, ok := skipGitLineContinuation(raw, i); ok {
			i = next
			continue
		}
		if raw[i] == ' ' || raw[i] == '\t' {
			hasSpace = true
			i++
			continue
		}
		break
	}
	if i >= n {
		return "", 0, errGitStorageOutside
	}
	switch {
	case !hasSpace && raw[i] == ']':
		return baseSec, i + 1, nil
	case hasSpace && raw[i] == '"':
		i++ // skip opening '"'
		closedQuote := false
		for i < n {
			if next, ok := skipGitLineContinuation(raw, i); ok {
				i = next
				continue
			}
			if raw[i] == '\\' {
				if i+1 >= n || raw[i+1] == '\n' || raw[i+1] == '\r' {
					return "", 0, errGitStorageOutside
				}
				i += 2
				continue
			}
			if raw[i] == '\n' || raw[i] == '\r' {
				return "", 0, errGitStorageOutside
			}
			if raw[i] == '"' {
				i++
				closedQuote = true
				break
			}
			i++
		}
		if !closedQuote {
			return "", 0, errGitStorageOutside
		}
		for i < n {
			if next, ok := skipGitLineContinuation(raw, i); ok {
				i = next
				continue
			}
			break
		}
		if i >= n || raw[i] != ']' {
			return "", 0, errGitStorageOutside
		}
		return baseSec, i + 1, nil
	default:
		return "", 0, errGitStorageOutside
	}
}

func isGitConfigValueEscape(c byte) bool {
	switch c {
	case '\\', '"', 'n', 't', 'b':
		return true
	default:
		return false
	}
}

func scanGitConfigValue(raw []byte, i int) (int, error) {
	n := len(raw)
	inQuotes := false
	for i < n {
		if next, ok := skipGitLineContinuation(raw, i); ok {
			i = next
			continue
		}
		ch := raw[i]
		if inQuotes {
			if ch == '\\' {
				if i+1 >= n || !isGitConfigValueEscape(raw[i+1]) {
					return 0, errGitStorageOutside
				}
				i += 2
				continue
			}
			if ch == '\n' || ch == '\r' {
				return 0, errGitStorageOutside
			}
			if ch == '"' {
				inQuotes = false
			}
			i++
			continue
		}
		switch ch {
		case '"':
			inQuotes = true
			i++
		case '\\':
			if i+1 >= n || !isGitConfigValueEscape(raw[i+1]) {
				return 0, errGitStorageOutside
			}
			i += 2
		case '#', ';':
			for i < n && raw[i] != '\n' {
				i++
			}
			return i, nil
		case '\n':
			return i + 1, nil
		default:
			i++
		}
	}
	if inQuotes {
		return 0, errGitStorageOutside
	}
	return i, nil
}

// validateGitConfigFile scans raw Git config bytes fail-closed: rejects NUL
// bytes, malformed syntax, [include]/[includeIf] sections, and core.worktree
// entries after handling optional UTF-8 BOM, line continuations, and comments.
func validateGitConfigFile(raw []byte) error {
	if bytes.IndexByte(raw, 0) >= 0 {
		return errGitStorageOutside
	}
	raw = bytes.TrimPrefix(raw, []byte{0xef, 0xbb, 0xbf})

	currentSection := ""
	i := 0
	n := len(raw)
	for i < n {
		if next, ok := skipGitLineContinuation(raw, i); ok {
			i = next
			continue
		}
		c := raw[i]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		if c == '#' || c == ';' {
			for i < n && raw[i] != '\n' {
				i++
			}
			continue
		}
		if c == '[' {
			sec, next, err := parseGitConfigSectionHeader(raw, i)
			if err != nil {
				return err
			}
			if sec == "include" || sec == "includeif" {
				return errGitStorageOutside
			}
			currentSection = sec
			i = next
			continue
		}
		if currentSection == "" || !isGitKeyStartByte(c) {
			return errGitStorageOutside
		}
		var keyBuf []byte
		for i < n {
			if next, ok := skipGitLineContinuation(raw, i); ok {
				i = next
				continue
			}
			if isGitKeyByte(raw[i]) {
				keyBuf = append(keyBuf, raw[i])
				i++
				continue
			}
			break
		}
		if currentSection == "core" && strings.ToLower(string(keyBuf)) == "worktree" {
			return errGitStorageOutside
		}
		for i < n {
			if next, ok := skipGitLineContinuation(raw, i); ok {
				i = next
				continue
			}
			if raw[i] == ' ' || raw[i] == '\t' {
				i++
				continue
			}
			break
		}
		if i >= n || raw[i] == '\n' || raw[i] == '\r' {
			continue
		}
		if raw[i] == '#' || raw[i] == ';' {
			for i < n && raw[i] != '\n' {
				i++
			}
			continue
		}
		if raw[i] != '=' {
			return errGitStorageOutside
		}
		next, err := scanGitConfigValue(raw, i+1)
		if err != nil {
			return err
		}
		i = next
	}
	return nil
}

func hasActiveRepoInfoAttributes(gitCommonDir string) (bool, error) {
	raw, err := readBoundedFileInsideAllowMissing(gitCommonDir, []string{"info", "attributes"}, diffMetaMaxBytes)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, errGitStorageOutside
	}
	raw = bytes.TrimPrefix(raw, []byte{0xef, 0xbb, 0xbf})
	for _, lineBytes := range bytes.Split(raw, []byte("\n")) {
		line := strings.TrimSuffix(string(lineBytes), "\r")
		trimmed := strings.TrimLeft(line, " \t")
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		return true, nil
	}
	return false, nil
}

func unquoteGitCString(s string) (string, error) {
	if len(s) < 2 || s[0] != '"' || s[len(s)-1] != '"' {
		return "", errGitStorageOutside
	}
	inner := s[1 : len(s)-1]
	var buf bytes.Buffer
	for i := 0; i < len(inner); i++ {
		c := inner[i]
		if c == '"' {
			return "", errGitStorageOutside
		}
		if c != '\\' {
			buf.WriteByte(c)
			continue
		}
		i++
		if i >= len(inner) {
			return "", errGitStorageOutside
		}
		switch inner[i] {
		case '\\':
			buf.WriteByte('\\')
		case '"':
			buf.WriteByte('"')
		case 'n':
			buf.WriteByte('\n')
		case 'r':
			buf.WriteByte('\r')
		case 't':
			buf.WriteByte('\t')
		case 'a':
			buf.WriteByte('\a')
		case 'b':
			buf.WriteByte('\b')
		case 'f':
			buf.WriteByte('\f')
		case 'v':
			buf.WriteByte('\v')
		case '0', '1', '2', '3':
			if i+2 >= len(inner) {
				return "", errGitStorageOutside
			}
			val, err := strconv.ParseUint(inner[i:i+3], 8, 8)
			if err != nil {
				return "", errGitStorageOutside
			}
			buf.WriteByte(byte(val))
			i += 2
		default:
			return "", errGitStorageOutside
		}
	}
	return buf.String(), nil
}

func collectAlternates(ctx context.Context, objDir, reposCanonical string, depth int, inStack map[string]bool, state *preflightState) ([]string, int, error) {
	if err := state.consume(ctx); err != nil {
		return nil, 0, err
	}
	raw, err := readBoundedFileInsideAllowMissing(objDir, []string{"info", "alternates"}, diffMetaMaxBytes)
	if errors.Is(err, os.ErrNotExist) {
		state.altMaxSubDepth[objDir] = 0
		return nil, 0, nil
	}
	if err != nil {
		return nil, 0, errGitStorageOutside
	}
	var out []string
	maxSub := 0
	for _, lineBytes := range bytes.Split(raw, []byte("\n")) {
		rawLine := string(lineBytes)
		if strings.ContainsRune(rawLine, '\r') {
			return nil, 0, errGitStorageOutside
		}
		if rawLine == "" || strings.HasPrefix(rawLine, "#") {
			continue
		}
		altPath := rawLine
		if strings.HasPrefix(rawLine, "\"") {
			unquoted, uErr := unquoteGitCString(rawLine)
			if uErr != nil {
				return nil, 0, errGitStorageOutside
			}
			altPath = unquoted
		}
		componentCanon, evalErr := resolvePathPreservingSymlinks(objDir, altPath)
		if evalErr != nil {
			return nil, 0, errGitStorageOutside
		}
		lexicalTarget := altPath
		if !filepath.IsAbs(lexicalTarget) {
			lexicalTarget = filepath.Join(objDir, lexicalTarget)
		} else {
			lexicalTarget = filepath.Clean(lexicalTarget)
		}
		lexicalCanon, lexErr := filepath.EvalSymlinks(lexicalTarget)
		if lexErr != nil || lexicalCanon != componentCanon || !containedPath(reposCanonical, componentCanon) {
			return nil, 0, errGitStorageOutside
		}
		canonAlt := componentCanon
		if st, statErr := os.Stat(canonAlt); statErr != nil || !st.IsDir() {
			return nil, 0, errGitStorageOutside
		}
		if inStack[canonAlt] {
			return nil, 0, errGitStorageOutside
		}
		childDepth := depth + 1
		if childDepth > diffMaxAlternatesDepth {
			return nil, 0, errGitStorageOutside
		}
		var childSubDepth int
		if cachedSubDepth, seen := state.altMaxSubDepth[canonAlt]; seen {
			if childDepth+cachedSubDepth > diffMaxAlternatesDepth {
				return nil, 0, errGitStorageOutside
			}
			childSubDepth = cachedSubDepth
		} else {
			inStack[canonAlt] = true
			nested, nestedSubDepth, nestedErr := collectAlternates(ctx, canonAlt, reposCanonical, childDepth, inStack, state)
			delete(inStack, canonAlt)
			if nestedErr != nil {
				return nil, 0, nestedErr
			}
			out = append(out, canonAlt)
			out = append(out, nested...)
			childSubDepth = nestedSubDepth
		}
		if 1+childSubDepth > maxSub {
			maxSub = 1 + childSubDepth
		}
		if depth+maxSub > diffMaxAlternatesDepth {
			return nil, 0, errGitStorageOutside
		}
	}
	state.altMaxSubDepth[objDir] = maxSub
	return out, maxSub, nil
}

func readAndCheckDir(ctx context.Context, canonDir, reposCanonical string, state *preflightState) ([]string, error) {
	f, err := os.Open(canonDir)
	if err != nil {
		return nil, errGitStorageOutside
	}
	defer func() { _ = f.Close() }()

	var subDirs []string
	for {
		entries, readErr := f.ReadDir(256)
		if err := state.consume(ctx); err != nil {
			return nil, err
		}
		for _, entry := range entries {
			full := filepath.Join(canonDir, entry.Name())
			if entry.Type()&os.ModeSymlink != 0 {
				target, evalErr := filepath.EvalSymlinks(full)
				if evalErr != nil || !containedPath(reposCanonical, target) {
					return nil, errGitStorageOutside
				}
				st, statErr := os.Stat(target)
				if statErr != nil {
					return nil, errGitStorageOutside
				}
				if st.IsDir() {
					subDirs = append(subDirs, target)
				}
				continue
			}
			if entry.IsDir() {
				subDirs = append(subDirs, full)
			}
		}
		if errors.Is(readErr, io.EOF) {
			return subDirs, nil
		}
		if readErr != nil {
			return nil, errGitStorageOutside
		}
	}
}

func validateNoEscapingSymlinks(ctx context.Context, dir, reposCanonical string, state *preflightState) error {
	canonDir, err := filepath.EvalSymlinks(dir)
	if err != nil || !containedPath(reposCanonical, canonDir) {
		return errGitStorageOutside
	}
	if _, visited := state.visitedWalkDirs[canonDir]; visited {
		return nil
	}
	state.visitedWalkDirs[canonDir] = struct{}{}

	subDirs, err := readAndCheckDir(ctx, canonDir, reposCanonical, state)
	if err != nil {
		return err
	}
	for _, sub := range subDirs {
		if err := validateNoEscapingSymlinks(ctx, sub, reposCanonical, state); err != nil {
			return err
		}
	}
	return nil
}

// --- Safe read-only Git command helpers -------------------------------------

func diffGitEnv(dirs *validatedGitDirs) []string {
	env := []string{
		"GIT_OPTIONAL_LOCKS=0",
		"GIT_TERMINAL_PROMPT=0",
		"GIT_NO_LAZY_FETCH=1",
		"GIT_CONFIG_NOSYSTEM=1",
		"GIT_CONFIG_GLOBAL=/dev/null",
		"GIT_ATTR_NOSYSTEM=1",
	}
	if dirs != nil {
		env = append(env,
			"GIT_COMMON_DIR="+dirs.gitCommonDir,
			"GIT_OBJECT_DIRECTORY="+dirs.objectsDir,
		)
	}
	return env
}

func diffGitAgnosticCommand(maxBytes int64, args ...string) host.Command {
	return host.Command{
		Name:             "git",
		Args:             args,
		Timeout:          diffGitTimeout,
		MaxBytes:         maxBytes,
		LocaleC:          true,
		StripEnvPrefixes: []string{"GIT_"},
		Env:              diffGitEnv(nil),
	}
}

func diffGitCommand(dirs validatedGitDirs, maxBytes int64, args ...string) host.Command {
	fullArgs := make([]string, 0, 23+len(args))
	fullArgs = append(fullArgs,
		"--bare",
		"--git-dir="+dirs.gitDir,
		"--no-replace-objects",
		"-c", "core.quotePath=false",
		"-c", "core.fsmonitor=false",
		"-c", "core.untrackedCache=false",
		"-c", "core.hooksPath=/dev/null",
		"-c", "core.attributesFile=/dev/null",
		"-c", "diff.external=",
		"-c", "diff.textconv=",
		"-c", "diff.orderFile=/dev/null",
		"-c", "diff.renameLimit=1000",
		"-c", "core.autocrlf=false",
	)
	fullArgs = append(fullArgs, args...)
	return host.Command{
		Name:             "git",
		Args:             fullArgs,
		Timeout:          diffGitTimeout,
		MaxBytes:         maxBytes,
		LocaleC:          true,
		StripEnvPrefixes: []string{"GIT_"},
		Env:              diffGitEnv(&dirs),
	}
}

func isFatalRunnerErr(err error) bool {
	return errors.Is(err, host.ErrTimeout) ||
		errors.Is(err, host.ErrOutputCapExceeded) ||
		errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, context.Canceled)
}

func gitExecErr(err error) error {
	switch {
	case errors.Is(err, host.ErrTimeout), errors.Is(err, context.DeadlineExceeded):
		return errors.New("git command timed out")
	case errors.Is(err, context.Canceled):
		return errors.New("git command canceled")
	case errors.Is(err, host.ErrOutputCapExceeded):
		return errors.New("diff-output-too-large")
	default:
		return errors.New("git repository read failed")
	}
}

func (s *DiffService) validateRefFormats(ctx context.Context, q DiffQuery) error {
	if q.RunID != "" {
		return nil
	}
	if q.Branch != "" {
		res, err := s.runner.Run(ctx, diffGitAgnosticCommand(diffMetaMaxBytes, "check-ref-format", "refs/heads/"+q.Branch))
		if err != nil || res.ExitCode != 0 {
			if isFatalRunnerErr(err) || res.ExitCode != 1 {
				return gitExecErr(err)
			}
			return errInvalidParams
		}
	}
	if q.Base != "" {
		res, err := s.runner.Run(ctx, diffGitAgnosticCommand(diffMetaMaxBytes, "check-ref-format", "--allow-onelevel", q.Base))
		if err != nil || res.ExitCode != 0 {
			if isFatalRunnerErr(err) || res.ExitCode != 1 {
				return gitExecErr(err)
			}
			return errInvalidParams
		}
	}
	return nil
}

func (s *DiffService) checkAttrSourceSupport(ctx context.Context) (bool, error) {
	for {
		s.attrMu.Lock()
		if s.attrChecked {
			ok := s.attrOK
			s.attrMu.Unlock()
			return ok, nil
		}
		if s.attrFlight != nil {
			flight := s.attrFlight
			s.attrMu.Unlock()
			select {
			case <-flight.done:
				if flight.err != nil && ctx.Err() == nil && errors.Is(flight.rawErr, context.Canceled) {
					continue
				}
				return flight.ok, flight.err
			case <-ctx.Done():
				return false, gitExecErr(ctx.Err())
			}
		}
		if err := ctx.Err(); err != nil {
			s.attrMu.Unlock()
			return false, gitExecErr(err)
		}
		flight := &attrProbeFlight{done: make(chan struct{})}
		s.attrFlight = flight
		s.attrMu.Unlock()

		res, err := s.runner.Run(ctx, diffGitAgnosticCommand(diffMetaMaxBytes, "--attr-source="+diffEmptyTreeAttrSource, "--version"))
		var ok bool
		var retErr error
		var definitive bool
		switch {
		case err == nil && res.ExitCode == 0:
			ok = true
			definitive = true
		case !isFatalRunnerErr(err) && res.ExitCode == 129:
			ok = false
			definitive = true
		default:
			retErr = gitExecErr(err)
		}

		s.attrMu.Lock()
		if definitive {
			s.attrChecked = true
			s.attrOK = ok
		}
		flight.ok = ok
		flight.err = retErr
		flight.rawErr = err
		s.attrFlight = nil
		close(flight.done)
		s.attrMu.Unlock()
		return ok, retErr
	}
}

func (s *DiffService) gitSymbolicRef(ctx context.Context, gitDirs validatedGitDirs, ref string) (dest string, isSym bool, err error) {
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "symbolic-ref", "--quiet", "--", ref))
	if runErr == nil && res.ExitCode == 0 {
		return strings.TrimSpace(res.Stdout), true, nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 1 && strings.TrimSpace(res.Stderr) == "" {
		return "", false, nil
	}
	return "", false, gitExecErr(runErr)
}

func (s *DiffService) gitShowRefVerify(ctx context.Context, gitDirs validatedGitDirs, ref string) (sha string, found bool, err error) {
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "show-ref", "--verify", "--hash", "--", ref))
	if runErr == nil && res.ExitCode == 0 {
		out := strings.TrimSpace(res.Stdout)
		if !isLowerHex40(out) {
			return "", false, errors.New("unexpected git show-ref output")
		}
		return out, true, nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 128 && strings.Contains(res.Stderr, "not a valid ref") {
		return "", false, nil
	}
	return "", false, gitExecErr(runErr)
}

func (s *DiffService) gitRevParseHead(ctx context.Context, gitDirs validatedGitDirs) (sha string, found bool, err error) {
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "rev-parse", "--verify", "--end-of-options", "HEAD"))
	if runErr == nil && res.ExitCode == 0 {
		out := strings.TrimSpace(res.Stdout)
		if !isLowerHex40(out) {
			return "", false, errors.New("unexpected git rev-parse output")
		}
		return out, true, nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 128 && strings.Contains(res.Stderr, "Needed a single revision") {
		return "", false, nil
	}
	return "", false, gitExecErr(runErr)
}

func (s *DiffService) verifyCommitObject(ctx context.Context, gitDirs validatedGitDirs, sha string) (bool, error) {
	if !isLowerHex40(sha) {
		return false, nil
	}
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "cat-file", "-t", sha))
	if runErr == nil && res.ExitCode == 0 {
		return strings.TrimSpace(res.Stdout) == "commit", nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 128 {
		stderr := strings.TrimSpace(res.Stderr)
		if stderr == "fatal: Not a valid object name "+sha || stderr == "fatal: git cat-file: could not get object info" {
			return false, nil
		}
	}
	return false, gitExecErr(runErr)
}

func (s *DiffService) gitMergeBase(ctx context.Context, gitDirs validatedGitDirs, baseSHA, headSHA string) (sha string, found bool, err error) {
	res, runErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes, "merge-base", baseSHA, headSHA))
	if runErr == nil && res.ExitCode == 0 {
		out := strings.TrimSpace(res.Stdout)
		if !isLowerHex40(out) {
			return "", false, errors.New("unexpected git merge-base output")
		}
		return out, true, nil
	}
	if !isFatalRunnerErr(runErr) && res.ExitCode == 1 && strings.TrimSpace(res.Stderr) == "" {
		return "", false, nil
	}
	return "", false, gitExecErr(runErr)
}

func (s *DiffService) resolveExactRefCommit(ctx context.Context, gitDirs validatedGitDirs, fullRef, allowedSymrefPrefix string) (sha string, found bool, err error) {
	dest, isSym, err := s.gitSymbolicRef(ctx, gitDirs, fullRef)
	if err != nil {
		return "", false, err
	}
	targetRef := fullRef
	if isSym {
		if allowedSymrefPrefix == "" || !strings.HasPrefix(dest, allowedSymrefPrefix) {
			return "", false, nil
		}
		targetRef = dest
	}
	sha, found, err = s.gitShowRefVerify(ctx, gitDirs, targetRef)
	if err != nil || !found {
		return "", false, err
	}
	isCommit, err := s.verifyCommitObject(ctx, gitDirs, sha)
	if err != nil || !isCommit {
		return "", false, err
	}
	return sha, true, nil
}

// --- Target resolution ------------------------------------------------------

type resolvedTarget struct {
	Project           string
	RunID             string
	RunKind           string
	Branch            string
	BaseRef           string
	BaseSHA           string
	HeadSHA           string
	Available         bool
	UnavailableReason string
	GitDirs           validatedGitDirs
}

func (r resolvedTarget) unavailableSummary() DiffSummary {
	return DiffSummary{
		Project:           r.Project,
		RunID:             r.RunID,
		RunKind:           r.RunKind,
		Branch:            r.Branch,
		BaseRef:           r.BaseRef,
		BaseSHA:           r.BaseSHA,
		HeadSHA:           r.HeadSHA,
		Available:         false,
		UnavailableReason: r.UnavailableReason,
		Files:             []DiffFileEntry{},
	}
}

func (s *DiffService) resolveTarget(ctx context.Context, q DiffQuery, deps DiffDeps) (resolvedTarget, error) {
	controlRepo, reposCanonical, err := resolveControlRepo(q.Project, deps)
	if err != nil {
		return resolvedTarget{}, err
	}
	gitDirs, err := resolveAndValidateGitDirs(ctx, controlRepo, reposCanonical)
	if err != nil {
		return resolvedTarget{}, err
	}
	if err := s.validateRefFormats(ctx, q); err != nil {
		return resolvedTarget{}, err
	}
	attrOK, err := s.checkAttrSourceSupport(ctx)
	if err != nil {
		return resolvedTarget{}, err
	}
	if !attrOK {
		return resolvedTarget{
			Project:           q.Project,
			RunID:             q.RunID,
			Branch:            q.Branch,
			BaseRef:           q.Base,
			Available:         false,
			UnavailableReason: "git-version-unsupported",
			GitDirs:           gitDirs,
		}, nil
	}
	activeInfoAttrs, err := hasActiveRepoInfoAttributes(gitDirs.gitCommonDir)
	if err != nil {
		return resolvedTarget{}, err
	}
	if activeInfoAttrs {
		return resolvedTarget{
			Project:           q.Project,
			RunID:             q.RunID,
			Branch:            q.Branch,
			BaseRef:           q.Base,
			Available:         false,
			UnavailableReason: "repo-attributes-unsupported",
			GitDirs:           gitDirs,
		}, nil
	}
	if q.RunID != "" {
		return s.resolveRunTarget(ctx, q, controlRepo, gitDirs, deps)
	}
	return s.resolveProjectTarget(ctx, q, gitDirs)
}

func (s *DiffService) resolveRunTarget(ctx context.Context, q DiffQuery, controlRepo string, gitDirs validatedGitDirs, deps DiffDeps) (resolvedTarget, error) {
	canonicalize := deps.Realpath
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	raw, err := readBoundedFileInsideAllowMissing(controlRepo, []string{".local", "runs", q.RunID, "manifest.json"}, diffMetaMaxBytes)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return resolvedTarget{}, errors.New("run-not-found")
		}
		if errors.Is(err, errOutsideRoot) {
			return resolvedTarget{}, errors.New("outside-allowlist")
		}
		return resolvedTarget{}, errors.New("invalid-manifest")
	}
	parsed := parseManifest(string(raw))
	if parsed == nil || parsed.RunID != q.RunID || parsed.Project != q.Project {
		return resolvedTarget{}, errors.New("invalid-manifest")
	}
	repoCanon, repoErr := canonicalize(parsed.Repo)
	if repoErr != nil || repoCanon != controlRepo {
		return resolvedTarget{}, errors.New("invalid-manifest")
	}
	if parsed.Kind != "build" && parsed.Kind != "diff" {
		return resolvedTarget{}, errors.New("run has no code diff")
	}
	branch := ""
	if parsed.Branch != nil {
		branch = *parsed.Branch
	}
	res := resolvedTarget{
		Project: q.Project,
		RunID:   q.RunID,
		RunKind: parsed.Kind,
		Branch:  branch,
		GitDirs: gitDirs,
	}

	if parsed.Kind == "diff" {
		if parsed.BaseSHA == nil || parsed.HeadSHA == nil {
			return resolvedTarget{}, errors.New("invalid-manifest")
		}
		res.BaseSHA = *parsed.BaseSHA
		res.HeadSHA = *parsed.HeadSHA
		baseOK, err := s.verifyCommitObject(ctx, gitDirs, res.BaseSHA)
		if err != nil {
			return resolvedTarget{}, err
		}
		headOK, err := s.verifyCommitObject(ctx, gitDirs, res.HeadSHA)
		if err != nil {
			return resolvedTarget{}, err
		}
		if !baseOK || !headOK {
			res.Available = false
			res.UnavailableReason = "commits-pruned"
			return res, nil
		}
		res.Available = true
		return res, nil
	}

	// parsed.Kind == "build"
	if parsed.BaseSHA == nil {
		return resolvedTarget{}, errors.New("invalid-manifest")
	}
	res.BaseSHA = *parsed.BaseSHA
	baseOK, err := s.verifyCommitObject(ctx, gitDirs, res.BaseSHA)
	if err != nil {
		return resolvedTarget{}, err
	}
	if !baseOK {
		res.Available = false
		res.UnavailableReason = "commits-pruned"
		return res, nil
	}
	meta, err := db.GetRunDiffMeta(ctx, deps.DBReader, q.Project, q.RunID)
	if err != nil {
		return resolvedTarget{}, err
	}
	if meta == nil || !meta.Finished || meta.HeadSHA == "" {
		res.Available = false
		res.UnavailableReason = "no-commits-yet"
		return res, nil
	}
	res.HeadSHA = meta.HeadSHA
	headOK, err := s.verifyCommitObject(ctx, gitDirs, res.HeadSHA)
	if err != nil {
		return resolvedTarget{}, err
	}
	if !headOK {
		res.Available = false
		res.UnavailableReason = "commits-pruned"
		return res, nil
	}
	res.Available = true
	return res, nil
}

func (s *DiffService) resolveExplicitBase(ctx context.Context, gitDirs validatedGitDirs, base string) (string, error) {
	switch {
	case strings.HasPrefix(base, "refs/heads/"):
		sha, found, err := s.resolveExactRefCommit(ctx, gitDirs, base, "refs/heads/")
		if err != nil {
			return "", err
		}
		if !found {
			return "", errUnknownBaseRef
		}
		return sha, nil
	case strings.HasPrefix(base, "refs/remotes/"):
		rest := strings.TrimPrefix(base, "refs/remotes/")
		remote, _, hasSlash := strings.Cut(rest, "/")
		if !hasSlash || remote == "" {
			return "", errUnknownBaseRef
		}
		sha, found, err := s.resolveExactRefCommit(ctx, gitDirs, base, "refs/remotes/"+remote+"/")
		if err != nil {
			return "", err
		}
		if !found {
			return "", errUnknownBaseRef
		}
		return sha, nil
	default:
		sha, found, err := s.resolveExactRefCommit(ctx, gitDirs, "refs/heads/"+base, "refs/heads/")
		if err != nil {
			return "", err
		}
		if found {
			return sha, nil
		}
		if remote, _, hasSlash := strings.Cut(base, "/"); hasSlash && remote != "" {
			sha, found, err = s.resolveExactRefCommit(ctx, gitDirs, "refs/remotes/"+base, "refs/remotes/"+remote+"/")
			if err != nil {
				return "", err
			}
			if found {
				return sha, nil
			}
		}
		return "", errUnknownBaseRef
	}
}

func (s *DiffService) resolveDefaultBase(ctx context.Context, gitDirs validatedGitDirs) (branchName, baseRef, sha string, err error) {
	dest, isSym, err := s.gitSymbolicRef(ctx, gitDirs, "refs/remotes/origin/HEAD")
	if err != nil {
		return "", "", "", err
	}
	if isSym && strings.HasPrefix(dest, "refs/remotes/origin/") {
		name := strings.TrimPrefix(dest, "refs/remotes/origin/")
		if name != "" {
			targetSHA, found, showErr := s.gitShowRefVerify(ctx, gitDirs, dest)
			if showErr != nil {
				return "", "", "", showErr
			}
			if found {
				ok, verifyErr := s.verifyCommitObject(ctx, gitDirs, targetSHA)
				if verifyErr != nil {
					return "", "", "", verifyErr
				}
				if ok {
					return name, "origin/" + name, targetSHA, nil
				}
			}
		}
	}
	for _, candidate := range []string{"main", "master"} {
		targetSHA, found, resolveErr := s.resolveExactRefCommit(ctx, gitDirs, "refs/heads/"+candidate, "refs/heads/")
		if resolveErr != nil {
			return "", "", "", resolveErr
		}
		if found {
			return candidate, candidate, targetSHA, nil
		}
	}
	return "", "", "", nil
}

func (s *DiffService) resolveProjectTarget(ctx context.Context, q DiffQuery, gitDirs validatedGitDirs) (resolvedTarget, error) {
	var defaultBranchName, baseRef, baseTargetSHA string
	if q.Base != "" {
		sha, err := s.resolveExplicitBase(ctx, gitDirs, q.Base)
		if err != nil {
			return resolvedTarget{}, err
		}
		baseRef = q.Base
		baseTargetSHA = sha
	} else {
		var err error
		defaultBranchName, baseRef, baseTargetSHA, err = s.resolveDefaultBase(ctx, gitDirs)
		if err != nil {
			return resolvedTarget{}, err
		}
	}

	res := resolvedTarget{
		Project: q.Project,
		Branch:  q.Branch,
		BaseRef: baseRef,
		GitDirs: gitDirs,
	}

	if q.Branch != "" {
		headSHA, found, err := s.resolveExactRefCommit(ctx, gitDirs, "refs/heads/"+q.Branch, "refs/heads/")
		if err != nil {
			return resolvedTarget{}, err
		}
		if !found {
			res.Available = false
			res.UnavailableReason = "branch-not-found"
			return res, nil
		}
		res.HeadSHA = headSHA
		if baseTargetSHA == "" {
			res.Available = false
			res.UnavailableReason = "no-base-branch"
			return res, nil
		}
		mb, mbFound, err := s.gitMergeBase(ctx, gitDirs, baseTargetSHA, headSHA)
		if err != nil {
			return resolvedTarget{}, err
		}
		if !mbFound {
			res.Available = false
			res.UnavailableReason = "no-merge-base"
			return res, nil
		}
		res.BaseSHA = mb
		res.Available = true
		return res, nil
	}

	// Branch omitted: resolve HEAD once via symbolic-ref.
	dest, isSym, err := s.gitSymbolicRef(ctx, gitDirs, "HEAD")
	if err != nil {
		return resolvedTarget{}, err
	}
	var currentBranch, headSHA string
	if isSym {
		if !strings.HasPrefix(dest, "refs/heads/") {
			return resolvedTarget{}, errors.New("unexpected HEAD symbolic target")
		}
		currentBranch = strings.TrimPrefix(dest, "refs/heads/")
		res.Branch = currentBranch
		sha, found, showErr := s.gitShowRefVerify(ctx, gitDirs, "refs/heads/"+currentBranch)
		if showErr != nil {
			return resolvedTarget{}, showErr
		}
		if !found {
			res.Available = false
			res.UnavailableReason = "no-commits"
			return res, nil
		}
		headSHA = sha
	} else {
		sha, found, revErr := s.gitRevParseHead(ctx, gitDirs)
		if revErr != nil {
			return resolvedTarget{}, revErr
		}
		if !found {
			res.Available = false
			res.UnavailableReason = "no-commits"
			return res, nil
		}
		headSHA = sha
	}
	isCommit, err := s.verifyCommitObject(ctx, gitDirs, headSHA)
	if err != nil {
		return resolvedTarget{}, err
	}
	if !isCommit {
		res.Available = false
		res.UnavailableReason = "no-commits"
		return res, nil
	}
	res.HeadSHA = headSHA

	switch {
	case q.Base != "":
		mb, mbFound, err := s.gitMergeBase(ctx, gitDirs, baseTargetSHA, headSHA)
		if err != nil {
			return resolvedTarget{}, err
		}
		if !mbFound {
			res.Available = false
			res.UnavailableReason = "no-merge-base"
			return res, nil
		}
		res.BaseSHA = mb
	case currentBranch == "":
		res.BaseSHA = headSHA
	case defaultBranchName != "" && currentBranch == defaultBranchName:
		remoteSHA, found, err := s.resolveExactRefCommit(ctx, gitDirs, "refs/remotes/origin/"+defaultBranchName, "refs/remotes/origin/")
		if err != nil {
			return resolvedTarget{}, err
		}
		if found && remoteSHA != headSHA {
			res.BaseRef = "origin/" + defaultBranchName
			mb, mbFound, err := s.gitMergeBase(ctx, gitDirs, remoteSHA, headSHA)
			if err != nil {
				return resolvedTarget{}, err
			}
			if !mbFound {
				res.Available = false
				res.UnavailableReason = "no-merge-base"
				return res, nil
			}
			res.BaseSHA = mb
		} else {
			res.BaseSHA = headSHA
		}
	default:
		if baseTargetSHA != "" {
			mb, mbFound, err := s.gitMergeBase(ctx, gitDirs, baseTargetSHA, headSHA)
			if err != nil {
				return resolvedTarget{}, err
			}
			if !mbFound {
				res.Available = false
				res.UnavailableReason = "no-merge-base"
				return res, nil
			}
			res.BaseSHA = mb
		} else {
			res.BaseSHA = headSHA
		}
	}
	res.Available = true
	return res, nil
}

// --- Diff listing & parsing -------------------------------------------------

type rawDiffEntry struct {
	rawPath        string
	rawOldPath     string
	displayPath    string
	displayOldPath string
	status         string
	added          int
	deleted        int
	binary         bool
	sensitive      bool
	unsupported    bool
}

type numstatValue struct {
	added   int
	deleted int
	binary  bool
}

func splitNullTokens(raw string) []string {
	if raw == "" {
		return nil
	}
	trimmed := strings.TrimSuffix(raw, "\x00")
	return strings.Split(trimmed, "\x00")
}

func parseNameStatusZ(raw string) []rawDiffEntry {
	tokens := splitNullTokens(raw)
	entries := make([]rawDiffEntry, 0)
	for i := 0; i < len(tokens); {
		code := tokens[i]
		i++
		if code == "" {
			continue
		}
		var status, oldPath, newPath string
		switch code[0] {
		case 'R':
			if i+1 >= len(tokens) {
				return entries
			}
			oldPath = tokens[i]
			newPath = tokens[i+1]
			i += 2
			status = "renamed"
		case 'C':
			if i+1 >= len(tokens) {
				return entries
			}
			oldPath = tokens[i]
			newPath = tokens[i+1]
			i += 2
			status = "added"
		case 'A':
			if i >= len(tokens) {
				return entries
			}
			newPath = tokens[i]
			i++
			status = "added"
		case 'D':
			if i >= len(tokens) {
				return entries
			}
			newPath = tokens[i]
			i++
			status = "deleted"
		case 'M', 'T':
			if i >= len(tokens) {
				return entries
			}
			newPath = tokens[i]
			i++
			status = "modified"
		default:
			if i >= len(tokens) {
				return entries
			}
			newPath = tokens[i]
			i++
			status = "modified"
		}
		entries = append(entries, rawDiffEntry{
			rawPath:        newPath,
			rawOldPath:     oldPath,
			displayPath:    strings.ToValidUTF8(newPath, "\uFFFD"),
			displayOldPath: strings.ToValidUTF8(oldPath, "\uFFFD"),
			status:         status,
		})
	}
	return entries
}

func parseNumstatZ(raw string) map[string]numstatValue {
	tokens := splitNullTokens(raw)
	out := make(map[string]numstatValue)
	for i := 0; i < len(tokens); {
		rec := tokens[i]
		i++
		if rec == "" {
			continue
		}
		parts := strings.SplitN(rec, "\t", 3)
		if len(parts) != 3 {
			continue
		}
		var oldPath, newPath string
		if parts[2] == "" {
			if i+1 >= len(tokens) {
				break
			}
			oldPath = tokens[i]
			newPath = tokens[i+1]
			i += 2
		} else {
			newPath = parts[2]
		}
		var val numstatValue
		if parts[0] == "-" && parts[1] == "-" {
			val.binary = true
		} else {
			val.added, _ = strconv.Atoi(parts[0])
			val.deleted, _ = strconv.Atoi(parts[1])
		}
		out[newPath+"\x00"+oldPath] = val
	}
	return out
}

func isValidDiffPath(p string) bool {
	return files.StrictRel(p, false) && utf8.ValidString(p)
}

func (s *DiffService) listDiffEntries(ctx context.Context, gitDirs validatedGitDirs, baseSHA, headSHA string) ([]rawDiffEntry, error) {
	if baseSHA == headSHA {
		return nil, nil
	}
	nsRes, nsErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffListMaxBytes,
		"--attr-source="+headSHA,
		"diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all", "-M", "-z", "--name-status",
		baseSHA, headSHA, "--",
	))
	if errors.Is(nsErr, host.ErrOutputCapExceeded) {
		return nil, errors.New("diff-output-too-large")
	}
	if nsErr != nil || nsRes.ExitCode != 0 {
		return nil, gitExecErr(nsErr)
	}

	numRes, numErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffListMaxBytes,
		"--attr-source="+headSHA,
		"diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all", "-M", "-z", "--numstat",
		baseSHA, headSHA, "--",
	))
	if errors.Is(numErr, host.ErrOutputCapExceeded) {
		return nil, errors.New("diff-output-too-large")
	}
	if numErr != nil || numRes.ExitCode != 0 {
		return nil, gitExecErr(numErr)
	}

	entries := parseNameStatusZ(nsRes.Stdout)
	stats := parseNumstatZ(numRes.Stdout)
	for i := range entries {
		e := &entries[i]
		if st, ok := stats[e.rawPath+"\x00"+e.rawOldPath]; ok {
			e.added = st.added
			e.deleted = st.deleted
			e.binary = st.binary
		}
		e.unsupported = !isValidDiffPath(e.rawPath) || (e.rawOldPath != "" && !isValidDiffPath(e.rawOldPath))
		e.sensitive = IsDiffSensitivePath(e.rawPath) || (e.rawOldPath != "" && IsDiffSensitivePath(e.rawOldPath))
		if e.sensitive || e.unsupported {
			e.added = 0
			e.deleted = 0
		}
	}
	return entries, nil
}

// --- Public API: GetSummary & GetFile ---------------------------------------

// GetSummary returns the committed diff file list and metadata for q.
func (s *DiffService) GetSummary(ctx context.Context, q DiffQuery, deps DiffDeps) (DiffSummary, error) {
	if err := validateDiffQueryLexical(q); err != nil {
		return DiffSummary{}, err
	}
	resolved, err := s.resolveTarget(ctx, q, deps)
	if err != nil {
		return DiffSummary{}, err
	}
	if !resolved.Available {
		return resolved.unavailableSummary(), nil
	}
	entries, err := s.listDiffEntries(ctx, resolved.GitDirs, resolved.BaseSHA, resolved.HeadSHA)
	if err != nil {
		return DiffSummary{}, err
	}
	outFiles := make([]DiffFileEntry, 0, min(len(entries), diffMaxFiles))
	totalAdded := 0
	totalDeleted := 0
	for i, e := range entries {
		totalAdded += e.added
		totalDeleted += e.deleted
		if i < diffMaxFiles {
			outFiles = append(outFiles, DiffFileEntry{
				Path:            e.displayPath,
				OldPath:         e.displayOldPath,
				Status:          e.status,
				Added:           e.added,
				Deleted:         e.deleted,
				Binary:          e.binary,
				Sensitive:       e.sensitive,
				UnsupportedPath: e.unsupported,
			})
		}
	}
	return DiffSummary{
		Project:      resolved.Project,
		RunID:        resolved.RunID,
		RunKind:      resolved.RunKind,
		Branch:       resolved.Branch,
		BaseRef:      resolved.BaseRef,
		BaseSHA:      resolved.BaseSHA,
		HeadSHA:      resolved.HeadSHA,
		Available:    true,
		TotalAdded:   totalAdded,
		TotalDeleted: totalDeleted,
		TotalFiles:   len(entries),
		Truncated:    len(entries) > diffMaxFiles,
		Files:        outFiles,
	}, nil
}

type lsTreeEntry struct {
	oid     string
	size    int64
	symlink bool
}

func (s *DiffService) inspectTreeEntry(ctx context.Context, gitDirs validatedGitDirs, commitSHA, expectedPath string) (lsTreeEntry, error) {
	res, err := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes,
		"--literal-pathspecs", "ls-tree", "-l", "-z", commitSHA, "--", expectedPath,
	))
	if err != nil || res.ExitCode != 0 {
		return lsTreeEntry{}, gitExecErr(err)
	}
	records := splitNullTokens(res.Stdout)
	if len(records) != 1 {
		return lsTreeEntry{}, errors.New("file-not-found-in-tree")
	}
	meta, path, ok := strings.Cut(records[0], "\t")
	if !ok || path != expectedPath {
		return lsTreeEntry{}, errors.New("file-not-found-in-tree")
	}
	fields := strings.Fields(meta)
	if len(fields) != 4 {
		return lsTreeEntry{}, errors.New("unexpected ls-tree output")
	}
	mode, objType, oid, sizeStr := fields[0], fields[1], fields[2], fields[3]
	if objType != "blob" {
		return lsTreeEntry{}, errors.New("unsupported-file-mode")
	}
	isSymlink := false
	switch mode {
	case "100644", "100755":
	case "120000":
		isSymlink = true
	default:
		return lsTreeEntry{}, errors.New("unsupported-file-mode")
	}
	if !isLowerHex40(oid) {
		return lsTreeEntry{}, errors.New("unexpected ls-tree oid")
	}
	size, parseErr := strconv.ParseInt(sizeStr, 10, 64)
	if parseErr != nil || size < 0 {
		return lsTreeEntry{}, errors.New("unexpected ls-tree size")
	}
	return lsTreeEntry{
		oid:     oid,
		size:    size,
		symlink: isSymlink,
	}, nil
}

type blobReadResult struct {
	content  string
	tooLarge bool
	binary   bool
}

func (s *DiffService) readBlob(ctx context.Context, gitDirs validatedGitDirs, oid string) (blobReadResult, error) {
	res, err := s.runner.Run(ctx, diffGitCommand(gitDirs, diffBlobMaxBytes+1, "cat-file", "blob", oid))
	if errors.Is(err, host.ErrOutputCapExceeded) {
		return blobReadResult{tooLarge: true}, nil
	}
	if err != nil || res.ExitCode != 0 {
		return blobReadResult{}, gitExecErr(err)
	}
	raw := []byte(res.Stdout)
	if int64(len(raw)) > diffBlobMaxBytes {
		return blobReadResult{tooLarge: true}, nil
	}
	if files.IsBinary(raw) || !utf8.Valid(raw) {
		return blobReadResult{binary: true}, nil
	}
	return blobReadResult{content: res.Stdout}, nil
}

func isRangeDisappearedReason(reason string) bool {
	switch reason {
	case "commits-pruned", "no-commits-yet", "branch-not-found", "no-base-branch", "no-merge-base", "no-commits":
		return true
	default:
		return false
	}
}

// GetFile returns original and modified blob contents for one file in the
// resolved diff, enforcing stale checks, path membership, sensitive masking,
// size caps, and UTF-8/binary detection.
func (s *DiffService) GetFile(ctx context.Context, q DiffFileQuery, deps DiffDeps) (DiffFileContent, error) {
	if err := validateDiffQueryLexical(q.DiffQuery); err != nil {
		return DiffFileContent{}, err
	}
	if !isValidDiffPath(q.Path) {
		return DiffFileContent{}, errInvalidParams
	}
	if (q.BaseSHA != "" && !isLowerHex40(q.BaseSHA)) || (q.HeadSHA != "" && !isLowerHex40(q.HeadSHA)) {
		return DiffFileContent{}, errInvalidParams
	}

	hasRangeCheck := q.BaseSHA != "" || q.HeadSHA != ""
	resolved, err := s.resolveTarget(ctx, q.DiffQuery, deps)
	if err != nil {
		if hasRangeCheck && errors.Is(err, errUnknownBaseRef) {
			return DiffFileContent{Path: q.Path, Stale: true}, nil
		}
		return DiffFileContent{}, err
	}
	if !resolved.Available {
		if hasRangeCheck && isRangeDisappearedReason(resolved.UnavailableReason) {
			return DiffFileContent{Path: q.Path, Stale: true}, nil
		}
		return DiffFileContent{}, errors.New(resolved.UnavailableReason)
	}
	if hasRangeCheck {
		if (q.BaseSHA != "" && resolved.BaseSHA != q.BaseSHA) || (q.HeadSHA != "" && resolved.HeadSHA != q.HeadSHA) {
			return DiffFileContent{Path: q.Path, Stale: true}, nil
		}
	}

	entries, err := s.listDiffEntries(ctx, resolved.GitDirs, resolved.BaseSHA, resolved.HeadSHA)
	if err != nil {
		return DiffFileContent{}, err
	}
	var matched *rawDiffEntry
	for i := range entries {
		if entries[i].rawPath == q.Path {
			matched = &entries[i]
			break
		}
	}
	if matched == nil || matched.unsupported {
		return DiffFileContent{}, errInvalidParams
	}
	if matched.sensitive {
		return DiffFileContent{
			Path:      matched.displayPath,
			OldPath:   matched.displayOldPath,
			Status:    matched.status,
			Sensitive: true,
		}, nil
	}

	needBase := matched.status == "modified" || matched.status == "deleted" || matched.status == "renamed"
	needHead := matched.status == "added" || matched.status == "modified" || matched.status == "renamed"
	basePath := matched.rawPath
	if matched.status == "renamed" {
		basePath = matched.rawOldPath
	}

	var baseTree, headTree lsTreeEntry
	if needBase {
		baseTree, err = s.inspectTreeEntry(ctx, resolved.GitDirs, resolved.BaseSHA, basePath)
		if err != nil {
			return DiffFileContent{}, err
		}
	}
	if needHead {
		headTree, err = s.inspectTreeEntry(ctx, resolved.GitDirs, resolved.HeadSHA, matched.rawPath)
		if err != nil {
			return DiffFileContent{}, err
		}
	}

	symlink := (needBase && baseTree.symlink) || (needHead && headTree.symlink)
	if (needBase && baseTree.size > diffBlobMaxBytes) || (needHead && headTree.size > diffBlobMaxBytes) {
		return DiffFileContent{
			Path:     matched.displayPath,
			OldPath:  matched.displayOldPath,
			Status:   matched.status,
			TooLarge: true,
			Symlink:  symlink,
		}, nil
	}

	var origRes, modRes blobReadResult
	if needBase {
		origRes, err = s.readBlob(ctx, resolved.GitDirs, baseTree.oid)
		if err != nil {
			return DiffFileContent{}, err
		}
	}
	if needHead {
		modRes, err = s.readBlob(ctx, resolved.GitDirs, headTree.oid)
		if err != nil {
			return DiffFileContent{}, err
		}
	}
	if origRes.tooLarge || modRes.tooLarge {
		return DiffFileContent{
			Path:     matched.displayPath,
			OldPath:  matched.displayOldPath,
			Status:   matched.status,
			TooLarge: true,
			Symlink:  symlink,
		}, nil
	}
	if origRes.binary || modRes.binary {
		return DiffFileContent{
			Path:    matched.displayPath,
			OldPath: matched.displayOldPath,
			Status:  matched.status,
			Binary:  true,
			Symlink: symlink,
		}, nil
	}
	return DiffFileContent{
		Path:     matched.displayPath,
		OldPath:  matched.displayOldPath,
		Status:   matched.status,
		Original: origRes.content,
		Modified: modRes.content,
		Symlink:  symlink,
	}, nil
}
