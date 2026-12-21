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
)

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
