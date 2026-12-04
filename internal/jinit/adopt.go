package jinit

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

func readerError(step string) error {
	return &refusal{code: "command-failed: " + step}
}

func (o *options) probe(argv []string, cwd, step string) (Result, error) {
	result, err := o.run(context.Background(), argv, cwd)
	if err != nil {
		return Result{}, readerError(step)
	}
	return result, nil
}

func (o *options) runOK(argv []string, cwd, step, prefix string) (Result, error) {
	result, err := o.probe(argv, cwd, step)
	if err != nil {
		return Result{}, &refusal{code: prefix + ": " + step}
	}
	if result.Code != 0 {
		return Result{}, &refusal{code: prefix + ": " + step}
	}
	return result, nil
}

func (o *options) gitMetadataPath(canonical string, argv []string, step string) (string, error) {
	result, err := o.runOK(argv, canonical, step, "command-failed")
	if err != nil {
		return "", err
	}
	raw := strings.TrimSpace(result.Stdout)
	if raw == "" {
		return "", readerError(step)
	}
	found := raw
	if !filepath.IsAbs(found) {
		found = filepath.Join(canonical, found)
	}
	resolved, err := resolvePath(found)
	if err != nil {
		return "", &refusal{code: "path-outside-allowlist"}
	}
	return resolved, nil
}

func (o *options) canonicalAllowlistRoot() string {
	if evalRoot, err := filepath.EvalSymlinks(o.allowlistRoot); err == nil {
		return evalRoot
	}
	return o.allowlistRoot
}

func (o *options) validateGitCommonDir(canonical string) (string, error) {
	root := o.canonicalAllowlistRoot()
	common, err := o.gitMetadataPath(canonical,
		[]string{"git", "rev-parse", "--git-common-dir"}, "git rev-parse --git-common-dir")
	if err != nil {
		return "", err
	}
	if !containsPath(common, root) {
		return "", &refusal{code: "path-outside-allowlist"}
	}
	gitDir, err := o.gitMetadataPath(canonical,
		[]string{"git", "rev-parse", "--git-dir"}, "git rev-parse --git-dir")
	if err != nil {
		return "", err
	}
	if !containsPath(gitDir, root) {
		return "", &refusal{code: "path-outside-allowlist"}
	}
	return common, nil
}

func (o *options) validateAdoptionPaths(canonical string) error {
	gitignore := filepath.Join(canonical, ".gitignore")
	if info, err := os.Lstat(gitignore); err == nil && !info.Mode().IsRegular() {
		return readerError("gitignore")
	}
	for _, rel := range baselineDirs {
		dest, err := o.resolveDest(canonical, rel)
		if err != nil {
			return err
		}
		if info, err := os.Lstat(dest); err == nil && !info.IsDir() {
			return &refusal{code: "command-failed: " + rel}
		}
	}
	for _, rel := range []string{".local/handoff.md", "CLAUDE.md", ".jax-os/status.md"} {
		dest, err := o.resolveDest(canonical, rel)
		if err != nil {
			return err
		}
		if info, err := os.Lstat(dest); err == nil && !info.Mode().IsRegular() {
			return &refusal{code: "command-failed: " + rel}
		}
	}
	return nil
}

func (o *options) resolveDest(canonical, relative string) (string, error) {
	dest, err := resolvePath(filepath.Join(canonical, relative))
	if err != nil {
		return "", &refusal{code: "path-outside-allowlist"}
	}
	if !containsPath(dest, canonical) || !containsPath(dest, o.allowlistRoot) {
		return "", &refusal{code: "path-outside-allowlist"}
	}
	parent, err := resolvePath(filepath.Dir(dest))
	if err != nil || !containsPath(parent, canonical) || !containsPath(parent, o.allowlistRoot) {
		return "", &refusal{code: "path-outside-allowlist"}
	}
	return dest, nil
}

func (o *options) excludeDestination(canonical string) (string, string, error) {
	common, err := o.validateGitCommonDir(canonical)
	if err != nil {
		return "", "", err
	}
	root := o.canonicalAllowlistRoot()
	expected := filepath.Join(common, "info", "exclude")
	if isSymlink(expected) || isSymlink(filepath.Dir(expected)) {
		return "", "", &refusal{code: "path-outside-allowlist"}
	}
	exclude, err := o.gitMetadataPath(canonical,
		[]string{"git", "rev-parse", "--git-path", "info/exclude"}, "git rev-parse --git-path info/exclude")
	if err != nil {
		return "", "", err
	}
	if exclude != expected || !containsPath(exclude, common) || !containsPath(exclude, root) {
		return "", "", &refusal{code: "path-outside-allowlist"}
	}
	if !containsPath(filepath.Dir(exclude), common) || !containsPath(filepath.Dir(exclude), root) {
		return "", "", &refusal{code: "path-outside-allowlist"}
	}
	return common, exclude, nil
}

func isSymlink(path string) bool {
	info, err := os.Lstat(path)
	return err == nil && info.Mode()&os.ModeSymlink != 0
}

func (o *options) isTracked(canonical, rel string) bool {
	result, err := o.run(context.Background(), []string{"git", "ls-files", "--error-unmatch", "--", rel}, canonical)
	return err == nil && result.Code == 0
}

func (o *options) adoptionIgnoreEntries(canonical string) []string {
	entries := []string{"/.local/", "/.jax-os/"}
	if !o.isTracked(canonical, "AGENTS.md") {
		entries = append(entries, "/AGENTS.md")
	}
	if !o.isTracked(canonical, "CLAUDE.md") {
		entries = append(entries, "/CLAUDE.md")
	}
	return entries
}

func readTextOrEmpty(path, step string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", nil
		}
		return "", readerError(step)
	}
	return string(raw), nil
}

func appendMissingEntries(text string, entries []string) (string, bool) {
	lines := strings.Split(text, "\n")
	missing := make([]string, 0, len(entries))
	for _, entry := range entries {
		found := false
		for _, line := range lines {
			if line == entry {
				found = true
				break
			}
		}
		if !found {
			missing = append(missing, entry)
		}
	}
	if len(missing) == 0 {
		return "", false
	}
	prefix := ""
	if text != "" && !strings.HasSuffix(text, "\n") {
		prefix = "\n"
	}
	var builder strings.Builder
	builder.WriteString(text)
	builder.WriteString(prefix)
	for _, entry := range missing {
		builder.WriteString(entry)
		builder.WriteString("\n")
	}
	return builder.String(), true
}

func (o *options) gitConfigValue(canonical, key string) string {
	result, err := o.run(context.Background(), []string{"git", "config", "--get", key}, canonical)
	if err != nil || result.Code != 0 {
		return ""
	}
	return strings.TrimSpace(result.Stdout)
}

func (o *options) prospectiveIgnores(canonical, excludeText string, planned []string) error {
	temp, err := os.MkdirTemp("", "jax-init-")
	if err != nil {
		return readerError("check-ignore")
	}
	defer func() { _ = os.RemoveAll(temp) }()
	meta := filepath.Join(temp, "meta")
	if _, err := o.runOK([]string{"git", "init", "--bare", "--template=", meta}, canonical,
		"git init temporary metadata", "command-failed"); err != nil {
		return err
	}
	info := filepath.Join(meta, "info")
	if err := os.MkdirAll(info, 0o755); err != nil {
		return readerError("check-ignore")
	}
	if err := os.WriteFile(filepath.Join(info, "exclude"), []byte(excludeText), 0o644); err != nil {
		return readerError("check-ignore")
	}
	base := []string{"git", "--git-dir=" + meta, "--work-tree=" + canonical, "-c", "core.bare=false"}
	if excludesFile := o.gitConfigValue(canonical, "core.excludesFile"); excludesFile != "" {
		base = append(base, "-c", "core.excludesFile="+excludesFile)
	}
	if ignoreCase := o.gitConfigValue(canonical, "core.ignoreCase"); ignoreCase != "" {
		base = append(base, "-c", "core.ignoreCase="+ignoreCase)
	}
	for _, rel := range planned {
		argv := append(append([]string{}, base...), "check-ignore", "--no-index", "--quiet", rel)
		result, err := o.run(context.Background(), argv, canonical)
		if err != nil {
			return readerError("check-ignore")
		}
		if result.Code == 1 {
			return &refusal{code: "ignore-conflict: " + rel}
		}
		if result.Code != 0 {
			return readerError("check-ignore")
		}
	}
	return nil
}

func (o *options) bootstrapAdoptionExcludes(canonical string, dryRun bool, st *state) error {
	common, exclude, err := o.excludeDestination(canonical)
	if err != nil {
		return err
	}
	current, err := readTextOrEmpty(exclude, "excludes")
	if err != nil {
		return err
	}
	entries := o.adoptionIgnoreEntries(canonical)
	updated, changed := appendMissingEntries(current, entries)
	plannedText := current
	if changed {
		plannedText = updated
	}
	planned := []string{".local/scratch/init-probe", ".jax-os/status.md"}
	for _, entry := range entries {
		if entry == "/AGENTS.md" || entry == "/CLAUDE.md" {
			planned = append(planned, strings.Trim(entry, "/"))
		}
	}
	if err := o.prospectiveIgnores(canonical, plannedText, planned); err != nil {
		return err
	}
	if changed && !dryRun {
		if err := o.appendAdoptionExclude(common, exclude, updated[len(current):]); err != nil {
			return err
		}
	}
	if changed {
		label := exclude
		if containsPath(exclude, canonical) {
			if rel, err := filepath.Rel(canonical, exclude); err == nil {
				label = rel
			}
		}
		st.record("create", label)
	}
	return nil
}

func (o *options) appendAdoptionExclude(common, exclude, addition string) error {
	infoDir := filepath.Dir(exclude)
	if err := os.Mkdir(infoDir, 0o755); err != nil && !errors.Is(err, os.ErrExist) {
		return readerError("excludes")
	}
	infoStat, err := os.Lstat(infoDir)
	if err != nil {
		return readerError("excludes")
	}
	if infoStat.Mode()&os.ModeSymlink != 0 {
		return &refusal{code: "path-outside-allowlist"}
	}
	if !infoStat.IsDir() {
		return readerError("excludes")
	}
	root := o.canonicalAllowlistRoot()
	resolvedInfo, err := resolvePath(infoDir)
	if err != nil || resolvedInfo != filepath.Join(common, "info") || !containsPath(resolvedInfo, common) || !containsPath(resolvedInfo, root) {
		return &refusal{code: "path-outside-allowlist"}
	}
	if isSymlink(exclude) {
		return &refusal{code: "path-outside-allowlist"}
	}
	fd, err := os.OpenFile(exclude, os.O_WRONLY|os.O_CREATE|os.O_APPEND|syscall.O_NOFOLLOW, 0o644)
	if err != nil {
		return readerError("excludes")
	}
	if _, err := fd.WriteString(addition); err != nil {
		_ = fd.Close()
		return readerError("excludes")
	}
	if err := fd.Close(); err != nil {
		return readerError("excludes")
	}
	return nil
}
