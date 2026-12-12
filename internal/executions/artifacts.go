package executions

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

var ArtifactWarnings = []string{
	"root-unavailable", "manifest-missing", "manifest-invalid",
	"report-missing", "tests-missing", "worktree-unavailable",
}

type ArtifactLink struct {
	Rel string `json:"rel"`
}

type ExecutionArtifactFacts struct {
	Destination  string
	RunID        string
	Branch       *string
	BranchSource *string
	Report       *ArtifactLink
	Tests        *ArtifactLink
	Warnings     []string
}

type ExecutionArtifactInternal struct {
	ManifestPath *string
	Repo         *string
}

func ArtifactKey(destination, runID string) string { return destination + "/" + runID }

type GitProbe func(ctx context.Context, args []string, cwd string) (string, bool)

type ArtifactDeps struct {
	ReposRoot        string
	Now              func() time.Time
	Budget           *InspectionBudget
	GitProbe         GitProbe
	DiscoveryTimeout time.Duration
	FsTimeout        time.Duration
	GitTimeout       time.Duration
	Realpath         func(string) (string, error)
	Tmux             func(context.Context) (string, error)
	Proc             ProcReader
}

func containedPath(base, candidate string) bool {
	rel, err := filepath.Rel(base, candidate)
	if err != nil {
		return false
	}
	return rel == "" || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel))
}

func defaultRealpath(path string) (string, error) { return filepath.EvalSymlinks(path) }

func defaultGitProbe(ctx context.Context, args []string, cwd string) (string, bool) {
	runner := host.ExecRunner{}
	result, err := runner.Run(ctx, host.Command{Name: "git", Args: args, Dir: cwd, Timeout: time.Second, MaxBytes: 16 * 1024})
	if err != nil {
		return "", false
	}
	return result.Stdout, true
}

// CanonicalOwner mirrors the projects.ts owner resolution.
func CanonicalOwner(ctx context.Context, cwd string, probe GitProbe) (string, bool) {
	if cwd == "" || probe == nil {
		return "", false
	}
	output, ok := probe(ctx, []string{"rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"}, cwd)
	if !ok {
		return "", false
	}
	lines := make([]string, 0)
	for _, raw := range strings.Split(output, "\n") {
		line := strings.TrimSpace(strings.TrimSuffix(raw, "\r"))
		if line != "" {
			lines = append(lines, line)
		}
	}
	if len(lines) < 2 {
		return "", false
	}
	gitdir := resolveAgainst(cwd, lines[0])
	common := resolveAgainst(cwd, lines[1])
	if gitdir == common {
		top, ok := probe(ctx, []string{"rev-parse", "--show-toplevel"}, cwd)
		if !ok || strings.TrimSpace(top) == "" {
			return "", false
		}
		return resolveAgainst(cwd, strings.TrimSpace(top)), true
	}
	listed, ok := probe(ctx, []string{"worktree", "list", "--porcelain"}, cwd)
	if !ok {
		return "", false
	}
	for _, raw := range strings.Split(listed, "\n") {
		line := strings.TrimSpace(strings.TrimSuffix(raw, "\r"))
		if strings.HasPrefix(line, "worktree ") {
			path := strings.TrimSpace(strings.TrimPrefix(line, "worktree "))
			if path == "" {
				return "", false
			}
			return resolveAgainst(cwd, path), true
		}
	}
	return "", false
}

func resolveAgainst(cwd, path string) string {
	if filepath.IsAbs(path) {
		return filepath.Clean(path)
	}
	return filepath.Join(cwd, path)
}

var (
	projectLabelRe    = regexp.MustCompile(`^[\x20-\x7e]{1,64}$`)
	errOutsideRoot    = errors.New("outside root")
	errNotRegularFile = errors.New("not a regular file")
	errFileTooLarge   = errors.New("too large")
	errNotDirectory   = errors.New("not a directory")
)

func isLowerHex40(s string) bool {
	if len(s) != 40 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

func readBoundedFile(path string, cap int64) ([]byte, error) {
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	file := os.NewFile(uintptr(fd), path)
	defer func() { _ = file.Close() }()
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		return nil, err
	}
	if st.Mode&unix.S_IFMT != unix.S_IFREG {
		return nil, errNotRegularFile
	}
	if st.Size > cap {
		return nil, errFileTooLarge
	}
	data, err := io.ReadAll(io.LimitReader(file, cap+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > cap {
		return nil, errFileTooLarge
	}
	return data, nil
}

func resolveContainedPath(canonicalize func(string) (string, error), rootCanonical, path string) (string, string, error) {
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	canonParent, err := canonicalize(filepath.Dir(path))
	if err != nil || !containedPath(rootCanonical, canonParent) {
		return "", "", errOutsideRoot
	}
	resolved := filepath.Join(canonParent, filepath.Base(path))
	canonFull, err := canonicalize(resolved)
	if err != nil || !containedPath(rootCanonical, canonFull) {
		return "", "", errOutsideRoot
	}
	return resolved, canonFull, nil
}

func readBoundedFileInside(path, rootCanonical string, cap int64, canonicalize func(string) (string, error)) ([]byte, string, error) {
	resolved, canonFull, err := resolveContainedPath(canonicalize, rootCanonical, path)
	if err != nil {
		return nil, "", err
	}
	data, err := readBoundedFile(resolved, cap)
	if err != nil {
		return nil, "", err
	}
	return data, canonFull, nil
}

// readBoundedFileInsideAllowMissing walks relSegments downward from
// rootCanonical via os.Lstat without following symlinks at any step.
// Missing intermediate directories or leaf files return os.ErrNotExist;
// any symlink segment (including dangling symlinks) or invalid segment
// returns errOutsideRoot.
func readBoundedFileInsideAllowMissing(rootCanonical string, relSegments []string, cap int64) ([]byte, error) {
	if rootCanonical == "" || len(relSegments) == 0 {
		return nil, errOutsideRoot
	}
	cur := rootCanonical
	for i, seg := range relSegments {
		if seg == "" || seg == "." || seg == ".." || strings.ContainsAny(seg, "/\\\x00") {
			return nil, errOutsideRoot
		}
		cur = filepath.Join(cur, seg)
		if !containedPath(rootCanonical, cur) {
			return nil, errOutsideRoot
		}
		fi, err := os.Lstat(cur)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return nil, os.ErrNotExist
			}
			return nil, err
		}
		if fi.Mode()&os.ModeSymlink != 0 {
			return nil, errOutsideRoot
		}
		if i < len(relSegments)-1 {
			if !fi.IsDir() {
				return nil, errNotDirectory
			}
			continue
		}
		if !fi.Mode().IsRegular() {
			return nil, errNotRegularFile
		}
	}
	data, err := readBoundedFile(cur, cap)
	if err != nil {
		if errors.Is(err, unix.ELOOP) {
			return nil, errOutsideRoot
		}
		return nil, err
	}
	return data, nil
}

func regularFileInside(path, rootCanonical string, deps ArtifactDeps) bool {
	canonicalize := deps.Realpath
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	resolved, _, err := resolveContainedPath(canonicalize, rootCanonical, path)
	if err != nil {
		return false
	}
	fd, err := unix.Open(resolved, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return false
	}
	file := os.NewFile(uintptr(fd), resolved)
	defer func() { _ = file.Close() }()
	var st unix.Stat_t
	return unix.Fstat(fd, &st) == nil && st.Mode&unix.S_IFMT == unix.S_IFREG
}

type manifest struct {
	RunID         string
	Project       string
	Repo          string
	Worktree      *string
	Branch        *string
	Kind          string
	Role          string
	BaseSHA       *string
	HeadSHA       *string
	Runtime       *string
	Model         *string
	Phase         *string
	DispatchStart *string
	Session       *string
}

func boundedManifestString(value any, cap int) *string {
	text, ok := value.(string)
	if !ok || text == "" || len(text) > cap || hasControlRune(text) {
		return nil
	}
	return &text
}

func hasControlRune(text string) bool {
	for _, r := range text {
		if r <= 0x1f || r == 0x7f {
			return true
		}
	}
	return false
}

func parseManifest(raw string) *manifest {
	var value any
	if err := json.Unmarshal([]byte(raw), &value); err != nil {
		return nil
	}
	obj, ok := value.(map[string]any)
	if !ok {
		return nil
	}
	runID := boundedManifestString(obj["run_id"], 64)
	project := boundedManifestString(obj["project"], 64)
	repo := boundedManifestString(obj["repo"], 512)
	if runID == nil || project == nil || repo == nil {
		return nil
	}
	kind, _ := obj["kind"].(string)
	if kind != "build" && kind != "spec" && kind != "plan" && kind != "diff" && kind != "merge" {
		return nil
	}
	role, _ := obj["role"].(string)
	if role != "builder" && role != "reviewer" {
		return nil
	}
	branch := boundedManifestString(obj["branch"], 512)
	var target *string
	if kind == "build" || kind == "diff" {
		target = boundedManifestString(obj["target"], 512)
	}
	if branch == nil {
		branch = target
	}
	worktree := boundedManifestString(obj["worktree"], 512)
	var baseSHA, headSHA *string
	if v, ok := obj["base_sha"].(string); ok && isLowerHex40(v) {
		s := v
		baseSHA = &s
	}
	if v, ok := obj["head_sha"].(string); ok && isLowerHex40(v) {
		s := v
		headSHA = &s
	}
	runtime := boundedManifestString(obj["runtime"], 64)
	model := boundedManifestString(obj["model"], core.WorkflowLimitModel)
	phase := boundedManifestString(obj["phase"], 64)
	dispatchStart := boundedManifestString(obj["dispatch_start"], 64)
	session := boundedManifestString(obj["session"], core.WorkflowLimitSession)
	return &manifest{
		RunID: *runID, Project: *project, Repo: *repo, Worktree: worktree,
		Branch: branch, Kind: kind, Role: role, BaseSHA: baseSHA, HeadSHA: headSHA,
		Runtime: runtime, Model: model, Phase: phase, DispatchStart: dispatchStart, Session: session,
	}
}
