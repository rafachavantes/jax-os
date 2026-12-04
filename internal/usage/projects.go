package usage

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/db"
)

// ProjectResolverDeps is the injectable project-ownership ladder.
type ProjectResolverDeps struct {
	ReposRoot     string
	DirExists     func(string) bool
	Owner         func(context.Context, string) string
	KnownProjects func() []string
}

func relativeInsideRoot(cwd, reposRoot string) *string {
	if cwd == "" || !filepath.IsAbs(cwd) {
		return nil
	}
	rel, err := filepath.Rel(reposRoot, cwd)
	if err != nil || rel == "." || rel == "" || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return nil
	}
	return &rel
}

// projectFromGoneCwd resolves a removed worktree path to its known project.
func projectFromGoneCwd(cwd, reposRoot string, known []string) *string {
	rel := relativeInsideRoot(cwd, reposRoot)
	if rel == nil {
		return nil
	}
	for _, segment := range strings.Split(*rel, string(filepath.Separator)) {
		exact := false
		for _, name := range known {
			if segment == name {
				exact = true
				break
			}
		}
		if exact {
			value := segment
			return &value
		}
		var match string
		for _, name := range known {
			if strings.HasPrefix(segment, name+"-") && len(name) > len(match) {
				match = name
			}
		}
		if match != "" {
			return &match
		}
	}
	return nil
}

func gitOwner(ctx context.Context, cwd string) string {
	run := func(args ...string) (string, bool) {
		command := exec.CommandContext(ctx, "git", args...)
		command.Dir = cwd
		output, err := command.Output()
		if err != nil {
			return "", false
		}
		return strings.TrimSpace(string(output)), true
	}
	raw, ok := run("rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir")
	if !ok {
		return ""
	}
	lines := strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n")
	filtered := make([]string, 0, len(lines))
	for _, line := range lines {
		if trimmed := strings.TrimSpace(line); trimmed != "" {
			filtered = append(filtered, trimmed)
		}
	}
	if len(filtered) < 2 {
		return ""
	}
	gitDir := filepath.Clean(filtered[0])
	common := filepath.Clean(filtered[1])
	if gitDir == common {
		top, ok := run("rev-parse", "--show-toplevel")
		if !ok || top == "" {
			return ""
		}
		return filepath.Base(filepath.Clean(top))
	}
	listed, ok := run("worktree", "list", "--porcelain")
	if !ok {
		return ""
	}
	for _, line := range strings.Split(listed, "\n") {
		if strings.HasPrefix(line, "worktree ") {
			value := strings.TrimSpace(strings.TrimPrefix(line, "worktree "))
			if value == "" {
				return ""
			}
			return filepath.Base(filepath.Clean(value))
		}
	}
	return ""
}

// DefaultProjectResolverDeps builds the production resolver ladder.
func DefaultProjectResolverDeps(reposRoot string) ProjectResolverDeps {
	return ProjectResolverDeps{
		ReposRoot: reposRoot,
		DirExists: func(path string) bool {
			info, err := os.Stat(path)
			return err == nil && info.IsDir()
		},
		Owner: gitOwner,
		KnownProjects: func() []string {
			entries, err := os.ReadDir(reposRoot)
			if err != nil {
				return nil
			}
			out := make([]string, 0, len(entries))
			for _, entry := range entries {
				if entry.IsDir() || entry.Type()&os.ModeSymlink != 0 {
					out = append(out, entry.Name())
				}
			}
			return out
		},
	}
}

// ResolveUsageProjects applies the live-cwd, gone-cwd, then workflow-event
// ladder to every unresolved group.
func ResolveUsageProjects(ctx context.Context, handle *db.DbHandle, deps ProjectResolverDeps) (int64, int64) {
	groups, err := db.ListUnresolvedUsageProjectGroups(ctx, handle.Reader())
	if err != nil {
		return 0, 1
	}
	ownerCache := map[string]string{}
	var known []string
	knownProjects := func() []string {
		if known == nil {
			known = deps.KnownProjects()
		}
		return known
	}
	var resolved, failed int64
	for _, group := range groups {
		project := ""
		if group.Cwd != nil && relativeInsideRoot(*group.Cwd, deps.ReposRoot) != nil {
			if deps.DirExists(*group.Cwd) {
				owner, cached := ownerCache[*group.Cwd]
				if !cached {
					owner = deps.Owner(ctx, *group.Cwd)
					ownerCache[*group.Cwd] = owner
				}
				project = owner
			}
			if project == "" {
				if value := projectFromGoneCwd(*group.Cwd, deps.ReposRoot, knownProjects()); value != nil {
					project = *value
				}
			}
		}
		if project == "" {
			value, err := db.LookupWorkflowEventProjectBySession(ctx, handle.Reader(), group.SessionID)
			if err != nil {
				failed++
				continue
			}
			if value != nil {
				project = *value
			}
			if project == "" && group.ParentID != nil {
				value, err := db.LookupWorkflowEventProjectBySession(ctx, handle.Reader(), *group.ParentID)
				if err != nil {
					failed++
					continue
				}
				if value != nil {
					project = *value
				}
			}
		}
		if project == "" {
			continue
		}
		if _, err := db.UpdateUsageProjectGroup(ctx, handle.Writer(), group, project); err != nil {
			failed++
			continue
		}
		resolved++
	}
	return resolved, failed
}
