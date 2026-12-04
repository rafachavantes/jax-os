package workflow

import (
	"context"
	"path/filepath"
	"strings"
	"sync"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

// OwnerResolver resolves the canonical project owner for a thread cwd.
type OwnerResolver func(ctx context.Context, cwd string) (string, bool)

func resolveThreadOwners(ctx context.Context, threads []core.CodexThread, ownerFor OwnerResolver, cache *core.SingleFlightCache[string, string]) {
	cwds := make([]string, 0)
	seen := make(map[string]struct{})
	for _, t := range threads {
		if t.Cwd == "" {
			continue
		}
		if _, ok := seen[t.Cwd]; ok {
			continue
		}
		seen[t.Cwd] = struct{}{}
		cwds = append(cwds, t.Cwd)
	}
	owners := make(map[string]string, len(cwds))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, cwd := range cwds {
		wg.Add(1)
		go func(cwd string) {
			defer wg.Done()
			var value string
			if cache != nil {
				v, err := cache.GetOrCompute(ctx, cwd, func(ctx context.Context) (string, error) {
					owner, _ := ownerFor(ctx, cwd)
					return owner, nil
				})
				if err != nil {
					return
				}
				value = v
			} else {
				owner, _ := ownerFor(ctx, cwd)
				value = owner
			}
			if value == "" {
				return
			}
			mu.Lock()
			owners[cwd] = value
			mu.Unlock()
		}(cwd)
	}
	wg.Wait()
	for i := range threads {
		if owner, ok := owners[threads[i].Cwd]; ok {
			value := owner
			threads[i].Owner = &value
		}
	}
}

func defaultOwnerResolver(runner host.CmdRunner) OwnerResolver {
	return func(ctx context.Context, cwd string) (string, bool) {
		probe := func(args ...string) (string, bool) {
			result, err := runner.Run(ctx, host.Command{
				Name: "git", Args: args, Dir: cwd, Timeout: CodexTimeout, MaxBytes: 1 << 20,
			})
			if err != nil {
				return "", false
			}
			return result.Stdout, true
		}
		raw, ok := probe("rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir")
		if !ok {
			return "", false
		}
		lines := splitNonEmptyLines(raw)
		if len(lines) < 2 {
			return "", false
		}
		gitDir := resolveAgainst(cwd, lines[0])
		commonDir := resolveAgainst(cwd, lines[1])
		if gitDir == commonDir {
			top, ok := probe("rev-parse", "--show-toplevel")
			if !ok || strings.TrimSpace(top) == "" {
				return "", false
			}
			return filepath.Base(resolveAgainst(cwd, strings.TrimSpace(top))), true
		}
		listed, ok := probe("worktree", "list", "--porcelain")
		if !ok {
			return "", false
		}
		for _, line := range splitNonEmptyLines(listed) {
			if strings.HasPrefix(line, "worktree ") {
				p := strings.TrimSpace(strings.TrimPrefix(line, "worktree "))
				if p == "" {
					return "", false
				}
				return filepath.Base(resolveAgainst(cwd, p)), true
			}
		}
		return "", false
	}
}

func resolveAgainst(cwd, path string) string {
	if filepath.IsAbs(path) {
		return filepath.Clean(path)
	}
	return filepath.Join(cwd, path)
}

func splitNonEmptyLines(raw string) []string {
	out := make([]string, 0)
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line != "" {
			out = append(out, line)
		}
	}
	return out
}
