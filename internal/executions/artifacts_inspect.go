package executions

import (
	"context"
	"os"
	"path/filepath"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func emptyArtifactFacts(destination, runID, warning string) ExecutionArtifactFacts {
	return ExecutionArtifactFacts{
		Destination: destination, RunID: runID, Warnings: []string{warning},
	}
}

func budgetRealpath(budget BudgetLike, timeout time.Duration, canonicalize func(string) (string, error), path string) (string, error) {
	return runBudgeted(budget, timeout, func() (string, error) {
		return canonicalize(path)
	})
}

func budgetRegularFileInside(budget BudgetLike, timeout time.Duration, path, rootCanonical string, deps ArtifactDeps) bool {
	ok, err := runBudgeted(budget, timeout, func() (bool, error) {
		return regularFileInside(path, rootCanonical, deps), nil
	})
	return err == nil && ok
}

func inspectOne(
	ctx context.Context,
	destination, runID string,
	roots map[string][]discoveredRoot,
	deps ArtifactDeps,
	budget BudgetLike,
	fsTimeout, gitTimeout time.Duration,
	reposCanonical string,
) (ExecutionArtifactFacts, ExecutionArtifactInternal) {
	unavailable := func(warning string) (ExecutionArtifactFacts, ExecutionArtifactInternal) {
		return emptyArtifactFacts(destination, runID, warning), ExecutionArtifactInternal{}
	}
	if !projectLabelRe.MatchString(destination) || !core.RunIDRe.MatchString(runID) {
		return unavailable("root-unavailable")
	}
	candidates := roots[destination]
	if len(candidates) != 1 {
		return unavailable("root-unavailable")
	}
	canonicalize := deps.Realpath
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	_rootCanonical, err := budgetRealpath(budget, fsTimeout, canonicalize, candidates[0].Abs)
	if err != nil {
		return unavailable("root-unavailable")
	}
	root := candidates[0]
	warnings := make([]string, 0)
	manifestPath := filepath.Join(root.Abs, ".local", "runs", runID, "manifest.json")
	var manifestCanonical string
	var parsed *manifest
	type manifestRead struct {
		raw   []byte
		canon string
	}
	readRes, err := runBudgeted(budget, fsTimeout, func() (manifestRead, error) {
		raw, canon, readErr := readBoundedFileInside(manifestPath, _rootCanonical, 64*1024, canonicalize)
		return manifestRead{raw: raw, canon: canon}, readErr
	})
	if err == nil && containedPath(reposCanonical, readRes.canon) {
		manifestCanonical = readRes.canon
		parsed = parseManifest(string(readRes.raw))
		if parsed != nil && parsed.RunID == runID && parsed.Project == destination {
			repoCanonical, err := budgetRealpath(budget, fsTimeout, canonicalize, parsed.Repo)
			if err == nil && repoCanonical == _rootCanonical {
				// identity proven
			} else {
				parsed = nil
				warnings = append(warnings, "manifest-invalid")
			}
		} else {
			parsed = nil
			warnings = append(warnings, "manifest-invalid")
		}
	} else {
		warnings = append(warnings, "manifest-missing")
	}
	var worktree *string
	if parsed != nil && parsed.Kind == "build" && parsed.Worktree != nil {
		worktreeCanonical, err := budgetRealpath(budget, fsTimeout, canonicalize, *parsed.Worktree)
		if err != nil || !containedPath(reposCanonical, worktreeCanonical) {
			warnings = append(warnings, "worktree-unavailable")
		} else {
			type ownerRes struct {
				owner string
				ok    bool
			}
			owned, gitErr := runBudgeted(budget, gitTimeout, func() (ownerRes, error) {
				gitCtx, cancel := context.WithTimeout(ctx, gitTimeout)
				defer cancel()
				owner, ok := CanonicalOwner(gitCtx, worktreeCanonical, deps.GitProbe)
				return ownerRes{owner: owner, ok: ok}, nil
			})
			if gitErr == nil && owned.ok && owned.owner == _rootCanonical {
				worktree = &worktreeCanonical
			} else {
				warnings = append(warnings, "worktree-unavailable")
			}
		}
	}
	reportName := runID + ".md"
	testsName := runID + ".tests.txt"
	absoluteReports := filepath.Join(root.Abs, ".local", "reports")
	expectedReports := filepath.Join(_rootCanonical, ".local", "reports")
	var controlReports *string
	if resolved, err := budgetRealpath(budget, fsTimeout, canonicalize, absoluteReports); err == nil && resolved == expectedReports {
		controlReports = &resolved
	}
	var report, tests *ArtifactLink
	if controlReports != nil && budgetRegularFileInside(budget, fsTimeout, filepath.Join(absoluteReports, reportName), *controlReports, deps) {
		report = &ArtifactLink{Rel: root.Rel + "/.local/reports/" + reportName}
	}
	if controlReports != nil && budgetRegularFileInside(budget, fsTimeout, filepath.Join(absoluteReports, testsName), *controlReports, deps) {
		tests = &ArtifactLink{Rel: root.Rel + "/.local/reports/" + testsName}
	}
	if (report == nil || tests == nil) && worktree != nil {
		worktreeRel, err := filepath.Rel(reposCanonical, *worktree)
		if err == nil {
			worktreeRel = filepath.ToSlash(worktreeRel)
			absoluteWorktreeReports := filepath.Join(*worktree, ".local", "reports")
			expectedWorktreeReports := filepath.Join(*worktree, ".local", "reports")
			var worktreeReports *string
			if resolved, err := budgetRealpath(budget, fsTimeout, canonicalize, absoluteWorktreeReports); err == nil && resolved == expectedWorktreeReports {
				worktreeReports = &resolved
			}
			if worktreeReports != nil {
				if report == nil && budgetRegularFileInside(budget, fsTimeout, filepath.Join(absoluteWorktreeReports, reportName), *worktreeReports, deps) {
					report = &ArtifactLink{Rel: worktreeRel + "/.local/reports/" + reportName}
				}
				if tests == nil && budgetRegularFileInside(budget, fsTimeout, filepath.Join(absoluteWorktreeReports, testsName), *worktreeReports, deps) {
					tests = &ArtifactLink{Rel: worktreeRel + "/.local/reports/" + testsName}
				}
			}
		}
	}
	if report == nil {
		warnings = append(warnings, "report-missing")
	}
	if tests == nil {
		warnings = append(warnings, "tests-missing")
	}
	facts := ExecutionArtifactFacts{
		Destination: destination, RunID: runID, Report: report, Tests: tests, Warnings: warnings,
	}
	if parsed != nil {
		facts.Branch = parsed.Branch
		if parsed.Branch != nil {
			source := "manifest"
			facts.BranchSource = &source
		}
	}
	internal := ExecutionArtifactInternal{}
	if parsed != nil {
		internal.ManifestPath = &manifestCanonical
		internal.Repo = &_rootCanonical
	}
	return facts, internal
}

// InspectArtifactsDetailed inspects bounded retained artifacts for each row.
func InspectArtifactsDetailed(ctx context.Context, rows []struct{ Destination, RunID string }, deps ArtifactDeps) ([]ExecutionArtifactFacts, map[string]ExecutionArtifactInternal) {
	now := deps.Now
	if now == nil {
		now = time.Now
	}
	deps.Now = now
	budget := deps.Budget
	if budget == nil {
		budget = NewInspectionBudget(4, 2*time.Second, now)
	}
	repos := deps.ReposRoot
	if repos == "" {
		repos = filepath.Join(defaultUserHome(), "repos")
	}
	discoveryTimeout := deps.DiscoveryTimeout
	if discoveryTimeout <= 0 {
		discoveryTimeout = time.Second
	}
	fsTimeout := deps.FsTimeout
	if fsTimeout <= 0 {
		fsTimeout = 250 * time.Millisecond
	}
	gitTimeout := deps.GitTimeout
	if gitTimeout <= 0 {
		gitTimeout = time.Second
	}
	deps.FsTimeout = fsTimeout
	deps.GitTimeout = gitTimeout
	if deps.GitProbe == nil {
		deps.GitProbe = defaultGitProbe
	}
	canonicalize := deps.Realpath
	if canonicalize == nil {
		canonicalize = defaultRealpath
	}
	deps.Realpath = canonicalize
	facts := make([]ExecutionArtifactFacts, 0, len(rows))
	internal := make(map[string]ExecutionArtifactInternal, len(rows))
	discoveryBudget := budget.Scope(discoveryTimeout)
	reposCanonical, err := budgetRealpath(discoveryBudget, fsTimeout, canonicalize, repos)
	if err != nil {
		for _, row := range rows {
			facts = append(facts, emptyArtifactFacts(row.Destination, row.RunID, "root-unavailable"))
			internal[ArtifactKey(row.Destination, row.RunID)] = ExecutionArtifactInternal{}
		}
		return facts, internal
	}
	roots, ok := discoverRoots(reposCanonical, discoveryBudget, defaultScanLimits, deps)
	if !ok {
		for _, row := range rows {
			facts = append(facts, emptyArtifactFacts(row.Destination, row.RunID, "root-unavailable"))
			internal[ArtifactKey(row.Destination, row.RunID)] = ExecutionArtifactInternal{}
		}
		return facts, internal
	}
	for _, row := range rows {
		if err := budget.Check(); err != nil {
			facts = append(facts, emptyArtifactFacts(row.Destination, row.RunID, "root-unavailable"))
			internal[ArtifactKey(row.Destination, row.RunID)] = ExecutionArtifactInternal{}
			continue
		}
		fact, internalFacts := inspectOne(ctx, row.Destination, row.RunID, roots, deps, budget, fsTimeout, gitTimeout, reposCanonical)
		facts = append(facts, fact)
		internal[ArtifactKey(row.Destination, row.RunID)] = internalFacts
	}
	return facts, internal
}

func defaultUserHome() string {
	if home, err := os.UserHomeDir(); err == nil {
		return home
	}
	return ""
}
