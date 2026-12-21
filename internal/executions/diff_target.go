package executions

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/db"
)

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
