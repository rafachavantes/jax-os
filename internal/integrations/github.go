package integrations

import (
	"context"
	"errors"
	"path/filepath"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

// PrScope selects every open PR or only the authenticated viewer's.
type PrScope string

const (
	PrScopeMine PrScope = "mine"
	PrScopeAll  PrScope = "all"
)

// CiState is the worst-of rollup classification.
type CiState string

const (
	CiGreen   CiState = "green"
	CiPending CiState = "pending"
	CiFailing CiState = "failing"
	CiNone    CiState = "none"
)

type PrReviewState string

type PrMergeStateStatus string

const ghPrLimit = 50

const ghPrJSONFields = "number,title,isDraft,url,statusCheckRollup,updatedAt,author,reviewDecision,mergeStateStatus"

// Pr mirrors src/server/collectors/github.ts.
type Pr struct {
	Number           int                `json:"number"`
	Title            string             `json:"title"`
	IsDraft          bool               `json:"isDraft"`
	URL              string             `json:"url"`
	CiState          CiState            `json:"ciState"`
	MergeReady       bool               `json:"mergeReady"`
	UpdatedAt        string             `json:"updatedAt"`
	Author           string             `json:"author"`
	ReviewDecision   PrReviewState      `json:"reviewDecision"`
	MergeStateStatus PrMergeStateStatus `json:"mergeStateStatus"`
}

// PrResult is the per-project envelope; ok:true always emits prs and truncated.
type PrResult struct {
	OK        bool   `json:"ok"`
	Prs       *[]Pr  `json:"prs,omitempty"`
	Truncated *bool  `json:"truncated,omitempty"`
	Error     string `json:"error,omitempty"`
}

func prOK(prs []Pr, truncated bool) PrResult {
	if prs == nil {
		prs = []Pr{}
	}
	return PrResult{OK: true, Prs: &prs, Truncated: &truncated}
}

func prFailure(msg string) PrResult { return PrResult{OK: false, Error: msg} }

func commandError(result host.CommandResult, err error) string {
	if detail := core.TrimJSWhitespace(result.Stderr); detail != "" {
		return detail
	}
	if detail := core.TrimJSWhitespace(result.Stdout); detail != "" {
		return detail
	}
	return err.Error()
}

func resolveViewerLogin(ctx context.Context, runner host.CmdRunner) (string, error) {
	result, err := runner.Run(ctx, host.Command{
		Name: "gh", Args: []string{"api", "user", "--jq", ".login"},
		Timeout: 15 * time.Second, MaxBytes: 2 * 1024 * 1024,
	})
	if err != nil {
		return "", err
	}
	login := core.TrimJSWhitespace(result.Stdout)
	if !ghLoginRe.MatchString(login) {
		return "", errors.New("gh api user: invalid login")
	}
	return login, nil
}

func fetchProjectPrs(ctx context.Context, runner host.CmdRunner, repoPath, allowlistRoot string, scope PrScope, resolveViewer func() (string, error)) PrResult {
	if core.IsNonGitDirectProject(repoPath, allowlistRoot) {
		return prOK(nil, false)
	}
	result, err := runner.Run(ctx, host.Command{
		Name: "git", Args: []string{"-C", repoPath, "remote", "get-url", "origin"},
		Timeout: 5 * time.Second, MaxBytes: 1024 * 1024,
	})
	if err != nil {
		if noSuchRemoteRe.MatchString(result.Stderr + "\n" + result.Stdout) {
			return prOK(nil, false)
		}
		return prFailure(commandError(result, err))
	}
	owner, repo, ok := ParseGitHubRemote(core.TrimJSWhitespace(result.Stdout))
	if !ok {
		return prOK(nil, false)
	}
	args := []string{"pr", "list", "-R", owner + "/" + repo, "--state", "open"}
	if scope == PrScopeMine {
		viewer, err := resolveViewer()
		if err != nil {
			return prFailure("github identity unavailable")
		}
		args = append(args, "--author", viewer)
	}
	args = append(args, "--limit", "50", "--json", ghPrJSONFields)
	result, err = runner.Run(ctx, host.Command{
		Name: "gh", Args: args, Timeout: 15 * time.Second, MaxBytes: 2 * 1024 * 1024,
	})
	if err != nil {
		return prFailure(commandError(result, err))
	}
	prs, truncated, err := ParsePrListJSON([]byte(result.Stdout))
	if err != nil {
		return prFailure(err.Error())
	}
	return prOK(prs, truncated)
}

// GetPrsForProjects resolves each project's GitHub remote and open PRs with a
// bounded worker pool, keyed by project.Dir.
func GetPrsForProjects(ctx context.Context, runner host.CmdRunner, reposRoot string, projects []host.Project, scope PrScope) map[string]PrResult {
	out := make(map[string]PrResult, len(projects))
	var mu sync.Mutex
	var once sync.Once
	var viewer string
	var viewerErr error
	resolveViewer := func() (string, error) {
		once.Do(func() {
			viewer, viewerErr = resolveViewerLogin(ctx, runner)
		})
		return viewer, viewerErr
	}
	sem := make(chan struct{}, 6)
	var wg sync.WaitGroup
	for _, p := range projects {
		p := p
		wg.Add(1)
		go func() {
			defer wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-ctx.Done():
				mu.Lock()
				out[p.Dir] = prFailure(ctx.Err().Error())
				mu.Unlock()
				return
			}
			rel := p.Path
			if rel == "" {
				rel = p.Dir
			}
			res := fetchProjectPrs(ctx, runner, filepath.Join(reposRoot, rel), reposRoot, scope, resolveViewer)
			mu.Lock()
			out[p.Dir] = res
			mu.Unlock()
		}()
	}
	wg.Wait()
	return out
}
