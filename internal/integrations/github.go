package integrations

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf16"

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

var (
	githubSSHRe    = regexp.MustCompile(`^git@github\.com:([^/]+)/([^/]+?)(?:\.git)?/?$`)
	githubHTTPSRe  = regexp.MustCompile(`^https://github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$`)
	ghLoginRe      = regexp.MustCompile(`^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$`)
	noSuchRemoteRe = regexp.MustCompile(`(?i)no such remote ['"]?origin\b`)
)

var reviewStates = map[string]bool{
	"APPROVED": true, "CHANGES_REQUESTED": true, "REVIEW_REQUIRED": true,
}

var mergeStates = map[string]bool{
	"BEHIND": true, "BLOCKED": true, "CLEAN": true, "DIRTY": true,
	"DRAFT": true, "HAS_HOOKS": true, "UNKNOWN": true, "UNSTABLE": true,
}

// ParseGitHubRemote accepts only an exact github.com host.
func ParseGitHubRemote(raw string) (string, string, bool) {
	trimmed := core.TrimJSWhitespace(raw)
	if m := githubSSHRe.FindStringSubmatch(trimmed); m != nil {
		return m[1], m[2], true
	}
	if m := githubHTTPSRe.FindStringSubmatch(trimmed); m != nil {
		return m[1], m[2], true
	}
	return "", "", false
}

func classifyConclusion(member map[string]any) CiState {
	c, exists := member["conclusion"]
	if !exists || c == nil {
		return CiPending
	}
	s, _ := c.(string)
	switch s {
	case "SUCCESS", "NEUTRAL", "SKIPPED":
		return CiGreen
	case "FAILURE", "TIMED_OUT", "CANCELLED", "ACTION_REQUIRED", "STARTUP_FAILURE", "STALE":
		return CiFailing
	}
	return CiFailing
}

func classifyState(member map[string]any) CiState {
	s, _ := member["state"].(string)
	switch s {
	case "SUCCESS":
		return CiGreen
	case "PENDING", "EXPECTED":
		return CiPending
	case "FAILURE", "ERROR":
		return CiFailing
	}
	return CiFailing
}

func classifyRollupMember(raw any) CiState {
	member, ok := raw.(map[string]any)
	if !ok {
		return CiFailing
	}
	typename, named := member["__typename"]
	if named {
		switch typename {
		case "CheckRun":
			return classifyConclusion(member)
		case "StatusContext":
			return classifyState(member)
		}
		return CiFailing
	}
	if _, ok := member["conclusion"]; ok {
		return classifyConclusion(member)
	}
	if _, ok := member["state"]; ok {
		return classifyState(member)
	}
	return CiFailing
}

func rollupCiState(rollup []any) CiState {
	if len(rollup) == 0 {
		return CiNone
	}
	sawFailing := false
	sawPending := false
	for _, member := range rollup {
		switch classifyRollupMember(member) {
		case CiFailing:
			sawFailing = true
		case CiPending:
			sawPending = true
		}
	}
	if sawFailing {
		return CiFailing
	}
	if sawPending {
		return CiPending
	}
	return CiGreen
}

func jsonStringField(raw json.RawMessage) (string, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '"' {
		return "", false
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err != nil {
		return "", false
	}
	return s, true
}

func jsonBoolField(raw json.RawMessage) (bool, bool) {
	switch string(bytes.TrimSpace(raw)) {
	case "true":
		return true, true
	case "false":
		return false, true
	}
	return false, false
}

func jsonNumberField(raw json.RawMessage) (float64, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || (trimmed[0] != '-' && (trimmed[0] < '0' || trimmed[0] > '9')) {
		return 0, false
	}
	var f float64
	if err := json.Unmarshal(trimmed, &f); err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	return f, true
}

type rawPr struct {
	number     int
	title      string
	isDraft    bool
	url        string
	rollup     []any
	updatedAt  string
	author     any
	review     any
	mergeState any
}

func validateRawPr(item json.RawMessage) (rawPr, error) {
	trimmed := bytes.TrimSpace(item)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return rawPr{}, errors.New("gh pr list: PR row is not an object")
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &obj); err != nil {
		return rawPr{}, errors.New("gh pr list: PR row is not an object")
	}
	bad := make([]string, 0, 6)
	number, numberOK := jsonNumberField(obj["number"])
	integerOK := numberOK && math.Trunc(number) == number
	if !integerOK {
		bad = append(bad, "number")
	}
	title, titleOK := jsonStringField(obj["title"])
	if !titleOK {
		bad = append(bad, "title")
	}
	isDraft, draftOK := jsonBoolField(obj["isDraft"])
	if !draftOK {
		bad = append(bad, "isDraft")
	}
	url, urlOK := jsonStringField(obj["url"])
	if !urlOK {
		bad = append(bad, "url")
	}
	rollupRaw := bytes.TrimSpace(obj["statusCheckRollup"])
	rollupOK := len(rollupRaw) > 0 && rollupRaw[0] == '['
	var rollup []any
	if rollupOK {
		if err := json.Unmarshal(rollupRaw, &rollup); err != nil {
			rollupOK = false
		}
	}
	if !rollupOK {
		bad = append(bad, "statusCheckRollup")
	}
	updatedAt, updatedOK := jsonStringField(obj["updatedAt"])
	if !updatedOK {
		bad = append(bad, "updatedAt")
	}
	if len(bad) > 0 {
		label := "with no valid number"
		if numberOK {
			label = fmt.Sprintf("#%v", number)
		}
		return rawPr{}, fmt.Errorf("gh pr list: PR %s has a missing or malformed field: %s", label, strings.Join(bad, ", "))
	}
	decodeAny := func(raw json.RawMessage) any {
		if len(bytes.TrimSpace(raw)) == 0 {
			return nil
		}
		var v any
		_ = json.Unmarshal(raw, &v)
		return v
	}
	return rawPr{
		number: int(number), title: title, isDraft: isDraft, url: url,
		rollup: rollup, updatedAt: updatedAt,
		author: decodeAny(obj["author"]), review: decodeAny(obj["reviewDecision"]),
		mergeState: decodeAny(obj["mergeStateStatus"]),
	}, nil
}

func hasControlChars(s string) bool {
	for _, r := range s {
		if r <= 0x1f || r == 0x7f {
			return true
		}
	}
	return false
}

func authorOf(raw any) string {
	login := ""
	switch v := raw.(type) {
	case string:
		login = v
	case map[string]any:
		if s, ok := v["login"].(string); ok {
			login = s
		}
	}
	trimmed := core.TrimJSWhitespace(login)
	if trimmed == "" || len(utf16.Encode([]rune(trimmed))) > 100 || hasControlChars(trimmed) {
		return "unknown author"
	}
	return trimmed
}

func reviewOf(raw any) PrReviewState {
	if s, ok := raw.(string); ok && reviewStates[s] {
		return PrReviewState(s)
	}
	return PrReviewState("unknown/not reported")
}

func mergeStateOf(raw any) PrMergeStateStatus {
	if s, ok := raw.(string); ok && mergeStates[s] {
		return PrMergeStateStatus(s)
	}
	return PrMergeStateStatus("unknown")
}

// ParsePrListJSON strictly validates every gh pr list row before mapping.
func ParsePrListJSON(raw []byte) ([]Pr, bool, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, false, errors.New("gh pr list: expected a JSON array")
	}
	var items []json.RawMessage
	if err := json.Unmarshal(trimmed, &items); err != nil {
		return nil, false, errors.New("gh pr list: expected a JSON array")
	}
	prs := make([]Pr, 0, len(items))
	for _, item := range items {
		r, err := validateRawPr(item)
		if err != nil {
			return nil, false, err
		}
		ciState := rollupCiState(r.rollup)
		prs = append(prs, Pr{
			Number: r.number, Title: r.title, IsDraft: r.isDraft, URL: r.url,
			CiState:    ciState,
			MergeReady: !r.isDraft && (ciState == CiGreen || ciState == CiNone),
			UpdatedAt:  r.updatedAt, Author: authorOf(r.author),
			ReviewDecision:   reviewOf(r.review),
			MergeStateStatus: mergeStateOf(r.mergeState),
		})
	}
	return prs, len(items) >= ghPrLimit, nil
}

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

func fetchProjectPrs(ctx context.Context, runner host.CmdRunner, repoPath string, scope PrScope, resolveViewer func() (string, error)) PrResult {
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
			res := fetchProjectPrs(ctx, runner, filepath.Join(reposRoot, rel), scope, resolveViewer)
			mu.Lock()
			out[p.Dir] = res
			mu.Unlock()
		}()
	}
	wg.Wait()
	return out
}
