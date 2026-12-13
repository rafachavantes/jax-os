package host

import (
	"context"
	"encoding/json"
	"math"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// WorktreeEntry is one `git worktree list --porcelain` record.
type WorktreeEntry struct {
	Path     string
	Branch   string
	Detached bool
}

// ParseWorktreePorcelain parses worktree/branch/detached records.
func ParseWorktreePorcelain(raw string) []WorktreeEntry {
	entries := make([]WorktreeEntry, 0)
	current := -1
	for _, line := range strings.Split(raw, "\n") {
		switch {
		case strings.HasPrefix(line, "worktree "):
			entries = append(entries, WorktreeEntry{Path: strings.TrimSpace(line[len("worktree "):])})
			current = len(entries) - 1
		case current < 0:
			continue
		case strings.HasPrefix(line, "branch "):
			ref := strings.TrimSpace(line[len("branch "):])
			entries[current].Branch = strings.TrimPrefix(ref, "refs/heads/")
		case line == "detached":
			entries[current].Detached = true
		}
	}
	return entries
}

// WorktreeLedgerRow is the host-facing shape of one builder run-started row.
type WorktreeLedgerRow struct {
	ID              int64
	RunID           string
	StartedPayload  *string
	StartedAt       string
	FinishedPayload *string
	FinishedAt      *string
}

// RetainedWorktreeSession groups retained worktrees by agent session.
type RetainedWorktreeSession struct {
	Session *string `json:"session"`
	Count   int     `json:"count"`
}

// WorktreeResult is the discriminated per-project wire result. On success
// Count/OldestAgeDays/Sessions are non-nil so zero values serialize; on
// failure they are nil and omitted.
type WorktreeResult struct {
	OK            bool                       `json:"ok"`
	Count         *int                       `json:"count,omitempty"`
	OldestAgeDays *int                       `json:"oldestAgeDays,omitempty"`
	Sessions      *[]RetainedWorktreeSession `json:"sessions,omitempty"`
	Error         string                     `json:"error,omitempty"`
}

const olderThanDays = 7

func startedBranch(payload *string) string {
	if payload == nil {
		return ""
	}
	var parsed map[string]any
	if err := json.Unmarshal([]byte(*payload), &parsed); err != nil {
		return ""
	}
	target, _ := parsed["target"].(string)
	return target
}

type retainedBuild struct {
	row     WorktreeLedgerRow
	ageDays float64
}

func retainedBuilds(entries []WorktreeEntry, rows []WorktreeLedgerRow, controlRepoPath string, now time.Time) []retainedBuild {
	registered := make(map[string]bool)
	for _, entry := range entries {
		if entry.Detached || entry.Path == controlRepoPath || entry.Branch == "" {
			continue
		}
		registered[entry.Branch] = true
	}
	latest := make(map[string]WorktreeLedgerRow)
	order := make([]string, 0)
	for _, row := range rows {
		branch := startedBranch(row.StartedPayload)
		prior, exists := latest[branch]
		if !exists {
			order = append(order, branch)
		}
		if !exists || row.StartedAt > prior.StartedAt || (row.StartedAt == prior.StartedAt && row.ID > prior.ID) {
			latest[branch] = row
		}
	}
	nowMs := now.UTC().UnixMilli()
	retained := make([]retainedBuild, 0)
	for _, branch := range order {
		row := latest[branch]
		if !registered[branch] {
			continue
		}
		if row.FinishedPayload == nil || *row.FinishedPayload == "" || row.FinishedAt == nil {
			continue
		}
		finishedAt, err := time.Parse(time.RFC3339Nano, *row.FinishedAt)
		if err != nil {
			continue
		}
		ageDays := float64(nowMs-finishedAt.UnixMilli()) / 86_400_000
		if ageDays < olderThanDays {
			continue
		}
		retained = append(retained, retainedBuild{row: row, ageDays: ageDays})
	}
	return retained
}

func countAndOldest(retained []retainedBuild) (int, int) {
	oldest := 0.0
	for _, item := range retained {
		if item.ageDays > oldest {
			oldest = item.ageDays
		}
	}
	return len(retained), int(math.Floor(oldest))
}

func groupSessions(retained []retainedBuild, sessions map[string]*string) []RetainedWorktreeSession {
	type groupKey struct {
		value string
		null  bool
	}
	order := make([]groupKey, 0)
	counts := make(map[groupKey]int)
	for _, item := range retained {
		session := sessions[item.row.RunID]
		key := groupKey{}
		if session == nil {
			key.null = true
		} else {
			key.value = *session
		}
		if _, exists := counts[key]; !exists {
			order = append(order, key)
		}
		counts[key]++
	}
	out := make([]RetainedWorktreeSession, 0, len(order))
	for _, key := range order {
		entry := RetainedWorktreeSession{Count: counts[key]}
		if !key.null {
			value := key.value
			entry.Session = &value
		}
		out = append(out, entry)
	}
	return out
}

// CollectWorktrees probes every project concurrently and applies the 7-day
// retention rule; a per-repo git failure is isolated to that project.
func CollectWorktrees(
	ctx context.Context,
	runner CmdRunner,
	reposRoot string,
	projects []Project,
	ledgerFn func(project string) ([]WorktreeLedgerRow, error),
	sessionsFn func(project string) (map[string]*string, error),
	now time.Time,
) (map[string]WorktreeResult, error) {
	type probe struct {
		entries          []WorktreeEntry
		skipNonGitDirect bool
		err              error
	}
	probes := make([]probe, len(projects))
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup
	for i, project := range projects {
		wg.Add(1)
		go func(i int, project Project) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			rel := project.Dir
			if project.Path != "" {
				rel = project.Path
			}
			abs := filepath.Join(reposRoot, rel)
			if core.IsNonGitDirectProject(abs, reposRoot) {
				probes[i] = probe{skipNonGitDirect: true}
				return
			}
			result, err := runner.Run(ctx, Command{
				Name: "git", Args: []string{"-C", abs, "worktree", "list", "--porcelain"},
				Timeout: 5 * time.Second, MaxBytes: 1 << 20,
			})
			if err != nil {
				probes[i] = probe{err: err}
				return
			}
			probes[i] = probe{entries: ParseWorktreePorcelain(result.Stdout)}
		}(i, project)
	}
	wg.Wait()

	out := make(map[string]WorktreeResult, len(projects))
	for i, project := range projects {
		if probes[i].skipNonGitDirect {
			zero := 0
			empty := make([]RetainedWorktreeSession, 0)
			out[project.Dir] = WorktreeResult{OK: true, Count: &zero, OldestAgeDays: &zero, Sessions: &empty}
			continue
		}
		if probes[i].err != nil {
			out[project.Dir] = WorktreeResult{OK: false, Error: probes[i].err.Error()}
			continue
		}
		rows, err := ledgerFn(project.Dir)
		if err != nil {
			return nil, err
		}
		sessions, err := sessionsFn(project.Dir)
		if err != nil {
			return nil, err
		}
		rel := project.Dir
		if project.Path != "" {
			rel = project.Path
		}
		abs := filepath.Join(reposRoot, rel)
		retained := retainedBuilds(probes[i].entries, rows, abs, now)
		count, oldest := countAndOldest(retained)
		grouped := groupSessions(retained, sessions)
		out[project.Dir] = WorktreeResult{OK: true, Count: &count, OldestAgeDays: &oldest, Sessions: &grouped}
	}
	return out, nil
}
