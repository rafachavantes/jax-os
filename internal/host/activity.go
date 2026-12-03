package host

import (
	"context"
	"errors"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Commit is one git log row.
type Commit struct {
	Repo    string `json:"repo"`
	Hash    string `json:"hash"`
	Author  string `json:"author"`
	Message string `json:"message"`
	Epoch   int64  `json:"epoch"`
}

var epochRe = regexp.MustCompile(`^\d+$`)

// ParseGitLog parses `%h%x1f%an%x1f%s%x1f%ct` rows.
func ParseGitLog(repo, raw string) []Commit {
	out := make([]Commit, 0)
	for _, line := range splitAdjustedLines(raw) {
		fields := strings.Split(line, "\x1f")
		if len(fields) != 4 || !epochRe.MatchString(fields[3]) {
			continue
		}
		epoch, err := strconv.ParseInt(fields[3], 10, 64)
		if err != nil {
			continue
		}
		out = append(out, Commit{Repo: repo, Hash: fields[0], Author: fields[1], Message: fields[2], Epoch: epoch})
	}
	return out
}

const activityLimit = 10

type repoActivity struct {
	commits []Commit
	err     error
}

// GetActivity runs a bounded `git log` per project concurrently. Timeout and
// output-cap failures fail the whole call; other git errors are skipped.
func GetActivity(ctx context.Context, runner CmdRunner, reposRoot string, projects []Project) ([]Commit, error) {
	results := make([]repoActivity, len(projects))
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
			result, err := runner.Run(ctx, Command{
				Name:    "git",
				Args:    []string{"-C", abs, "log", "-n", "5", "--format=%h%x1f%an%x1f%s%x1f%ct"},
				Timeout: 5 * time.Second, MaxBytes: 1 << 20,
			})
			if err != nil {
				if errors.Is(err, ErrTimeout) || errors.Is(err, ErrOutputCapExceeded) || ctx.Err() != nil {
					results[i] = repoActivity{err: err}
					return
				}
				results[i] = repoActivity{commits: []Commit{}}
				return
			}
			results[i] = repoActivity{commits: ParseGitLog(project.Dir, result.Stdout)}
		}(i, project)
	}
	wg.Wait()
	merged := make([]Commit, 0)
	for _, result := range results {
		if result.err != nil {
			return nil, result.err
		}
		merged = append(merged, result.commits...)
	}
	sort.SliceStable(merged, func(i, j int) bool { return merged[i].Epoch > merged[j].Epoch })
	if len(merged) > activityLimit {
		merged = merged[:activityLimit]
	}
	return merged, nil
}
