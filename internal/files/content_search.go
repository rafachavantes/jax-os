package files

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	ContentSearchCap     = 200
	ContentSearchTimeout = 5 * time.Second
	PerFileCap           = 5
)

// ContentHit is one content-search match.
type ContentHit struct {
	Root    Root   `json:"root"`
	Rel     string `json:"rel"`
	Line    int    `json:"line"`
	Snippet string `json:"snippet"`
}

// ContentSearchResult is the content-search response payload.
type ContentSearchResult struct {
	Hits      []ContentHit
	Truncated bool
}

var rgExcludedGlobs = []string{"node_modules", ".git", ".next", "dist", "build", ".jax-trash"}

func buildRgArgs(query string) []string {
	args := []string{"--json", "-i", "--fixed-strings", "--max-filesize", strconv.Itoa(ReadCap), "-m", strconv.Itoa(PerFileCap)}
	for _, name := range rgExcludedGlobs {
		args = append(args, "--glob", "!"+name)
	}
	return append(args, "--", query)
}

type rgRecord struct {
	Type string `json:"type"`
	Data struct {
		Path *struct {
			Text string `json:"text"`
		} `json:"path"`
		LineNumber *int `json:"line_number"`
		Lines      *struct {
			Text string `json:"text"`
		} `json:"lines"`
	} `json:"data"`
}

// ParseRgLine parses one rg --json NDJSON record.
func ParseRgLine(line string) (path string, lineNum int, snippet string, ok bool) {
	if line == "" {
		return "", 0, "", false
	}
	var record rgRecord
	if err := json.Unmarshal([]byte(line), &record); err != nil {
		return "", 0, "", false
	}
	if record.Type != "match" || record.Data.Path == nil || record.Data.Path.Text == "" || record.Data.LineNumber == nil {
		return "", 0, "", false
	}
	snippet = ""
	if record.Data.Lines != nil {
		snippet = strings.TrimSuffix(record.Data.Lines.Text, "\n")
	}
	return record.Data.Path.Text, *record.Data.LineNumber, snippet, true
}

type rgOutcome struct {
	hits      []ContentHit
	truncated bool
}

func classifyRgContext(requestCtx, procCtx context.Context, capHit *atomic.Bool, outcome rgOutcome) (rgOutcome, error, bool) {
	if requestCtx.Err() != nil {
		return outcome, requestCtx.Err(), true
	}
	if capHit.Load() {
		outcome.truncated = true
		return outcome, nil, true
	}
	if errors.Is(procCtx.Err(), context.DeadlineExceeded) {
		outcome.truncated = true
		return outcome, nil, true
	}
	return outcome, nil, false
}

func runRgTarget(
	groupCtx, requestCtx context.Context,
	target searchTarget,
	query, rgBin string,
	mu *sync.Mutex,
	shared *int,
	capHit *atomic.Bool,
	groupCancel context.CancelFunc,
) (rgOutcome, error) {
	outcome := rgOutcome{hits: []ContentHit{}}
	procCtx, cancel := context.WithTimeout(groupCtx, ContentSearchTimeout)
	defer cancel()

	if out, err, handled := classifyRgContext(requestCtx, procCtx, capHit, outcome); handled {
		return out, err
	}

	cmd := exec.CommandContext(procCtx, rgBin, buildRgArgs(query)...)
	cmd.Dir = target.Path
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return outcome, err
	}
	cmd.Stderr = io.Discard
	if err := cmd.Start(); err != nil {
		if out, ctxErr, handled := classifyRgContext(requestCtx, procCtx, capHit, outcome); handled {
			return out, ctxErr
		}
		return outcome, errors.New("content search unavailable")
	}

	reader := bufio.NewReaderSize(stdout, 64*1024)
	for {
		line, readErr := reader.ReadString('\n')
		if line != "" {
			path, lineNum, snippet, ok := ParseRgLine(strings.TrimSuffix(line, "\n"))
			if ok {
				abs := filepath.Join(target.Path, path)
				rel, inside := RelativeWithin(target.FilterRoot, abs)
				if inside && !IsExcludedRel(rel) {
					mu.Lock()
					if *shared < ContentSearchCap {
						*shared++
						outcome.hits = append(outcome.hits, ContentHit{Root: target.Root, Rel: rel, Line: lineNum, Snippet: snippet})
						if *shared >= ContentSearchCap {
							capHit.Store(true)
							outcome.truncated = true
							groupCancel()
						}
					} else {
						capHit.Store(true)
						outcome.truncated = true
					}
					mu.Unlock()
				}
			}
		}
		if readErr != nil {
			break
		}
	}

	waitErr := cmd.Wait()
	if out, ctxErr, handled := classifyRgContext(requestCtx, procCtx, capHit, outcome); handled {
		return out, ctxErr
	}
	if waitErr != nil {
		var exitErr *exec.ExitError
		if errors.As(waitErr, &exitErr) {
			code := exitErr.ExitCode()
			if code == 0 || code == 1 {
				return outcome, nil
			}
		}
		return outcome, errors.New("content search unavailable")
	}
	return outcome, nil
}

// SearchContent runs one rg process per selected root with a shared hit cap.
func SearchContent(ctx context.Context, roots Roots, scope Scope, query, rgBin string) (ContentSearchResult, error) {
	if rgBin == "" {
		rgBin = "rg"
	}
	targets, err := searchTargets(roots, scope)
	if err != nil {
		return ContentSearchResult{}, err
	}
	if _, err := exec.LookPath(rgBin); err != nil {
		return ContentSearchResult{}, errors.New("content search unavailable")
	}
	if err := ctx.Err(); err != nil {
		return ContentSearchResult{}, err
	}

	groupCtx, groupCancel := context.WithCancel(ctx)
	defer groupCancel()

	var mu sync.Mutex
	shared := 0
	var capHit atomic.Bool
	outcomes := make([]rgOutcome, len(targets))
	errs := make([]error, len(targets))
	var wg sync.WaitGroup
	for i, target := range targets {
		wg.Add(1)
		go func(i int, target searchTarget) {
			defer wg.Done()
			outcome, err := runRgTarget(groupCtx, ctx, target, query, rgBin, &mu, &shared, &capHit, groupCancel)
			outcomes[i] = outcome
			errs[i] = err
		}(i, target)
	}
	wg.Wait()

	result := ContentSearchResult{Hits: []ContentHit{}}
	for i := range outcomes {
		if errs[i] != nil {
			return ContentSearchResult{}, errs[i]
		}
		result.Hits = append(result.Hits, outcomes[i].hits...)
		if outcomes[i].truncated {
			result.Truncated = true
		}
	}
	return result, nil
}
