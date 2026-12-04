package usage

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/rafachavantes/jax-os/internal/db"
)

const (
	jsonlMaxFilesPerPass    = 6
	jsonlMaxBytesPerSource  = 16 * 1024 * 1024
	jsonlMaxLineBytes       = 1024 * 1024
	jsonlChunkBytes         = 32 * 1024
	jsonlRefreshSeconds     = 60
	jsonlFailureRetry       = 60
	discoveryEntriesPerPass = 64
	jsonlCadenceSeconds     = 60
)

type warningBag struct {
	set map[string]struct{}
}

func newWarningBag() *warningBag {
	return &warningBag{set: map[string]struct{}{}}
}

func (w *warningBag) add(code string) {
	if code != "" {
		w.set[code] = struct{}{}
	}
}

func (w *warningBag) values() []string {
	out := make([]string, 0, len(w.set))
	for code := range w.set {
		out = append(out, code)
	}
	sort.Strings(out)
	return out
}

var coverageFailureCodes = map[string]bool{
	"subdir-failed": true, "discovery-failed": true, "io-timeout": true, "read-failed": true,
}

var passFailureCodes = map[string]bool{
	"subdir-failed": true, "discovery-failed": true, "io-timeout": true, "io-pending": true,
	"read-failed": true, "checkpoint-conflict": true, "file-replaced": true,
	"root-unavailable": true, "missing-file": true, "symlink-escape": true,
}

func joinRel(dir, name string) string {
	if dir == "." || dir == "" {
		return name
	}
	return dir + "/" + name
}

func relDepth(rel string) int {
	if rel == "." || rel == "" {
		return 0
	}
	return len(strings.Split(rel, "/"))
}

func absOf(root, rel string) string {
	if rel == "." || rel == "" {
		return root
	}
	return filepath.Join(root, filepath.FromSlash(rel))
}

func insideRealRoot(realRoot, real string) bool {
	return real == realRoot || strings.HasPrefix(real, realRoot+string(filepath.Separator))
}

type jsonlSourceResult struct {
	warnings   []string
	state      string
	filesTotal int64
	filesDone  int64
	stalled    bool
	progressed bool
	minDay     string
}

func (c *Collector) jsonlRoot(source string) string {
	roots, _ := c.rootsConfig()
	switch source {
	case "claude":
		return roots.Claude
	case "codex":
		return roots.Codex
	case "agy":
		return roots.Agy
	}
	return ""
}

func (c *Collector) runJsonlSourcePass(ctx context.Context, source string) jsonlSourceResult {
	warnings := newWarningBag()
	_, configWarnings := c.rootsConfig()
	if len(configWarnings) > 0 {
		for _, code := range configWarnings {
			warnings.add(code)
		}
		return c.jsonlResult(ctx, source, warnings, "unavailable", 0, false)
	}
	persistent, err := db.GetPersistentWarnings(ctx, c.opts.DB.Reader(), source)
	if err == nil {
		for _, code := range persistent {
			warnings.add(code)
		}
	}
	now := c.now().Unix()
	root := c.jsonlRoot(source)
	if root == "" {
		warnings.add("root-unavailable")
		return c.jsonlResult(ctx, source, warnings, "unavailable", 0, false)
	}
	info, err := os.Stat(root)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			total, _ := db.CountSourceFiles(ctx, c.opts.DB.Reader(), source)
			if total == 0 {
				return c.jsonlResult(ctx, source, warnings, "empty", 0, false)
			}
			warnings.add("root-unavailable")
			return c.jsonlResult(ctx, source, warnings, "unavailable", 0, false)
		}
		warnings.add("root-unavailable")
		return c.jsonlResult(ctx, source, warnings, "unavailable", 0, false)
	}
	if !info.IsDir() {
		warnings.add("root-unavailable")
		return c.jsonlResult(ctx, source, warnings, "unavailable", 0, false)
	}
	realRoot, err := filepath.EvalSymlinks(root)
	if err != nil {
		warnings.add("root-unavailable")
		return c.jsonlResult(ctx, source, warnings, "unavailable", 0, false)
	}
	var agyMeta map[string]AgyConversationMeta
	if source == "agy" {
		roots, _ := c.rootsConfig()
		agyMeta = ReadAgySummaries(roots.AgySummariesDB, filepath.Dir(roots.Agy))
	}

	known, err := db.CountSourceFiles(ctx, c.opts.DB.Reader(), source)
	if err != nil {
		warnings.add("read-failed")
		return c.jsonlResult(ctx, source, warnings, "unavailable", 0, false)
	}
	progressed := false
	rootUnavailable := false
	minDay := ""
	if known == 0 {
		progressed = c.discoveryPass(ctx, source, realRoot, warnings) || progressed
		minDay = c.ingestionPass(ctx, source, realRoot, jsonlMaxBytesPerSource, warnings, agyMeta)
	} else {
		minDay = c.ingestionPass(ctx, source, realRoot, jsonlMaxBytesPerSource, warnings, agyMeta)
		progressed = c.discoveryPass(ctx, source, realRoot, warnings) || progressed
	}

	counts, err := db.GetRegistryCounts(ctx, c.opts.DB.Reader(), source, now)
	if err != nil {
		warnings.add("read-failed")
		return c.jsonlResult(ctx, source, warnings, "unavailable", 0, false)
	}
	coverageFailure := false
	for _, code := range warnings.values() {
		if coverageFailureCodes[code] {
			coverageFailure = true
			break
		}
	}
	state := c.stateFor(ctx, source, coverageFailure)
	if rootUnavailable {
		state = "unavailable"
	}
	result := c.jsonlResult(ctx, source, warnings, state, counts.Total, progressed)
	result.filesDone = counts.Done
	result.minDay = minDay
	return result
}

func (c *Collector) jsonlResult(ctx context.Context, source string, warnings *warningBag, state string, filesTotal int64, progressed bool) jsonlSourceResult {
	return jsonlSourceResult{warnings: warnings.values(), state: state, filesTotal: filesTotal, progressed: progressed}
}

func (c *Collector) stateFor(ctx context.Context, source string, coverageFailure bool) string {
	now := c.now().Unix()
	counts, err := db.GetRegistryCounts(ctx, c.opts.DB.Reader(), source, now)
	if err != nil {
		return "unavailable"
	}
	discovery, err := db.GetDiscoveryState(ctx, c.opts.DB.Reader(), source)
	if err != nil {
		return "unavailable"
	}
	if counts.Pending > 0 {
		return "indexing"
	}
	initial := discovery == nil || discovery.LastComplete == nil
	if initial && discovery != nil && discovery.State == "active" {
		return "indexing"
	}
	if counts.Total == 0 {
		if coverageFailure {
			return "unavailable"
		}
		return "empty"
	}
	return "available"
}
