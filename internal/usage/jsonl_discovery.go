package usage

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/rafachavantes/jax-os/internal/db"
)

func (c *Collector) discoveryPass(ctx context.Context, source, realRoot string, warnings *warningBag) bool {
	now := c.now().Unix()
	state, err := db.EnsureDiscoveryCycle(ctx, c.opts.DB.Writer(), source, now, jsonlCadenceSeconds)
	if err != nil {
		warnings.add("discovery-failed")
		return false
	}
	if state.State == "complete" {
		return false
	}
	progressed := false
	entries := 0
	active := state.CurrentDir
	for entries < discoveryEntriesPerPass {
		if active == nil {
			next, err := db.NextPendingDir(ctx, c.opts.DB.Reader(), source)
			if err != nil {
				warnings.add("discovery-failed")
				return progressed
			}
			if next == nil {
				_ = db.FinishDiscoveryCycle(ctx, c.opts.DB.Writer(), source, c.now().Unix(), true)
				return true
			}
			active = next
		}
		current := *active
		_ = db.SetDiscoveryCurrentDir(ctx, c.opts.DB.Writer(), source, &current, c.now().Unix())
		realDir, err := filepath.EvalSymlinks(absOf(c.jsonlRoot(source), current))
		if err != nil {
			if current == "." {
				warnings.add("root-unavailable")
				return progressed
			}
			if errors.Is(err, os.ErrNotExist) && strings.HasSuffix(current, "/subagents") {
				_ = db.MarkDirDone(ctx, c.opts.DB.Writer(), source, current, c.now().Unix(), nil)
				active = nil
				entries++
				progressed = true
				continue
			}
			warnings.add("subdir-failed")
			failure := "subdir-failed"
			_ = db.MarkDirDone(ctx, c.opts.DB.Writer(), source, current, c.now().Unix(), &failure)
			active = nil
			entries++
			progressed = true
			continue
		}
		if !insideRealRoot(realRoot, realDir) {
			warnings.add("symlink-escape")
			failure := "symlink-escape"
			_ = db.MarkDirDone(ctx, c.opts.DB.Writer(), source, current, c.now().Unix(), &failure)
			active = nil
			entries++
			continue
		}
		dirEntries, err := os.ReadDir(realDir)
		if err != nil {
			if current == "." {
				if errors.Is(err, os.ErrNotExist) {
					_ = db.FinishDiscoveryCycle(ctx, c.opts.DB.Writer(), source, c.now().Unix(), false)
					return progressed
				}
				warnings.add("root-unavailable")
				return progressed
			}
			if errors.Is(err, os.ErrNotExist) && strings.HasSuffix(current, "/subagents") {
				_ = db.MarkDirDone(ctx, c.opts.DB.Writer(), source, current, c.now().Unix(), nil)
				active = nil
				entries++
				progressed = true
				continue
			}
			warnings.add("subdir-failed")
			failure := "subdir-failed"
			_ = db.MarkDirDone(ctx, c.opts.DB.Writer(), source, current, c.now().Unix(), &failure)
			active = nil
			entries++
			progressed = true
			continue
		}
		dirChild := current != "." && strings.HasSuffix(current, "/subagents")
		for _, entry := range dirEntries {
			entries++
			c.registerEntry(ctx, source, current, entry, dirChild, realRoot, state.Cycle, warnings)
		}
		if len(dirEntries) == 0 {
			entries++
		}
		_ = db.MarkDirDone(ctx, c.opts.DB.Writer(), source, current, c.now().Unix(), nil)
		active = nil
		progressed = true
	}
	pending, err := db.HasPendingDirs(ctx, c.opts.DB.Reader(), source)
	if err == nil && !pending {
		_ = db.FinishDiscoveryCycle(ctx, c.opts.DB.Writer(), source, c.now().Unix(), true)
		progressed = true
	}
	return progressed
}

func (c *Collector) registerEntry(ctx context.Context, source, dirPath string, entry os.DirEntry, dirChild bool, realRoot string, cycle int64, warnings *warningBag) {
	rel := joinRel(dirPath, entry.Name())
	abs := absOf(c.jsonlRoot(source), rel)
	depth := relDepth(rel)
	now := c.now().Unix()

	safeDir := func() string {
		if !entry.IsDir() {
			return "unsupported"
		}
		real, err := filepath.EvalSymlinks(abs)
		if err == nil {
			if insideRealRoot(realRoot, real) {
				return "ok"
			}
			return "unsupported"
		}
		if errors.Is(err, os.ErrNotExist) {
			return "unsupported"
		}
		warnings.add("read-failed")
		_ = db.AddPendingDir(ctx, c.opts.DB.Writer(), source, rel, false, cycle, now)
		failure := "subdir-failed"
		_ = db.MarkDirDone(ctx, c.opts.DB.Writer(), source, rel, now, &failure)
		return "failed"
	}
	safeFile := func() bool {
		real, err := filepath.EvalSymlinks(abs)
		if err == nil {
			if insideRealRoot(realRoot, real) {
				return true
			}
			warnings.add("symlink-escape")
			return false
		}
		if errors.Is(err, os.ErrNotExist) {
			warnings.add("missing-file")
			return false
		}
		warnings.add("read-failed")
		_ = db.MarkFileFailed(ctx, c.opts.DB.Writer(), source, rel, now+jsonlFailureRetry, now, "read-failed")
		return false
	}
	addSafeDir := func(relPath string, child bool) {
		switch safeDir() {
		case "ok":
			_ = db.AddPendingDir(ctx, c.opts.DB.Writer(), source, relPath, child, cycle, now)
		case "unsupported":
			warnings.add("unsupported-layout")
		}
	}
	register := func(child bool) {
		if safeFile() {
			_, _ = db.RegisterNativeFile(ctx, c.opts.DB.Writer(), source, rel, child, now)
		}
	}

	switch source {
	case "claude":
		if depth == 1 {
			addSafeDir(rel, false)
			return
		}
		if depth == 2 {
			if entry.IsDir() {
				addSafeDir(rel+"/subagents", true)
				return
			}
			if entry.Type()&os.ModeSymlink != 0 || entry.Type().IsRegular() {
				if !strings.HasSuffix(entry.Name(), ".jsonl") {
					warnings.add("unsupported-layout")
					return
				}
				register(false)
				return
			}
			warnings.add("unsupported-layout")
			return
		}
		if depth == 4 && dirChild {
			if (entry.Type()&os.ModeSymlink != 0 || entry.Type().IsRegular()) && strings.HasSuffix(entry.Name(), ".jsonl") {
				register(true)
				return
			}
			if strings.HasPrefix(entry.Name(), "agent-") && strings.HasSuffix(entry.Name(), ".meta.json") {
				return
			}
			warnings.add("unsupported-layout")
			return
		}
		warnings.add("unsupported-layout")
		return
	case "agy":
		if depth == 1 {
			if entry.IsDir() {
				addSafeDir(rel, false)
			}
			return
		}
		if depth == 2 {
			if entry.IsDir() && entry.Name() == ".system_generated" {
				addSafeDir(rel, false)
			}
			return
		}
		if depth == 3 {
			if entry.IsDir() && entry.Name() == "logs" {
				addSafeDir(rel, false)
			}
			return
		}
		if depth == 4 && entry.Type().IsRegular() && entry.Name() == "transcript.jsonl" {
			register(false)
		}
		return
	default: // codex
		if depth <= 3 {
			if !entry.IsDir() {
				warnings.add("unsupported-layout")
				return
			}
			pattern := regexp.MustCompile(`^\d{2}$`)
			if depth == 1 {
				pattern = regexp.MustCompile(`^\d{4}$`)
			}
			if !pattern.MatchString(entry.Name()) {
				warnings.add("unsupported-layout")
				return
			}
			addSafeDir(rel, false)
			return
		}
		if depth == 4 {
			if (entry.Type()&os.ModeSymlink != 0 || entry.Type().IsRegular()) &&
				strings.HasPrefix(entry.Name(), "rollout-") && strings.HasSuffix(entry.Name(), ".jsonl") {
				register(false)
				return
			}
			if strings.HasPrefix(entry.Name(), "rollout-") && strings.HasSuffix(entry.Name(), ".jsonl.zst") {
				return
			}
		}
		warnings.add("unsupported-layout")
	}
}
