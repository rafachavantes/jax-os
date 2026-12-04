package usage

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"syscall"

	"golang.org/x/sys/unix"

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

func earlierDay(a, b string) string {
	if a == "" {
		return b
	}
	if b == "" || a <= b {
		return a
	}
	return b
}

func (c *Collector) ingestionPass(ctx context.Context, source, realRoot string, maxBytes int64, warnings *warningBag, agyMeta map[string]AgyConversationMeta) string {
	now := c.now().Unix()
	candidates, err := db.SelectIngestionCandidates(ctx, c.opts.DB.Writer(), source, now, jsonlMaxFilesPerPass)
	if err != nil {
		warnings.add("read-failed")
		return ""
	}
	filesProcessed := 0
	var bytesRead int64
	minDay := ""
	for _, candidate := range candidates {
		if filesProcessed >= jsonlMaxFilesPerPass || bytesRead >= maxBytes {
			break
		}
		result := c.ingestFile(ctx, source, realRoot, candidate, maxBytes-bytesRead, warnings, agyMeta)
		if result.processed {
			filesProcessed++
		}
		minDay = earlierDay(minDay, result.minDay)
		bytesRead += result.bytes
		if result.pending {
			break
		}
	}
	return minDay
}

type ingestResult struct {
	processed bool
	confirmed bool
	items     int64
	bytes     int64
	pending   bool
	minDay    string
}

func generationFor(previous *db.NativeFileCheckpoint, physical string, truncated bool) string {
	epoch := int64(0)
	if previous != nil {
		if previous.Generation == physical {
			epoch = 0
		} else if strings.HasPrefix(previous.Generation, physical+":") {
			if parsed, err := strconv.ParseInt(strings.TrimPrefix(previous.Generation, physical+":"), 10, 64); err == nil && parsed > 0 {
				epoch = parsed
			}
		}
	}
	if truncated {
		epoch++
	}
	if epoch > 0 {
		return fmt.Sprintf("%s:%d", physical, epoch)
	}
	return physical
}

func physicalOf(info os.FileInfo) (string, bool) {
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return "", false
	}
	return fmt.Sprintf("%d:%d", stat.Dev, stat.Ino), true
}

func (c *Collector) ingestFile(ctx context.Context, source, realRoot string, candidate db.IngestionCandidate, maxBytes int64, warnings *warningBag, agyMeta map[string]AgyConversationMeta) ingestResult {
	now := c.now().Unix()
	retryAt := now + jsonlFailureRetry
	failed := func(warning string) ingestResult {
		warnings.add(warning)
		_ = db.MarkFileFailed(ctx, c.opts.DB.Writer(), source, candidate.Identity, retryAt, now, warning)
		return ingestResult{}
	}
	checkpoint, err := db.GetFileCheckpoint(ctx, c.opts.DB.Reader(), source, candidate.Identity)
	if err != nil {
		return failed("read-failed")
	}
	abs := absOf(c.jsonlRoot(source), candidate.Identity)
	realPath, err := filepath.EvalSymlinks(abs)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return failed("missing-file")
		}
		return failed("read-failed")
	}
	if !insideRealRoot(realRoot, realPath) {
		return failed("symlink-escape")
	}
	info, err := os.Stat(realPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return failed("missing-file")
		}
		return failed("read-failed")
	}
	if !info.Mode().IsRegular() {
		return failed("missing-file")
	}
	physical, ok := physicalOf(info)
	if !ok {
		return failed("read-failed")
	}
	truncated := checkpoint != nil && info.Size() < checkpoint.Offset
	generation := generationFor(checkpoint, physical, truncated)
	sameGeneration := checkpoint != nil && checkpoint.Generation == generation
	mtime := info.ModTime().Unix()
	if sameGeneration && checkpoint.Done && !checkpoint.Discarding &&
		checkpoint.Size == info.Size() && checkpoint.Mtime == mtime {
		var warning *string
		if checkpoint.Warning != nil && *checkpoint.Warning == "incomplete-tail" {
			warnings.add("incomplete-tail")
			value := "incomplete-tail"
			warning = &value
		}
		_ = db.MarkFileCurrent(ctx, c.opts.DB.Writer(), source, candidate.Identity, info.Size(), mtime, now, warning)
		return ingestResult{confirmed: true}
	}
	startOffset := int64(0)
	if sameGeneration && checkpoint.Offset <= info.Size() {
		startOffset = checkpoint.Offset
	}
	discarding := sameGeneration && checkpoint.Discarding
	if discarding {
		warnings.add("line-too-long")
	}
	fd, err := unix.Open(realPath, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return failed("read-failed")
	}
	file := os.NewFile(uintptr(fd), realPath)
	if file == nil {
		_ = unix.Close(fd)
		return failed("read-failed")
	}
	defer func() { _ = file.Close() }()
	var opened unix.Stat_t
	if err := unix.Fstat(fd, &opened); err != nil || opened.Mode&unix.S_IFMT != unix.S_IFREG {
		return failed("read-failed")
	}
	if fmt.Sprintf("%d:%d", opened.Dev, opened.Ino) != physical {
		warnings.add("file-replaced")
		return ingestResult{}
	}
	if _, err := file.Seek(startOffset, io.SeekStart); err != nil {
		return failed("read-failed")
	}

	offset := startOffset
	lineStart := startOffset
	carry := []byte{}
	var sourceBytes int64
	done := false
	items := []db.NativeUsageItem{}
	contexts := []db.NativeContext{}
	buffer := make([]byte, jsonlChunkBytes)
	for sourceBytes < maxBytes {
		budget := int64(len(buffer))
		if maxBytes-sourceBytes < budget {
			budget = maxBytes - sourceBytes
		}
		read, err := file.Read(buffer[:budget])
		if read > 0 {
			offset += int64(read)
			sourceBytes += int64(read)
			carry = append(carry, buffer[:read]...)
			for {
				newline := bytes.IndexByte(carry, '\n')
				if newline < 0 {
					if int64(len(carry)) > jsonlMaxLineBytes {
						warnings.add("line-too-long")
						carry = carry[:0]
						lineStart = offset
						discarding = true
					}
					break
				}
				nextLineStart := offset - int64(len(carry)) + int64(newline) + 1
				if discarding {
					discarding = false
					carry = carry[newline+1:]
					lineStart = nextLineStart
					continue
				}
				lineBytes := carry[:newline]
				carry = carry[newline+1:]
				lineStart = nextLineStart
				if int64(len(lineBytes)) > jsonlMaxLineBytes {
					warnings.add("line-too-long")
					continue
				}
				line := strings.TrimSpace(string(lineBytes))
				if line == "" {
					continue
				}
				switch source {
				case "claude":
					item, skip := ParseClaudeLine(line, candidate.Child, now)
					if item != nil {
						items = append(items, *item)
					} else if skip != "" && skip != "not-assistant" {
						warnings.add(skip)
					}
				case "agy":
					conversationID := strings.Split(candidate.Identity, "/")[0]
					var meta *AgyConversationMeta
					if agyMeta != nil {
						if value, ok := agyMeta[conversationID]; ok {
							meta = &value
						}
					}
					item, skip := ParseAgyLine(line, conversationID, meta, now)
					if item != nil {
						items = append(items, *item)
					} else if skip != "" && skip != "non-usage" {
						warnings.add(skip)
					}
				default:
					item, foundContext, skip := ParseCodexLine(line, candidate.Identity, now)
					if item != nil {
						items = append(items, *item)
					} else if foundContext != nil {
						contexts = append(contexts, *foundContext)
					} else if skip != "" && skip != "non-usage" {
						warnings.add(skip)
					}
				}
			}
		}
		if err == io.EOF {
			done = true
			break
		}
		if err != nil {
			return failed("read-failed")
		}
		if int64(read) == 0 {
			break
		}
	}

	stableTail := false
	if done {
		if discarding {
			lineStart = offset
		} else if len(carry) > 0 {
			stableTail = checkpoint != nil && checkpoint.Generation == generation &&
				checkpoint.Size == info.Size() && checkpoint.Mtime == mtime && checkpoint.Offset == lineStart
			done = false
		}
	}
	consumed := lineStart
	if done {
		consumed = offset
	}
	completeAtEOF := stableTail || (done && len(carry) == 0)

	verify, err := os.Stat(realPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return failed("missing-file")
		}
		return failed("read-failed")
	}
	verifyPhysical, ok := physicalOf(verify)
	if !ok || verifyPhysical != physical {
		warnings.add("file-replaced")
		return ingestResult{bytes: sourceBytes}
	}
	next := db.NativeFileCheckpoint{
		Source: source, Identity: candidate.Identity, Child: candidate.Child,
		Generation: generation, Dev: strings.Split(physical, ":")[0], Ino: strings.Split(physical, ":")[1],
		Size: info.Size(), Mtime: mtime, Offset: consumed, Discarding: discarding,
		Done: completeAtEOF, ProcessedAt: now,
	}
	if stableTail {
		value := "incomplete-tail"
		next.Warning = &value
	}
	batchResult, err := db.ApplyFileBatch(ctx, c.opts.DB.Writer(), db.FileBatch{
		Checkpoint: next, ExpectedPrior: checkpoint, Items: items, Contexts: contexts, Now: now,
	})
	if err != nil {
		warnings.add("checkpoint-conflict")
		return ingestResult{bytes: sourceBytes}
	}
	return ingestResult{processed: true, items: int64(len(items)), bytes: sourceBytes, minDay: batchResult.MinDay}
}
