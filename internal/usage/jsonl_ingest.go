package usage

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/db"
)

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
