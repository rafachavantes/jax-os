package executions

import (
	"context"
	"errors"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/files"
	"github.com/rafachavantes/jax-os/internal/host"
)

// --- Diff listing & parsing -------------------------------------------------

type rawDiffEntry struct {
	rawPath        string
	rawOldPath     string
	displayPath    string
	displayOldPath string
	status         string
	added          int
	deleted        int
	binary         bool
	sensitive      bool
	unsupported    bool
}

type numstatValue struct {
	added   int
	deleted int
	binary  bool
}

func splitNullTokens(raw string) []string {
	if raw == "" {
		return nil
	}
	trimmed := strings.TrimSuffix(raw, "\x00")
	return strings.Split(trimmed, "\x00")
}

func parseNameStatusZ(raw string) []rawDiffEntry {
	tokens := splitNullTokens(raw)
	entries := make([]rawDiffEntry, 0)
	for i := 0; i < len(tokens); {
		code := tokens[i]
		i++
		if code == "" {
			continue
		}
		var status, oldPath, newPath string
		switch code[0] {
		case 'R':
			if i+1 >= len(tokens) {
				return entries
			}
			oldPath = tokens[i]
			newPath = tokens[i+1]
			i += 2
			status = "renamed"
		case 'C':
			if i+1 >= len(tokens) {
				return entries
			}
			oldPath = tokens[i]
			newPath = tokens[i+1]
			i += 2
			status = "added"
		case 'A':
			if i >= len(tokens) {
				return entries
			}
			newPath = tokens[i]
			i++
			status = "added"
		case 'D':
			if i >= len(tokens) {
				return entries
			}
			newPath = tokens[i]
			i++
			status = "deleted"
		case 'M', 'T':
			if i >= len(tokens) {
				return entries
			}
			newPath = tokens[i]
			i++
			status = "modified"
		default:
			if i >= len(tokens) {
				return entries
			}
			newPath = tokens[i]
			i++
			status = "modified"
		}
		entries = append(entries, rawDiffEntry{
			rawPath:        newPath,
			rawOldPath:     oldPath,
			displayPath:    strings.ToValidUTF8(newPath, "\uFFFD"),
			displayOldPath: strings.ToValidUTF8(oldPath, "\uFFFD"),
			status:         status,
		})
	}
	return entries
}

func parseNumstatZ(raw string) map[string]numstatValue {
	tokens := splitNullTokens(raw)
	out := make(map[string]numstatValue)
	for i := 0; i < len(tokens); {
		rec := tokens[i]
		i++
		if rec == "" {
			continue
		}
		parts := strings.SplitN(rec, "\t", 3)
		if len(parts) != 3 {
			continue
		}
		var oldPath, newPath string
		if parts[2] == "" {
			if i+1 >= len(tokens) {
				break
			}
			oldPath = tokens[i]
			newPath = tokens[i+1]
			i += 2
		} else {
			newPath = parts[2]
		}
		var val numstatValue
		if parts[0] == "-" && parts[1] == "-" {
			val.binary = true
		} else {
			val.added, _ = strconv.Atoi(parts[0])
			val.deleted, _ = strconv.Atoi(parts[1])
		}
		out[newPath+"\x00"+oldPath] = val
	}
	return out
}

func isValidDiffPath(p string) bool {
	return files.StrictRel(p, false) && utf8.ValidString(p)
}

func (s *DiffService) listDiffEntries(ctx context.Context, gitDirs validatedGitDirs, baseSHA, headSHA string) ([]rawDiffEntry, error) {
	if baseSHA == headSHA {
		return nil, nil
	}
	nsRes, nsErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffListMaxBytes,
		"--attr-source="+headSHA,
		"diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all", "-M", "-z", "--name-status",
		baseSHA, headSHA, "--",
	))
	if errors.Is(nsErr, host.ErrOutputCapExceeded) {
		return nil, errors.New("diff-output-too-large")
	}
	if nsErr != nil || nsRes.ExitCode != 0 {
		return nil, gitExecErr(nsErr)
	}

	numRes, numErr := s.runner.Run(ctx, diffGitCommand(gitDirs, diffListMaxBytes,
		"--attr-source="+headSHA,
		"diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all", "-M", "-z", "--numstat",
		baseSHA, headSHA, "--",
	))
	if errors.Is(numErr, host.ErrOutputCapExceeded) {
		return nil, errors.New("diff-output-too-large")
	}
	if numErr != nil || numRes.ExitCode != 0 {
		return nil, gitExecErr(numErr)
	}

	entries := parseNameStatusZ(nsRes.Stdout)
	stats := parseNumstatZ(numRes.Stdout)
	for i := range entries {
		e := &entries[i]
		if st, ok := stats[e.rawPath+"\x00"+e.rawOldPath]; ok {
			e.added = st.added
			e.deleted = st.deleted
			e.binary = st.binary
		}
		e.unsupported = !isValidDiffPath(e.rawPath) || (e.rawOldPath != "" && !isValidDiffPath(e.rawOldPath))
		e.sensitive = IsDiffSensitivePath(e.rawPath) || (e.rawOldPath != "" && IsDiffSensitivePath(e.rawOldPath))
		if e.sensitive || e.unsupported {
			e.added = 0
			e.deleted = 0
		}
	}
	return entries, nil
}
