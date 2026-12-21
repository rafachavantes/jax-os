package executions

import (
	"context"
	"errors"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/files"
	"github.com/rafachavantes/jax-os/internal/host"
)

const (
	diffGitTimeout          = 10 * time.Second
	diffListMaxBytes        = 8 << 20 // 8 MiB
	diffBlobMaxBytes        = 1 << 20 // 1 MiB
	diffMetaMaxBytes        = 64 << 10
	diffMaxFiles            = 500
	diffPreflightBudget     = 100_000
	diffMaxAlternatesDepth  = 5
	diffEmptyTreeAttrSource = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
)

var (
	errInvalidParams     = errors.New("invalid-params")
	errGitStorageOutside = errors.New("git-storage-outside-allowlist")
	errUnknownBaseRef    = errors.New("unknown-base-ref")
)

// DiffFileEntry is one changed file row returned in DiffSummary.Files.
type DiffFileEntry struct {
	Path            string `json:"path"`
	OldPath         string `json:"oldPath,omitempty"`
	Status          string `json:"status"` // "added" | "modified" | "deleted" | "renamed"
	Added           int    `json:"added"`
	Deleted         int    `json:"deleted"`
	Binary          bool   `json:"binary"`
	Sensitive       bool   `json:"sensitive"`
	UnsupportedPath bool   `json:"unsupportedPath,omitempty"`
}

// DiffSummary is the response payload for GET /api/executions/diff.
type DiffSummary struct {
	Project           string          `json:"project"`
	RunID             string          `json:"runId,omitempty"`
	RunKind           string          `json:"runKind,omitempty"`
	Branch            string          `json:"branch"`
	BaseRef           string          `json:"baseRef,omitempty"`
	BaseSHA           string          `json:"baseSha"`
	HeadSHA           string          `json:"headSha"`
	Available         bool            `json:"available"`
	UnavailableReason string          `json:"unavailableReason,omitempty"`
	TotalAdded        int             `json:"totalAdded"`
	TotalDeleted      int             `json:"totalDeleted"`
	TotalFiles        int             `json:"totalFiles"`
	Truncated         bool            `json:"truncated"`
	Files             []DiffFileEntry `json:"files"`
}

// DiffFileContent is the response payload for GET /api/executions/diff/file.
type DiffFileContent struct {
	Path      string `json:"path"`
	OldPath   string `json:"oldPath,omitempty"`
	Status    string `json:"status"`
	Original  string `json:"original"`
	Modified  string `json:"modified"`
	Binary    bool   `json:"binary"`
	Sensitive bool   `json:"sensitive"`
	TooLarge  bool   `json:"tooLarge"`
	Symlink   bool   `json:"symlink,omitempty"`
	Stale     bool   `json:"stale,omitempty"`
}

// DiffQuery identifies a diff target in either run mode or project mode.
type DiffQuery struct {
	Project string
	RunID   string
	Branch  string
	Base    string
}

// DiffFileQuery identifies one file within a diff target, with optional range
// pins (BaseSHA / HeadSHA) for stale detection.
type DiffFileQuery struct {
	DiffQuery
	Path    string
	BaseSHA string
	HeadSHA string
}

// DiffDeps carries per-request dependencies for DiffService.
type DiffDeps struct {
	ReposRoot string
	DBReader  *db.DbReader
	Now       func() time.Time
	Realpath  func(string) (string, error)
	Budget    *InspectionBudget
}

type attrProbeFlight struct {
	done   chan struct{}
	ok     bool
	err    error
	rawErr error
}

// DiffService collects read-only committed Git diffs using an injected runner
// and per-instance cached Git capability probe.
type DiffService struct {
	runner host.CmdRunner

	attrMu      sync.Mutex
	attrChecked bool
	attrOK      bool
	attrFlight  *attrProbeFlight
}

// NewDiffService returns a DiffService backed by runner (defaulting to host.ExecRunner).
func NewDiffService(runner host.CmdRunner) *DiffService {
	if runner == nil {
		runner = host.ExecRunner{}
	}
	return &DiffService{runner: runner}
}

// IsDiffSensitivePath reports whether any slash-separated segment of rel
// matches files.SensitiveBasenameRe, exempting committed template files
// .env.example, .env.sample, and .env.template.
func IsDiffSensitivePath(rel string) bool {
	for _, seg := range strings.Split(rel, "/") {
		if seg == ".env.example" || seg == ".env.sample" || seg == ".env.template" {
			continue
		}
		if files.SensitiveBasenameRe.MatchString(seg) {
			return true
		}
	}
	return false
}

// --- Pure-Go validation & containment ---------------------------------------

func isValidRefLexical(s string) bool {
	if s == "" || len(s) > 256 || strings.HasPrefix(s, "-") || strings.Contains(s, "..") {
		return false
	}
	for _, r := range s {
		if r <= 0x1f || r == 0x7f || unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

func validateDiffQueryLexical(q DiffQuery) error {
	if !projectLabelRe.MatchString(q.Project) {
		return errInvalidParams
	}
	if q.RunID != "" {
		if !core.RunIDRe.MatchString(q.RunID) {
			return errInvalidParams
		}
		if q.Branch != "" || q.Base != "" {
			return errInvalidParams
		}
		return nil
	}
	if q.Branch != "" && !isValidRefLexical(q.Branch) {
		return errInvalidParams
	}
	if q.Base != "" {
		if !isValidRefLexical(q.Base) {
			return errInvalidParams
		}
		if strings.HasPrefix(q.Base, "refs/") &&
			!strings.HasPrefix(q.Base, "refs/heads/") &&
			!strings.HasPrefix(q.Base, "refs/remotes/") {
			return errInvalidParams
		}
	}
	return nil
}

// --- Public API: GetSummary & GetFile ---------------------------------------

// GetSummary returns the committed diff file list and metadata for q.
func (s *DiffService) GetSummary(ctx context.Context, q DiffQuery, deps DiffDeps) (DiffSummary, error) {
	if err := validateDiffQueryLexical(q); err != nil {
		return DiffSummary{}, err
	}
	resolved, err := s.resolveTarget(ctx, q, deps)
	if err != nil {
		return DiffSummary{}, err
	}
	if !resolved.Available {
		return resolved.unavailableSummary(), nil
	}
	entries, err := s.listDiffEntries(ctx, resolved.GitDirs, resolved.BaseSHA, resolved.HeadSHA)
	if err != nil {
		return DiffSummary{}, err
	}
	outFiles := make([]DiffFileEntry, 0, min(len(entries), diffMaxFiles))
	totalAdded := 0
	totalDeleted := 0
	for i, e := range entries {
		totalAdded += e.added
		totalDeleted += e.deleted
		if i < diffMaxFiles {
			outFiles = append(outFiles, DiffFileEntry{
				Path:            e.displayPath,
				OldPath:         e.displayOldPath,
				Status:          e.status,
				Added:           e.added,
				Deleted:         e.deleted,
				Binary:          e.binary,
				Sensitive:       e.sensitive,
				UnsupportedPath: e.unsupported,
			})
		}
	}
	return DiffSummary{
		Project:      resolved.Project,
		RunID:        resolved.RunID,
		RunKind:      resolved.RunKind,
		Branch:       resolved.Branch,
		BaseRef:      resolved.BaseRef,
		BaseSHA:      resolved.BaseSHA,
		HeadSHA:      resolved.HeadSHA,
		Available:    true,
		TotalAdded:   totalAdded,
		TotalDeleted: totalDeleted,
		TotalFiles:   len(entries),
		Truncated:    len(entries) > diffMaxFiles,
		Files:        outFiles,
	}, nil
}

type lsTreeEntry struct {
	oid     string
	size    int64
	symlink bool
}

func (s *DiffService) inspectTreeEntry(ctx context.Context, gitDirs validatedGitDirs, commitSHA, expectedPath string) (lsTreeEntry, error) {
	res, err := s.runner.Run(ctx, diffGitCommand(gitDirs, diffMetaMaxBytes,
		"--literal-pathspecs", "ls-tree", "-l", "-z", commitSHA, "--", expectedPath,
	))
	if err != nil || res.ExitCode != 0 {
		return lsTreeEntry{}, gitExecErr(err)
	}
	records := splitNullTokens(res.Stdout)
	if len(records) != 1 {
		return lsTreeEntry{}, errors.New("file-not-found-in-tree")
	}
	meta, path, ok := strings.Cut(records[0], "\t")
	if !ok || path != expectedPath {
		return lsTreeEntry{}, errors.New("file-not-found-in-tree")
	}
	fields := strings.Fields(meta)
	if len(fields) != 4 {
		return lsTreeEntry{}, errors.New("unexpected ls-tree output")
	}
	mode, objType, oid, sizeStr := fields[0], fields[1], fields[2], fields[3]
	if objType != "blob" {
		return lsTreeEntry{}, errors.New("unsupported-file-mode")
	}
	isSymlink := false
	switch mode {
	case "100644", "100755":
	case "120000":
		isSymlink = true
	default:
		return lsTreeEntry{}, errors.New("unsupported-file-mode")
	}
	if !isLowerHex40(oid) {
		return lsTreeEntry{}, errors.New("unexpected ls-tree oid")
	}
	size, parseErr := strconv.ParseInt(sizeStr, 10, 64)
	if parseErr != nil || size < 0 {
		return lsTreeEntry{}, errors.New("unexpected ls-tree size")
	}
	return lsTreeEntry{
		oid:     oid,
		size:    size,
		symlink: isSymlink,
	}, nil
}

type blobReadResult struct {
	content  string
	tooLarge bool
	binary   bool
}

func (s *DiffService) readBlob(ctx context.Context, gitDirs validatedGitDirs, oid string) (blobReadResult, error) {
	res, err := s.runner.Run(ctx, diffGitCommand(gitDirs, diffBlobMaxBytes+1, "cat-file", "blob", oid))
	if errors.Is(err, host.ErrOutputCapExceeded) {
		return blobReadResult{tooLarge: true}, nil
	}
	if err != nil || res.ExitCode != 0 {
		return blobReadResult{}, gitExecErr(err)
	}
	raw := []byte(res.Stdout)
	if int64(len(raw)) > diffBlobMaxBytes {
		return blobReadResult{tooLarge: true}, nil
	}
	if files.IsBinary(raw) || !utf8.Valid(raw) {
		return blobReadResult{binary: true}, nil
	}
	return blobReadResult{content: res.Stdout}, nil
}

func isRangeDisappearedReason(reason string) bool {
	switch reason {
	case "commits-pruned", "no-commits-yet", "branch-not-found", "no-base-branch", "no-merge-base", "no-commits":
		return true
	default:
		return false
	}
}

// GetFile returns original and modified blob contents for one file in the
// resolved diff, enforcing stale checks, path membership, sensitive masking,
// size caps, and UTF-8/binary detection.
func (s *DiffService) GetFile(ctx context.Context, q DiffFileQuery, deps DiffDeps) (DiffFileContent, error) {
	if err := validateDiffQueryLexical(q.DiffQuery); err != nil {
		return DiffFileContent{}, err
	}
	if !isValidDiffPath(q.Path) {
		return DiffFileContent{}, errInvalidParams
	}
	if (q.BaseSHA != "" && !isLowerHex40(q.BaseSHA)) || (q.HeadSHA != "" && !isLowerHex40(q.HeadSHA)) {
		return DiffFileContent{}, errInvalidParams
	}

	hasRangeCheck := q.BaseSHA != "" || q.HeadSHA != ""
	resolved, err := s.resolveTarget(ctx, q.DiffQuery, deps)
	if err != nil {
		if hasRangeCheck && errors.Is(err, errUnknownBaseRef) {
			return DiffFileContent{Path: q.Path, Stale: true}, nil
		}
		return DiffFileContent{}, err
	}
	if !resolved.Available {
		if hasRangeCheck && isRangeDisappearedReason(resolved.UnavailableReason) {
			return DiffFileContent{Path: q.Path, Stale: true}, nil
		}
		return DiffFileContent{}, errors.New(resolved.UnavailableReason)
	}
	if hasRangeCheck {
		if (q.BaseSHA != "" && resolved.BaseSHA != q.BaseSHA) || (q.HeadSHA != "" && resolved.HeadSHA != q.HeadSHA) {
			return DiffFileContent{Path: q.Path, Stale: true}, nil
		}
	}

	entries, err := s.listDiffEntries(ctx, resolved.GitDirs, resolved.BaseSHA, resolved.HeadSHA)
	if err != nil {
		return DiffFileContent{}, err
	}
	var matched *rawDiffEntry
	for i := range entries {
		if entries[i].rawPath == q.Path {
			matched = &entries[i]
			break
		}
	}
	if matched == nil || matched.unsupported {
		return DiffFileContent{}, errInvalidParams
	}
	if matched.sensitive {
		return DiffFileContent{
			Path:      matched.displayPath,
			OldPath:   matched.displayOldPath,
			Status:    matched.status,
			Sensitive: true,
		}, nil
	}

	needBase := matched.status == "modified" || matched.status == "deleted" || matched.status == "renamed"
	needHead := matched.status == "added" || matched.status == "modified" || matched.status == "renamed"
	basePath := matched.rawPath
	if matched.status == "renamed" {
		basePath = matched.rawOldPath
	}

	var baseTree, headTree lsTreeEntry
	if needBase {
		baseTree, err = s.inspectTreeEntry(ctx, resolved.GitDirs, resolved.BaseSHA, basePath)
		if err != nil {
			return DiffFileContent{}, err
		}
	}
	if needHead {
		headTree, err = s.inspectTreeEntry(ctx, resolved.GitDirs, resolved.HeadSHA, matched.rawPath)
		if err != nil {
			return DiffFileContent{}, err
		}
	}

	symlink := (needBase && baseTree.symlink) || (needHead && headTree.symlink)
	if (needBase && baseTree.size > diffBlobMaxBytes) || (needHead && headTree.size > diffBlobMaxBytes) {
		return DiffFileContent{
			Path:     matched.displayPath,
			OldPath:  matched.displayOldPath,
			Status:   matched.status,
			TooLarge: true,
			Symlink:  symlink,
		}, nil
	}

	var origRes, modRes blobReadResult
	if needBase {
		origRes, err = s.readBlob(ctx, resolved.GitDirs, baseTree.oid)
		if err != nil {
			return DiffFileContent{}, err
		}
	}
	if needHead {
		modRes, err = s.readBlob(ctx, resolved.GitDirs, headTree.oid)
		if err != nil {
			return DiffFileContent{}, err
		}
	}
	if origRes.tooLarge || modRes.tooLarge {
		return DiffFileContent{
			Path:     matched.displayPath,
			OldPath:  matched.displayOldPath,
			Status:   matched.status,
			TooLarge: true,
			Symlink:  symlink,
		}, nil
	}
	if origRes.binary || modRes.binary {
		return DiffFileContent{
			Path:    matched.displayPath,
			OldPath: matched.displayOldPath,
			Status:  matched.status,
			Binary:  true,
			Symlink: symlink,
		}, nil
	}
	return DiffFileContent{
		Path:     matched.displayPath,
		OldPath:  matched.displayOldPath,
		Status:   matched.status,
		Original: origRes.content,
		Modified: modRes.content,
		Symlink:  symlink,
	}, nil
}
