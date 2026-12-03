package host

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
)

func resolvePath(base, target string) string {
	if filepath.IsAbs(target) {
		return filepath.Clean(target)
	}
	return filepath.Clean(filepath.Join(base, target))
}

func readBoundedRegularFile(path string, extraFlags int, cap int64) ([]byte, time.Time, error) {
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NONBLOCK|unix.O_CLOEXEC|extraFlags, 0)
	if err != nil {
		return nil, time.Time{}, err
	}
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		_ = unix.Close(fd)
		return nil, time.Time{}, err
	}
	if st.Mode&unix.S_IFMT != unix.S_IFREG {
		_ = unix.Close(fd)
		return nil, time.Time{}, errors.New("not a regular file")
	}
	if st.Size > cap {
		_ = unix.Close(fd)
		return nil, time.Time{}, errors.New("file too large")
	}
	f := os.NewFile(uintptr(fd), path)
	defer func() { _ = f.Close() }()
	data, err := io.ReadAll(io.LimitReader(f, cap+1))
	if err != nil {
		return nil, time.Time{}, err
	}
	if int64(len(data)) > cap {
		return nil, time.Time{}, errors.New("file too large")
	}
	return data, time.Unix(st.Mtim.Unix()), nil
}

// readBoundedRegular reads at most cap bytes from a regular file, failing on
// anything larger or non-regular.
func readBoundedRegular(path string, cap int64) ([]byte, error) {
	data, _, err := readBoundedRegularFile(path, 0, cap)
	return data, err
}

func parseGitdirRef(content string) (string, bool) {
	for _, line := range splitAdjustedLines(content) {
		if strings.HasPrefix(line, "gitdir:") {
			ref := strings.TrimSpace(line[len("gitdir:"):])
			if ref == "" {
				return "", false
			}
			return ref, true
		}
	}
	return "", false
}

func parseCommondir(content string) (string, bool) {
	for _, line := range splitAdjustedLines(content) {
		trimmed := strings.TrimSpace(line)
		if trimmed != "" {
			return trimmed, true
		}
	}
	return "", false
}

// IsLinkedWorktree reports whether checkoutAbs is a linked git worktree whose
// administrative dir lives under <common>/worktrees and whose commondir
// resolves back to that common dir.
func IsLinkedWorktree(checkoutAbs string) bool {
	rawGit, err := readBoundedRegular(filepath.Join(checkoutAbs, ".git"), statusCap)
	if err != nil {
		return false
	}
	ref, ok := parseGitdirRef(string(rawGit))
	if !ok {
		return false
	}
	gitdir := resolvePath(checkoutAbs, ref)
	rawCommon, err := readBoundedRegular(filepath.Join(gitdir, "commondir"), statusCap)
	if err != nil {
		return false
	}
	commondir, ok := parseCommondir(string(rawCommon))
	if !ok {
		return false
	}
	if filepath.Base(filepath.Dir(gitdir)) != "worktrees" {
		return false
	}
	return filepath.Dir(filepath.Dir(gitdir)) == resolvePath(gitdir, commondir)
}

var depthTwoExcludes = map[string]bool{
	"node_modules": true,
	".git":         true,
	".next":        true,
	"dist":         true,
	"build":        true,
	".jax-trash":   true,
	".local":       true,
	".jax-os":      true,
}

func containedInRoot(rootCanonical, candidate string) bool {
	rel, err := filepath.Rel(rootCanonical, candidate)
	if err != nil {
		return false
	}
	return rel == "" || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel))
}

type statusReadKind int

const (
	statusOK statusReadKind = iota
	statusMissing
	statusFailed
)

type statusRead struct {
	kind  statusReadKind
	text  string
	mtime string
}

func readCandidateStatus(rootCanonical, checkout string) statusRead {
	canonical, err := filepath.EvalSymlinks(filepath.Join(checkout, ".jax-os", "status.md"))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) || errors.Is(err, syscall.ENOTDIR) {
			return statusRead{kind: statusMissing}
		}
		return statusRead{kind: statusFailed}
	}
	if !containedInRoot(rootCanonical, canonical) {
		return statusRead{kind: statusFailed}
	}
	data, mtime, err := readBoundedRegularFile(canonical, unix.O_NOFOLLOW, statusCap)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) || errors.Is(err, syscall.ENOTDIR) {
			return statusRead{kind: statusMissing}
		}
		return statusRead{kind: statusFailed}
	}
	return statusRead{kind: statusOK, text: string(data), mtime: core.FormatTS(mtime)}
}

type candidate struct {
	key  string
	abs  string
	dir  string
	path string
}

type ownership int

const (
	ownershipNone ownership = iota
	ownershipOwner
	ownershipUnknown
)

func entryPresent(path string) (bool, bool) {
	_, err := os.Lstat(path)
	if err == nil {
		return true, true
	}
	if errors.Is(err, os.ErrNotExist) || errors.Is(err, syscall.ENOTDIR) {
		return false, true
	}
	return false, false
}

func ownershipOf(checkout string) ownership {
	gitPresent, gitKnown := entryPresent(filepath.Join(checkout, ".git"))
	statusPresent, statusKnown := entryPresent(filepath.Join(checkout, ".jax-os", "status.md"))
	if !gitKnown || !statusKnown {
		return ownershipUnknown
	}
	if gitPresent || statusPresent {
		return ownershipOwner
	}
	return ownershipNone
}

type ownerInfo struct {
	count     int
	uncertain bool
}

type scanState struct {
	skipped int
	counted map[string]bool
}

func (s *scanState) markSkipped(key string) {
	if s.counted[key] {
		return
	}
	s.counted[key] = true
	s.skipped++
}

// ScanProjects performs the bounded depth-1/depth-2 scan.
func ScanProjects(reposRoot string) (ProjectScan, error) {
	canonRoot, err := filepath.EvalSymlinks(reposRoot)
	if err != nil {
		return ProjectScan{}, err
	}
	state := &scanState{counted: make(map[string]bool)}
	candidates := make([]candidate, 0)
	depthOne := make([]candidate, 0)

	entries, err := os.ReadDir(reposRoot)
	if err != nil {
		return ProjectScan{}, err
	}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		abs := filepath.Join(reposRoot, entry.Name())
		if IsLinkedWorktree(abs) {
			continue
		}
		parent := candidate{key: entry.Name(), abs: abs, dir: entry.Name()}
		depthOne = append(depthOne, parent)
		candidates = append(candidates, parent)
	}

	for _, parent := range depthOne {
		children, err := os.ReadDir(parent.abs)
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) && !errors.Is(err, syscall.ENOTDIR) {
				state.markSkipped(parent.dir)
			}
			continue
		}
		for _, entry := range children {
			if !entry.IsDir() || depthTwoExcludes[entry.Name()] {
				continue
			}
			abs := filepath.Join(parent.abs, entry.Name())
			if IsLinkedWorktree(abs) {
				continue
			}
			candidates = append(candidates, candidate{
				key:  parent.dir + "/" + entry.Name(),
				abs:  abs,
				dir:  entry.Name(),
				path: parent.dir + "/" + entry.Name(),
			})
		}
	}

	type card struct {
		key     string
		project Project
	}
	cards := make([]card, 0)
	for _, c := range candidates {
		read := readCandidateStatus(canonRoot, c.abs)
		switch read.kind {
		case statusMissing:
			continue
		case statusFailed:
			state.markSkipped(c.key)
			continue
		}
		parsed, ok := ParseStatusMd(read.text)
		if !ok {
			state.markSkipped(c.key)
			continue
		}
		project := Project{
			Dir:             c.dir,
			Path:            c.path,
			Name:            parsed.Name,
			Stage:           parsed.Stage,
			Gate:            parsed.Gate,
			LegacyGateField: parsed.LegacyGateField,
			Builder:         parsed.Builder,
			Branch:          parsed.Branch,
			Tmux:            parsed.Tmux,
			Flag:            parsed.Flag,
			Updated:         parsed.Updated,
			Now:             parsed.Now,
			Residuals:       parsed.Residuals,
			StatusMtime:     read.mtime,
			Archived:        parsed.Archived,
		}
		if project.Name == "" {
			project.Name = c.dir
		}
		if project.Residuals == nil {
			project.Residuals = []string{}
		}
		cards = append(cards, card{key: c.key, project: project})
	}

	owners := make(map[string]*ownerInfo)
	for _, c := range candidates {
		own := ownershipOf(c.abs)
		if own == ownershipNone {
			continue
		}
		info := owners[c.dir]
		if info == nil {
			info = &ownerInfo{}
			owners[c.dir] = info
		}
		if own == ownershipOwner {
			info.count++
		} else {
			info.uncertain = true
		}
	}
	collided := make(map[string]bool)
	for name, info := range owners {
		if info.count > 1 || info.uncertain {
			collided[name] = true
		}
	}

	projects := make([]Project, 0, len(cards))
	for _, c := range cards {
		if collided[c.project.Dir] {
			state.markSkipped(c.key)
			continue
		}
		projects = append(projects, c.project)
	}
	for _, c := range candidates {
		if !collided[c.dir] {
			continue
		}
		own := ownershipOf(c.abs)
		if own == ownershipOwner || own == ownershipUnknown {
			state.markSkipped(c.key)
		}
	}

	sortProjects(projects)
	return ProjectScan{Projects: projects, Skipped: state.skipped, ReposRoot: reposRoot}, nil
}
