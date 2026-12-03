package host

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const statusCap = 256 * 1024

// ProjectStage is the status.md pipeline stage.
type ProjectStage string

// ProjectGate is an optional human commitment; nil is the normal case.
type ProjectGate string

const (
	StageSpec   ProjectStage = "spec"
	StageBuild  ProjectStage = "build"
	StageReview ProjectStage = "review"
	StageTest   ProjectStage = "test"
	StageShip   ProjectStage = "ship"

	GateAwaitingApproval ProjectGate = "awaiting-approval"
	GateBlocked          ProjectGate = "blocked"
)

// Project mirrors the projects.ts card. Path is set only for depth-2
// projects; tmux and flag are omitted only when empty at either depth.
type Project struct {
	Dir             string       `json:"dir"`
	Path            string       `json:"path,omitempty"`
	Name            string       `json:"name"`
	Stage           ProjectStage `json:"stage"`
	Gate            *ProjectGate `json:"gate"`
	LegacyGateField bool         `json:"legacyGateField"`
	Builder         string       `json:"builder"`
	Branch          string       `json:"branch"`
	Tmux            string       `json:"tmux,omitempty"`
	Flag            string       `json:"flag,omitempty"`
	Updated         string       `json:"updated"`
	Now             string       `json:"now"`
	Residuals       []string     `json:"residuals"`
	StatusMtime     string       `json:"statusMtime"`
	Archived        bool         `json:"archived"`
}

// ProjectScan is the /api/mission/projects payload.
type ProjectScan struct {
	Projects  []Project `json:"projects"`
	Skipped   int       `json:"skipped"`
	ReposRoot string    `json:"reposRoot"`
}

// StatusFields is the parsed, dir-independent part of status.md.
type StatusFields struct {
	Name            string
	Stage           ProjectStage
	Gate            *ProjectGate
	LegacyGateField bool
	Builder         string
	Branch          string
	Tmux            string
	Flag            string
	Updated         string
	Now             string
	Residuals       []string
	Archived        bool
}

var frontmatterRe = regexp.MustCompile(`(?s)^---\r?\n(.*?)\r?\n---`)

func validStage(stage ProjectStage) bool {
	switch stage {
	case StageSpec, StageBuild, StageReview, StageTest, StageShip:
		return true
	}
	return false
}

func parseGate(fields map[string]string) (*ProjectGate, bool) {
	if raw, ok := fields["gate"]; ok {
		if raw == string(GateAwaitingApproval) || raw == string(GateBlocked) {
			gate := ProjectGate(raw)
			return &gate, false
		}
		return nil, false
	}
	if raw, ok := fields["state"]; ok {
		if raw == string(GateAwaitingApproval) || raw == string(GateBlocked) {
			gate := ProjectGate(raw)
			return &gate, true
		}
		return nil, true
	}
	return nil, false
}

func splitAdjustedLines(s string) []string {
	lines := strings.Split(s, "\n")
	for i := range lines {
		lines[i] = strings.TrimSuffix(lines[i], "\r")
	}
	return lines
}

// ParseStatusMd hand-parses the flat frontmatter and the Now/Residuals
// sections. A dir fallback for Name is applied by the caller.
func ParseStatusMd(raw string) (StatusFields, bool) {
	m := frontmatterRe.FindStringSubmatch(raw)
	if m == nil {
		return StatusFields{}, false
	}
	fields := make(map[string]string)
	for _, line := range splitAdjustedLines(m[1]) {
		i := strings.Index(line, ": ")
		if i > 0 {
			fields[strings.TrimSpace(line[:i])] = strings.TrimSpace(line[i+2:])
		}
	}
	stage := ProjectStage(fields["stage"])
	if !validStage(stage) {
		return StatusFields{}, false
	}
	gate, legacy := parseGate(fields)
	body := raw[len(m[0]):]
	return StatusFields{
		Name:            fields["project"],
		Stage:           stage,
		Gate:            gate,
		LegacyGateField: legacy,
		Builder:         fields["builder"],
		Branch:          fields["branch"],
		Tmux:            fields["tmux"],
		Flag:            fields["flag"],
		Updated:         fields["updated"],
		Now:             extractNow(body),
		Residuals:       extractResiduals(body),
		Archived:        fields["archived"] == "true",
	}, true
}

var nowHeadingRe = regexp.MustCompile(`^##\s+Now\s*$`)
var residualsHeadingRe = regexp.MustCompile(`^##\s+Residuals\s*$`)

func sectionLines(markdown string, heading *regexp.Regexp) []string {
	lines := splitAdjustedLines(markdown)
	start := -1
	for i, line := range lines {
		if heading.MatchString(line) {
			start = i
			break
		}
	}
	if start == -1 {
		return nil
	}
	return lines[start+1:]
}

func extractNow(markdown string) string {
	para := make([]string, 0)
	for _, line := range sectionLines(markdown, nowHeadingRe) {
		line = core.TrimJSWhitespace(line)
		if line == "" && len(para) == 0 {
			continue
		}
		if line == "" || strings.HasPrefix(line, "#") {
			break
		}
		para = append(para, line)
	}
	return strings.Join(para, " ")
}

func stripBullet(line string) string {
	if len(line) > 1 && (line[0] == '-' || line[0] == '*') {
		rest := line[1:]
		trimmed := strings.TrimLeftFunc(rest, core.IsJSWhitespace)
		if len(trimmed) < len(rest) {
			return trimmed
		}
	}
	return line
}

func extractResiduals(markdown string) []string {
	items := make([]string, 0)
	for _, line := range sectionLines(markdown, residualsHeadingRe) {
		line = core.TrimJSWhitespace(line)
		if line == "" && len(items) == 0 {
			continue
		}
		if line == "" || strings.HasPrefix(line, "#") {
			break
		}
		items = append(items, stripBullet(line))
	}
	return items
}

func resolvePath(base, target string) string {
	if filepath.IsAbs(target) {
		return filepath.Clean(target)
	}
	return filepath.Clean(filepath.Join(base, target))
}

// readBoundedRegular reads at most cap bytes from a regular file, failing on
// anything larger or non-regular.
func readBoundedRegular(path string, cap int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, errors.New("not a regular file")
	}
	if info.Size() > cap {
		return nil, errors.New("file too large")
	}
	data, err := io.ReadAll(io.LimitReader(f, cap+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > cap {
		return nil, errors.New("file too large")
	}
	return data, nil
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
	f, err := os.Open(canonical)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) || errors.Is(err, syscall.ENOTDIR) {
			return statusRead{kind: statusMissing}
		}
		return statusRead{kind: statusFailed}
	}
	defer func() { _ = f.Close() }()
	info, err := f.Stat()
	if err != nil {
		return statusRead{kind: statusFailed}
	}
	if !info.Mode().IsRegular() || info.Size() > statusCap {
		return statusRead{kind: statusFailed}
	}
	data, err := io.ReadAll(io.LimitReader(f, statusCap+1))
	if err != nil || int64(len(data)) > statusCap {
		return statusRead{kind: statusFailed}
	}
	return statusRead{kind: statusOK, text: string(data), mtime: core.FormatTS(info.ModTime())}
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

func parseInstant(value string) (time.Time, bool) {
	if value == "" {
		return time.Time{}, false
	}
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339} {
		if t, err := time.Parse(layout, value); err == nil {
			return t, true
		}
	}
	return time.Time{}, false
}

func sortProjects(projects []Project) {
	sort.SliceStable(projects, func(i, j int) bool {
		ti, oki := parseInstant(projects[i].Updated)
		tj, okj := parseInstant(projects[j].Updated)
		if oki && okj {
			if !ti.Equal(tj) {
				return ti.After(tj)
			}
			return projects[i].Updated > projects[j].Updated
		}
		if oki != okj {
			return oki
		}
		return projects[i].Updated > projects[j].Updated
	})
}
