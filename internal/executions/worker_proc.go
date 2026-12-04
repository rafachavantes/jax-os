package executions

import (
	"context"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/host"
)

type PaneInfo struct {
	Session string
	PaneID  string
	PanePID int
}

var paneLineRe = regexp.MustCompile(`^(%[0-9]{1,10}) ([0-9]{1,10}) (.+)$`)

func ParsePaneSnapshot(text string) []PaneInfo {
	panes := make([]PaneInfo, 0)
	for _, raw := range strings.Split(text, "\n") {
		line := strings.TrimSpace(strings.TrimSuffix(raw, "\r"))
		if line == "" {
			continue
		}
		match := paneLineRe.FindStringSubmatch(line)
		if match == nil {
			continue
		}
		pid, err := strconv.Atoi(match[2])
		if err != nil || pid <= 0 || pid > 9007199254740991 {
			continue
		}
		panes = append(panes, PaneInfo{Session: match[3], PaneID: match[1], PanePID: pid})
	}
	return panes
}

type ProcStat struct {
	Pid        int
	PPid       int
	StartTicks string
}

var startTicksRe = regexp.MustCompile(`^[0-9]{1,20}$`)

// ParseProcStat parses from the LAST ')' because comm may contain spaces and
// parentheses.
func ParseProcStat(text string) *ProcStat {
	open := strings.Index(text, "(")
	close := strings.LastIndex(text, ")")
	if open <= 0 || close <= open {
		return nil
	}
	pid, err := strconv.Atoi(strings.TrimSpace(text[:open]))
	if err != nil || pid <= 0 || pid > 9007199254740991 {
		return nil
	}
	rest := strings.Fields(strings.TrimSpace(text[close+1:]))
	if len(rest) < 20 {
		return nil
	}
	ppid, err := strconv.Atoi(rest[1])
	if err != nil || ppid < 0 || ppid > 9007199254740991 {
		return nil
	}
	if !startTicksRe.MatchString(rest[19]) {
		return nil
	}
	return &ProcStat{Pid: pid, PPid: ppid, StartTicks: rest[19]}
}

type ProcReader interface {
	Stat(pid int) (string, bool)
	Children(pid int) ([]int, bool)
	Cmdline(pid int) ([]string, bool)
	Cwd(pid int) (string, bool)
	Exe(pid int) (string, bool)
}

type defaultProcReader struct{}

func readProcCapped(path string, cap int) (string, bool) {
	data, err := readBoundedFile(path, int64(cap))
	if err != nil {
		return "", false
	}
	return string(data), true
}

func (defaultProcReader) Stat(pid int) (string, bool) {
	return readProcCapped(filepath.Join("/proc", strconv.Itoa(pid), "stat"), 4*1024)
}

func (defaultProcReader) Children(pid int) ([]int, bool) {
	text, ok := readProcCapped(filepath.Join("/proc", strconv.Itoa(pid), "task", strconv.Itoa(pid), "children"), 4*1024)
	if !ok {
		return nil, false
	}
	fields := strings.Fields(text)
	out := make([]int, 0, len(fields))
	for _, field := range fields {
		id, err := strconv.Atoi(field)
		if err != nil || id <= 0 || id > 9007199254740991 {
			return nil, false
		}
		out = append(out, id)
	}
	return out, true
}

func (defaultProcReader) Cmdline(pid int) ([]string, bool) {
	text, ok := readProcCapped(filepath.Join("/proc", strconv.Itoa(pid), "cmdline"), 16*1024)
	if !ok {
		return nil, false
	}
	argv := strings.Split(text, "\x00")
	if len(argv) > 0 && argv[len(argv)-1] == "" {
		argv = argv[:len(argv)-1]
	}
	if len(argv) == 0 {
		return nil, false
	}
	return argv, true
}

func (defaultProcReader) Cwd(pid int) (string, bool) {
	value, err := os.Readlink(filepath.Join("/proc", strconv.Itoa(pid), "cwd"))
	if err != nil {
		return "", false
	}
	return value, true
}

func (defaultProcReader) Exe(pid int) (string, bool) {
	value, err := os.Readlink(filepath.Join("/proc", strconv.Itoa(pid), "exe"))
	if err != nil {
		return "", false
	}
	return value, true
}

func DefaultTmuxSnapshot(ctx context.Context) (string, error) {
	runner := host.ExecRunner{}
	result, err := runner.Run(ctx, host.Command{
		Name: "tmux", Args: []string{"list-panes", "-a", "-F", "#{pane_id} #{pane_pid} #{session_name}"},
		Timeout: 500 * time.Millisecond, MaxBytes: 256 * 1024,
	})
	if err != nil {
		return result.Stderr, err
	}
	return result.Stdout, nil
}

var (
	noServerWorkerRe = regexp.MustCompile(`(?i)no server running`)
	noSocketWorkerRe = regexp.MustCompile(`(?i)error connecting to .*(?:no such file or directory|enoent)`)
)

const (
	workerDeadlineMs = 1000
	maxWorkerRuns    = 12
	maxCandidates    = 8
	maxDepth         = 2
	lastGoodMax      = 200
	lastGoodTTL      = 60_000
)

type WorkerTarget struct {
	Destination  string
	RunID        string
	StartEventID *int64
	StartTs      *string
	Session      *string
	ManifestPath *string
	Repo         *string
}

func WorkerKey(target WorkerTarget) string {
	start := "none"
	if target.StartEventID != nil {
		start = strconv.FormatInt(*target.StartEventID, 10)
	}
	return target.Destination + "/" + target.RunID + "/" + start
}

type lastGoodEntry struct {
	At         int64
	ObservedAt string
}

type WorkerDeps struct {
	Tmux           func(context.Context) (string, error)
	Proc           ProcReader
	Realpath       func(string) (string, error)
	Now            func() time.Time
	Budget         *InspectionBudget
	PerReadTimeout time.Duration
	MaxRuns        int
	WorkerTimeout  time.Duration
	LauncherPath   string
	Cache          map[string]lastGoodEntry
}

var (
	lastGoodMu      sync.Mutex
	defaultLastGood = make(map[string]lastGoodEntry)
)

func rememberObservation(store map[string]lastGoodEntry, key string, nowMs int64, observedAt string) {
	lastGoodMu.Lock()
	defer lastGoodMu.Unlock()
	store[key] = lastGoodEntry{At: nowMs, ObservedAt: observedAt}
	for len(store) > lastGoodMax {
		oldest := ""
		var oldestAt int64
		for candidate, entry := range store {
			if oldest == "" || entry.At < oldestAt {
				oldest = candidate
				oldestAt = entry.At
			}
		}
		if oldest == "" {
			break
		}
		delete(store, oldest)
	}
}

func priorObservation(store map[string]lastGoodEntry, key string, nowMs int64) *lastGoodEntry {
	lastGoodMu.Lock()
	defer lastGoodMu.Unlock()
	entry, ok := store[key]
	if !ok {
		return nil
	}
	if nowMs-entry.At > lastGoodTTL {
		delete(store, key)
		return nil
	}
	return &entry
}
