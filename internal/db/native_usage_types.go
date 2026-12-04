package db

import (
	"errors"
	"math"
	"regexp"
	"time"
)

// UsageHarnesses is the fixed source order shared by every response.
var UsageHarnesses = []string{"claude", "codex", "opencode", "agy"}

const (
	UnknownModelFilter = "__unknown__"
	NoProjectFilter    = "__none__"
	MaxSafeInt         = int64(9007199254740991)
)

var (
	ErrAggregateOverflow  = errors.New("aggregate-overflow")
	ErrBadDateRange       = errors.New("bad-date-range")
	ErrCheckpointConflict = errors.New("checkpoint-conflict")
)

// UsageSlice is one by-agent/by-model/by-project aggregate.
type UsageSlice struct {
	Name      string   `json:"name"`
	AllInput  int64    `json:"allInput"`
	AllOutput int64    `json:"allOutput"`
	Tokens    int64    `json:"tokens"`
	Cost      *float64 `json:"cost"`
	Currency  *string  `json:"currency"`
	Items     int64    `json:"items"`
}

type ProjectTotal struct {
	Name      string `json:"name"`
	Tokens    int64  `json:"tokens"`
	AllInput  int64  `json:"allInput"`
	AllOutput int64  `json:"allOutput"`
}

type DailyUsagePoint struct {
	Date   string `json:"date"`
	Input  int64  `json:"input"`
	Output int64  `json:"output"`
	Tokens int64  `json:"tokens"`
}

type CostCoverage struct {
	Measured    int64 `json:"measured"`
	Total       int64 `json:"total"`
	UnknownUnit int64 `json:"unknownUnit"`
}

type SessionsSummary struct {
	Lead  int64 `json:"lead"`
	Child int64 `json:"child"`
}

type SourceProgress struct {
	FilesDone  int64 `json:"filesDone"`
	FilesTotal int64 `json:"filesTotal"`
}

type SourceCoverage struct {
	Source      string          `json:"source"`
	State       string          `json:"state"`
	LastRefresh *int64          `json:"lastRefresh"`
	Progress    *SourceProgress `json:"progress"`
	Warnings    []string        `json:"warnings"`
}

type UsageFilterOptions struct {
	Agents   []string `json:"agents"`
	Models   []string `json:"models"`
	Projects []string `json:"projects"`
}

type UsageHistoryInfo struct {
	CutoffDay                 string `json:"cutoffDay"`
	Indexing                  bool   `json:"indexing"`
	IncludesCurrentPartialDay bool   `json:"includesCurrentPartialDay"`
}

type NativeUsageSnapshot struct {
	Period                  int                `json:"period"`
	StartDay                string             `json:"startDay"`
	EndDay                  string             `json:"endDay"`
	TotalInput              int64              `json:"totalInput"`
	TotalOutput             int64              `json:"totalOutput"`
	TotalTokens             int64              `json:"totalTokens"`
	TotalCacheRead          *int64             `json:"totalCacheRead"`
	TotalCacheWrite         *int64             `json:"totalCacheWrite"`
	TotalReasoning          *int64             `json:"totalReasoning"`
	TotalCost               *float64           `json:"totalCost"`
	CostCurrency            *string            `json:"costCurrency"`
	CostCoverage            CostCoverage       `json:"costCoverage"`
	Daily                   []DailyUsagePoint  `json:"daily"`
	ByModel                 []UsageSlice       `json:"byModel"`
	ByAgent                 []UsageSlice       `json:"byAgent"`
	ByProject               []UsageSlice       `json:"byProject"`
	ProjectTotals           []ProjectTotal     `json:"projectTotals"`
	ProjectTotalsSince      *string            `json:"projectTotalsSince"`
	Sessions                SessionsSummary    `json:"sessions"`
	Sources                 []SourceCoverage   `json:"sources"`
	Filters                 UsageFilterOptions `json:"filters"`
	MixedProjectionSessions int64              `json:"mixedProjectionSessions"`
	ExcludedV1Items         int64              `json:"excludedV1Items"`
	History                 UsageHistoryInfo   `json:"history"`
	Warnings                []string           `json:"warnings"`
}

type UsageCost struct {
	Amount     float64 `json:"amount"`
	Provenance string  `json:"provenance"`
	Currency   *string `json:"currency"`
}

type NativeItemDetails struct {
	Input      *int64 `json:"input"`
	Output     *int64 `json:"output"`
	CacheRead  *int64 `json:"cacheRead"`
	CacheWrite *int64 `json:"cacheWrite"`
	Reasoning  *int64 `json:"reasoning"`
}

// NativeUsageItem is one normalized harness fact before persistence.
type NativeUsageItem struct {
	Harness          string            `json:"harness"`
	ItemID           string            `json:"itemId"`
	SessionID        string            `json:"sessionId"`
	ChildID          *string           `json:"childId"`
	ParentID         *string           `json:"parentId"`
	IsChild          bool              `json:"isChild"`
	Provenance       string            `json:"provenance"`
	Agent            string            `json:"agent"`
	Model            *string           `json:"model"`
	ModelConflict    bool              `json:"modelConflict"`
	IdentityConflict bool              `json:"identityConflict"`
	Ts               int64             `json:"ts"`
	UpdatedTs        int64             `json:"updatedTs"`
	Day              string            `json:"day"`
	AllInput         int64             `json:"allInput"`
	AllOutput        int64             `json:"allOutput"`
	Details          NativeItemDetails `json:"details"`
	Cost             *UsageCost        `json:"cost"`
	Projection       *string           `json:"projection"`
	FileIdentity     *string           `json:"fileIdentity"`
	TurnID           *string           `json:"turnId"`
	RootTurnID       *string           `json:"rootTurnId"`
	Cwd              *string           `json:"cwd"`
	RawModel         *string           `json:"rawModel"`
}

type NativeContext struct {
	FileIdentity string  `json:"fileIdentity"`
	TurnID       string  `json:"turnId"`
	RootTurnID   string  `json:"rootTurnId"`
	Model        string  `json:"model"`
	Cwd          *string `json:"cwd"`
}

type NativeFileCheckpoint struct {
	Source      string  `json:"source"`
	Identity    string  `json:"identity"`
	Child       bool    `json:"child"`
	Generation  string  `json:"generation"`
	Dev         string  `json:"dev"`
	Ino         string  `json:"ino"`
	Size        int64   `json:"size"`
	Mtime       int64   `json:"mtime"`
	Offset      int64   `json:"offset"`
	Discarding  bool    `json:"discarding"`
	Done        bool    `json:"done"`
	ProcessedAt int64   `json:"processedAt"`
	Warning     *string `json:"warning"`
}

// SourceStatusRow mirrors one native_usage_sources row.
type SourceStatusRow struct {
	Source      string
	State       string
	LastRefresh *int64
	Progress    *SourceProgress
	Warnings    []string
}

type UsageQueryParams struct {
	Range   int // 7, 30 or 90 when From/To are absent
	From    *string
	To      *string
	Agent   *string
	Model   *string
	Project *string
}

var dayPattern = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}$`)

func dayOf(seconds int64) string {
	return time.Unix(seconds, 0).UTC().Format("2006-01-02")
}

// UtcDay exports the snapshot's UTC calendar-day derivation.
func UtcDay(epochSeconds int64) string { return dayOf(epochSeconds) }

func isRealDay(value string) bool {
	if !dayPattern.MatchString(value) {
		return false
	}
	parsed, err := time.Parse("2006-01-02", value)
	return err == nil && parsed.Format("2006-01-02") == value
}

// ParseDayRange mirrors the TypeScript tri-state: (nil, nil) means no dates,
// ErrBadDateRange means invalid, otherwise the inclusive validated range.
func ParseDayRange(from, to string, nowSec int64) (*DayRange, error) {
	if from == "" && to == "" {
		return nil, nil
	}
	if from == "" || to == "" || !isRealDay(from) || !isRealDay(to) || from > to || to > dayOf(nowSec) {
		return nil, ErrBadDateRange
	}
	return &DayRange{From: from, To: to}, nil
}

type DayRange struct {
	From string
	To   string
}

func IsUsageRange(value string) bool {
	switch value {
	case "7d", "30d", "90d":
		return true
	}
	return false
}

// compareUTF16 orders strings by UTF-16 code units, matching JavaScript's
// relational comparison for supplementary characters.
func compareUTF16(a, b string) int {
	ar := []rune(a)
	br := []rune(b)
	ai, bi := 0, 0
	for ai < len(ar) && bi < len(br) {
		au := utf16Units(ar[ai])
		bu := utf16Units(br[bi])
		for k := 0; k < len(au) && k < len(bu); k++ {
			if au[k] != bu[k] {
				if au[k] < bu[k] {
					return -1
				}
				return 1
			}
		}
		if len(au) != len(bu) {
			if len(au) < len(bu) {
				return -1
			}
			return 1
		}
		ai++
		bi++
	}
	switch {
	case ai < len(ar):
		return 1
	case bi < len(br):
		return -1
	}
	return 0
}

func utf16Units(r rune) []uint16 {
	if r <= 0xFFFF {
		return []uint16{uint16(r)}
	}
	r -= 0x10000
	return []uint16{uint16(0xD800 + (r >> 10)), uint16(0xDC00 + (r & 0x3FF))}
}

func checkedAdd(total, value int64) (int64, error) {
	if value < 0 || value > MaxSafeInt {
		return 0, ErrAggregateOverflow
	}
	if total < 0 || total > MaxSafeInt-value {
		return 0, ErrAggregateOverflow
	}
	return total + value, nil
}

func checkedMoney(total, value float64) (float64, error) {
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
		return 0, ErrAggregateOverflow
	}
	next := total + value
	if math.IsNaN(next) || math.IsInf(next, 0) {
		return 0, ErrAggregateOverflow
	}
	return next, nil
}

func compareSlices(aName string, aTokens int64, bName string, bTokens int64, sentinel *string) int {
	if aTokens != bTokens {
		if aTokens > bTokens {
			return -1
		}
		return 1
	}
	if sentinel != nil {
		aSentinel := aName == *sentinel
		bSentinel := bName == *sentinel
		if aSentinel != bSentinel {
			if aSentinel {
				return 1
			}
			return -1
		}
	}
	return compareUTF16(aName, bName)
}
