package core

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
)

type ProjectWidth string

const (
	WidthThird ProjectWidth = "third"
	WidthHalf  ProjectWidth = "half"
	WidthFull  ProjectWidth = "full"
)

type PrScope string

const (
	PrScopeMine PrScope = "mine"
	PrScopeAll  PrScope = "all"
)

type LayoutEntry struct {
	Project string       `json:"project"`
	Width   ProjectWidth `json:"width"`
}

type CockpitSnapshot struct {
	Revision int           `json:"revision"`
	Layout   []LayoutEntry `json:"layout"`
	PrScope  PrScope       `json:"prScope"`
}

const (
	MaxLayoutProjects  = 500
	MaxProjectKeyChars = 256
)

var (
	ErrMalformedLayout = errors.New("malformed layout")
	ErrTooManyLayouts  = errors.New("too-many-layout-projects")
)

// ProjectWidths and PRScopes are the closed value sets.
var ProjectWidths = []ProjectWidth{WidthThird, WidthHalf, WidthFull}
var PRScopes = []PrScope{PrScopeMine, PrScopeAll}

func IsProjectWidth(value string) bool {
	for _, w := range ProjectWidths {
		if string(w) == value {
			return true
		}
	}
	return false
}

func IsPrScope(value string) bool {
	for _, s := range PRScopes {
		if string(s) == value {
			return true
		}
	}
	return false
}

// NormalizeProjectKey enforces a bounded normalized relative key: 1..=256
// UTF-16 units, no ASCII control chars, no backslash, no absolute prefix,
// no empty/dot/dot-dot segments.
func NormalizeProjectKey(value string) (string, bool) {
	n := UTF16Len(value)
	if n < 1 || n > MaxProjectKeyChars {
		return "", false
	}
	for _, r := range value {
		if r <= 0x1f || r == 0x7f {
			return "", false
		}
	}
	if strings.ContainsRune(value, '\\') || value[0] == '/' {
		return "", false
	}
	start := 0
	for i := 0; i <= len(value); i++ {
		if i == len(value) || value[i] == '/' {
			segment := value[start:i]
			if segment == "" || segment == "." || segment == ".." {
				return "", false
			}
			start = i + 1
		}
	}
	return value, true
}

// ParseLayoutEntries strictly parses a stored/submitted layout JSON array:
// closed 2-key objects, unique normalized project keys, ≤500 entries.
func ParseLayoutEntries(raw []byte) ([]LayoutEntry, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, ErrMalformedLayout
	}
	var items []json.RawMessage
	if err := json.Unmarshal(trimmed, &items); err != nil {
		return nil, ErrMalformedLayout
	}
	if len(items) > MaxLayoutProjects {
		return nil, ErrTooManyLayouts
	}
	out := make([]LayoutEntry, 0, len(items))
	seen := make(map[string]struct{}, len(items))
	for _, item := range items {
		obj, err := decodeStrictObject(item)
		if err != nil || len(obj) != 2 {
			return nil, ErrMalformedLayout
		}
		projectRaw, okProject := obj["project"]
		widthRaw, okWidth := obj["width"]
		if !okProject || !okWidth {
			return nil, ErrMalformedLayout
		}
		project, err := decodeStrictString(projectRaw)
		if err != nil {
			return nil, ErrMalformedLayout
		}
		project, ok := NormalizeProjectKey(project)
		if !ok {
			return nil, ErrMalformedLayout
		}
		width, err := decodeStrictString(widthRaw)
		if err != nil || !IsProjectWidth(width) {
			return nil, ErrMalformedLayout
		}
		if _, dup := seen[project]; dup {
			return nil, ErrMalformedLayout
		}
		seen[project] = struct{}{}
		out = append(out, LayoutEntry{Project: project, Width: ProjectWidth(width)})
	}
	return out, nil
}

// MergeSavedLayout is the exact port of src/lib/cockpitLayout.ts
// mergeSavedLayout: submitted order first, absent entries anchored after the
// nearest preceding submitted identity, an absent head blocking those behind
// it, and unanchored absent entries trailing at the end.
func MergeSavedLayout(prior []LayoutEntry, submitted []LayoutEntry) []LayoutEntry {
	if prior == nil {
		return submitted
	}
	submittedSet := make(map[string]struct{}, len(submitted))
	for _, e := range submitted {
		submittedSet[e.Project] = struct{}{}
	}
	anchors := make(map[string]string)
	absent := make([]LayoutEntry, 0, len(prior))
	lastSubmittedSeen := ""
	haveLast := false
	for _, entry := range prior {
		if _, ok := submittedSet[entry.Project]; ok {
			lastSubmittedSeen = entry.Project
			haveLast = true
		} else {
			absent = append(absent, entry)
			if haveLast {
				anchors[entry.Project] = lastSubmittedSeen
			}
		}
	}
	emitted := make(map[string]struct{}, len(submitted))
	out := make([]LayoutEntry, 0, len(prior))
	flushAbsent := func() {
		for len(absent) > 0 {
			head := absent[0]
			anchor, ok := anchors[head.Project]
			if !ok {
				break
			}
			if _, ok := emitted[anchor]; !ok {
				break
			}
			emitted[head.Project] = struct{}{}
			out = append(out, head)
			absent = absent[1:]
		}
	}
	for _, entry := range submitted {
		out = append(out, entry)
		emitted[entry.Project] = struct{}{}
		flushAbsent()
	}
	out = append(out, absent...)
	return out
}
