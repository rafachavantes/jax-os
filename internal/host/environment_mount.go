package host

import (
	"errors"
	"math"
	"regexp"
	"strings"
)

type MountInfo struct {
	MountID    string
	ParentID   string
	MajorMinor string
	Root       string
	MountPoint string
	FSType     string
}

var octalEscapeRe = regexp.MustCompile(`\\([0-7]{3})`)

// DecodeMountField decodes the documented octal escapes.
func DecodeMountField(value string) string {
	return octalEscapeRe.ReplaceAllStringFunc(value, func(match string) string {
		octal, err := parseOctal(match[1:])
		if err != nil {
			return match
		}
		return string(rune(octal))
	})
}

func parseOctal(value string) (int, error) {
	result := 0
	for _, r := range value {
		if r < '0' || r > '7' {
			return 0, errors.New("invalid octal")
		}
		result = result*8 + int(r-'0')
	}
	return result, nil
}

// ParseMountInfo parses mountinfo text.
func ParseMountInfo(text string) []MountInfo {
	out := make([]MountInfo, 0)
	for _, line := range splitAdjustedLines(text) {
		if strings.TrimSpace(line) == "" {
			continue
		}
		split := strings.Index(line, " - ")
		if split < 0 {
			continue
		}
		left := strings.Fields(line[:split])
		right := strings.Fields(line[split+3:])
		if len(left) < 6 || len(right) < 1 {
			continue
		}
		out = append(out, MountInfo{
			MountID: left[0], ParentID: left[1], MajorMinor: left[2],
			Root: DecodeMountField(left[3]), MountPoint: DecodeMountField(left[4]), FSType: right[0],
		})
	}
	return out
}

func normalizedMountPoint(mountPoint string) string {
	if mountPoint == "/" {
		return "/"
	}
	return strings.TrimRight(mountPoint, "/")
}

// SelectMount picks the longest matching prefix; later rows win ties.
func SelectMount(mounts []MountInfo, path string) *MountInfo {
	var best *MountInfo
	bestLen := -1
	for i := range mounts {
		mount := mounts[i]
		mp := normalizedMountPoint(mount.MountPoint)
		matches := path == mp || strings.HasPrefix(path, mp+"/") || (mp == "/" && strings.HasPrefix(path, "/"))
		if !matches {
			continue
		}
		if len(mp) >= bestLen {
			best = &mount
			bestLen = len(mp)
		}
	}
	return best
}

// StatfsFacts is the injected statfs projection.
type StatfsFacts struct {
	Bsize  int64
	Blocks int64
	Bfree  int64
	Bavail int64
}

// TmpCapacity is the resources section /tmp record.
type TmpCapacity struct {
	Path        string  `json:"path"`
	MountPath   string  `json:"mountPath"`
	FSType      string  `json:"fsType"`
	Tmpfs       bool    `json:"tmpfs"`
	SharedRoot  bool    `json:"sharedRoot"`
	UsedGB      float64 `json:"usedGb"`
	TotalGB     float64 `json:"totalGb"`
	AvailableGB float64 `json:"availableGb"`
}

// CapacityFromStatfs applies the same consistency checks as
// src/server/collectors/environment.ts:120-137.
func CapacityFromStatfs(facts StatfsFacts) (used, total, available float64, ok bool) {
	if facts.Bsize <= 0 || facts.Blocks <= 0 {
		return 0, 0, 0, false
	}
	if facts.Bavail < 0 || facts.Bfree < 0 || facts.Bavail > facts.Bfree || facts.Bfree > facts.Blocks {
		return 0, 0, 0, false
	}
	totalBytes := float64(facts.Blocks) * float64(facts.Bsize)
	usedBytes := float64(facts.Blocks-facts.Bfree) * float64(facts.Bsize)
	availableBytes := float64(facts.Bavail) * float64(facts.Bsize)
	if !isFinite(totalBytes) || !isFinite(usedBytes) || !isFinite(availableBytes) || totalBytes <= 0 {
		return 0, 0, 0, false
	}
	return usedBytes / 1e9, totalBytes / 1e9, availableBytes / 1e9, true
}

func isFinite(value float64) bool { return !math.IsNaN(value) && !math.IsInf(value, 0) }

// ResourcesSection is the /api/environment?section=resources payload.
type ResourcesSection struct {
	ObservedAt string       `json:"observedAt"`
	LastGoodAt *string      `json:"lastGoodAt"`
	State      string       `json:"state"`
	Stale      bool         `json:"stale"`
	Tmp        *TmpCapacity `json:"tmp"`
	Warning    *string      `json:"warning"`
}

// OwnDBSnapshot is the injected own-DB fact set.
