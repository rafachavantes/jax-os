package core

import (
	"crypto/sha256"
	"encoding/hex"
	"regexp"
	"strings"
)

type AppKey string

const (
	AppClaude   AppKey = "claude"
	AppCodex    AppKey = "codex"
	AppOpencode AppKey = "opencode"
	AppAgy      AppKey = "agy"
)

var AppKeys = []string{string(AppClaude), string(AppCodex), string(AppOpencode), string(AppAgy)}
var RuleSlots = []string{"global", string(AppClaude), string(AppCodex), string(AppOpencode), string(AppAgy)}

const AbsentHash = "absent"

type RuleStatus string

const (
	RuleSynced  RuleStatus = "synced"
	RuleDrifted RuleStatus = "drifted"
	RuleMissing RuleStatus = "missing"
)

type RuleDocs struct {
	Global   string
	Claude   string
	Codex    string
	Opencode string
	Agy      string
}

type RuleSourceRevisions map[string]string

var trailingNewlinesRe = regexp.MustCompile(`(?:\r?\n)+$`)

// Norm strips all trailing newlines (LF or CRLF), then appends exactly one LF.
func Norm(t string) string {
	return trailingNewlinesRe.ReplaceAllString(t, "") + "\n"
}

// Compose is exception-first with a "\n\n" joint; "" is the no-exception
// sentinel and composes to the canonical alone.
func Compose(exception, canonical string) string {
	if exception == "" {
		return Norm(canonical)
	}
	return Norm(exception) + "\n\n" + Norm(canonical)
}

// ComputeStatus compares the raw disk content (nil = absent) against the
// already-composed expected text.
func ComputeStatus(diskRaw *string, expected string) RuleStatus {
	if diskRaw == nil {
		return RuleMissing
	}
	if Norm(*diskRaw) == expected {
		return RuleSynced
	}
	return RuleDrifted
}

func SHA256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func IsHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, r := range strings.ToLower(s) {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return false
		}
	}
	return true
}
