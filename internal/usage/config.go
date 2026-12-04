package usage

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf16"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/db"
)

// NativeRoots is the validated set of harness transcript locations.
type NativeRoots struct {
	Claude           string
	Codex            string
	OpenCodeDataRoot string
	OpenCodeDB       string
	Agy              string
	AgySummariesDB   string
}

type StartupConfig struct {
	Roots    NativeRoots
	Warnings []string
}

func defaultNativeRoots(userHome, xdgDataHome string) NativeRoots {
	dataRoot := xdgDataHome
	if dataRoot == "" {
		dataRoot = filepath.Join(userHome, ".local", "share")
	}
	return NativeRoots{
		Claude:           filepath.Join(userHome, ".claude", "projects"),
		Codex:            filepath.Join(userHome, ".codex", "sessions"),
		OpenCodeDataRoot: filepath.Join(dataRoot, "opencode"),
		OpenCodeDB:       filepath.Join(dataRoot, "opencode", "opencode.db"),
		Agy:              filepath.Join(userHome, ".gemini", "antigravity-cli", "brain"),
		AgySummariesDB:   filepath.Join(userHome, ".gemini", "antigravity-cli", "conversation_summaries.db"),
	}
}

func invalidNativeRoots(jaxosHome string) NativeRoots {
	root := filepath.Join(jaxosHome, "native-invalid")
	opencode := filepath.Join(root, "opencode")
	return NativeRoots{
		Claude:           filepath.Join(root, "claude"),
		Codex:            filepath.Join(root, "codex"),
		OpenCodeDataRoot: opencode,
		OpenCodeDB:       filepath.Join(opencode, "opencode.db"),
		Agy:              filepath.Join(root, "agy"),
		AgySummariesDB:   filepath.Join(root, "agy-summaries.db"),
	}
}

func insideRoot(realRoot, real string) bool {
	return real == realRoot || strings.HasPrefix(real, realRoot+string(filepath.Separator))
}

func invalidStartupConfig(jaxosHome string) StartupConfig {
	return StartupConfig{Roots: invalidNativeRoots(jaxosHome), Warnings: []string{"config-invalid"}}
}

// LoadNativeRoots reads and validates $JAXOS_HOME/native-roots.json. Absence
// selects the normal roots; any present-but-unusable override fails closed to
// owned invalid fixture paths.
func LoadNativeRoots(jaxosHome, userHome, xdgDataHome string) StartupConfig {
	raw, err := os.ReadFile(filepath.Join(jaxosHome, "native-roots.json"))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return StartupConfig{Roots: defaultNativeRoots(userHome, xdgDataHome)}
		}
		return invalidStartupConfig(jaxosHome)
	}
	var parsed map[string]any
	if json.Unmarshal(raw, &parsed) != nil {
		return invalidStartupConfig(jaxosHome)
	}
	required := []string{"claude", "codex", "opencode"}
	values := map[string]string{}
	for _, key := range required {
		value, ok := parsed[key].(string)
		if !ok || value == "" || !filepath.IsAbs(value) {
			return invalidStartupConfig(jaxosHome)
		}
		values[key] = value
	}
	var agyOverride *string
	if rawAgy, present := parsed["agy"]; present {
		value, ok := rawAgy.(string)
		if !ok || value == "" || !filepath.IsAbs(value) {
			return invalidStartupConfig(jaxosHome)
		}
		agyOverride = &value
	}
	boundary, err := filepath.EvalSymlinks(jaxosHome)
	if err != nil {
		return invalidStartupConfig(jaxosHome)
	}
	resolved := map[string]string{}
	for _, key := range required {
		real, err := filepath.EvalSymlinks(values[key])
		if err != nil || !insideRoot(boundary, real) {
			return invalidStartupConfig(jaxosHome)
		}
		resolved[key] = real
	}
	var agy *string
	if agyOverride != nil {
		real, err := filepath.EvalSymlinks(*agyOverride)
		if err != nil || !insideRoot(boundary, real) {
			return invalidStartupConfig(jaxosHome)
		}
		agy = &real
	}
	unconfigured := filepath.Join(jaxosHome, "native-agy-unconfigured")
	roots := NativeRoots{
		Claude:           resolved["claude"],
		Codex:            resolved["codex"],
		OpenCodeDataRoot: resolved["opencode"],
		OpenCodeDB:       filepath.Join(resolved["opencode"], "opencode.db"),
		Agy:              filepath.Join(unconfigured, "agy"),
		AgySummariesDB:   filepath.Join(unconfigured, "conversation_summaries.db"),
	}
	if agy != nil {
		roots.Agy = *agy
		roots.AgySummariesDB = filepath.Join(filepath.Dir(*agy), "conversation_summaries.db")
	}
	return StartupConfig{Roots: roots}
}

func unicodeLength(value string) int { return utf8.RuneCountInString(value) }

func utf16Length(value string) int { return len(utf16.Encode([]rune(value))) }

// ValidID accepts 1..256 Unicode code points.
func ValidID(value any) (string, bool) {
	text, ok := value.(string)
	if !ok || text == "" || unicodeLength(text) > 256 {
		return "", false
	}
	return text, true
}

func validIDOrNull(value any) bool {
	if value == nil {
		return true
	}
	_, ok := ValidID(value)
	return ok
}

// ValidCwd accepts 1..512 UTF-16 code units with no C0/DEL characters.
func ValidCwd(value any) *string {
	text, ok := value.(string)
	if !ok {
		return nil
	}
	length := utf16Length(text)
	if length < 1 || length > 512 {
		return nil
	}
	for _, r := range text {
		if r <= 0x1f || r == 0x7f {
			return nil
		}
	}
	return &text
}

// ParseTimestamp normalizes a millisecond/second number or an ISO/RFC3339
// string to whole Unix seconds, rejecting future and non-positive values.
func ParseTimestamp(value any, nowSec int64) *int64 {
	if text, ok := value.(string); ok {
		parsed, err := time.Parse(time.RFC3339Nano, text)
		if err != nil {
			return nil
		}
		seconds := parsed.Unix()
		if seconds <= 0 || seconds > nowSec {
			return nil
		}
		return &seconds
	}
	var number float64
	switch typed := value.(type) {
	case float64:
		number = typed
	case int64:
		number = float64(typed)
	default:
		return nil
	}
	milliseconds := number
	if number < 1e11 {
		milliseconds = number * 1000
	}
	if math.IsNaN(milliseconds) || math.IsInf(milliseconds, 0) || milliseconds <= 0 {
		return nil
	}
	seconds := int64(math.Floor(milliseconds / 1000))
	if seconds <= 0 || seconds > nowSec {
		return nil
	}
	return &seconds
}

func obj(value any) (map[string]any, bool) {
	out, ok := value.(map[string]any)
	return out, ok
}

func jsonCount(value any) *int64 {
	var number float64
	switch typed := value.(type) {
	case float64:
		number = typed
	case int64:
		number = float64(typed)
	default:
		return nil
	}
	if math.IsNaN(number) || math.IsInf(number, 0) {
		return nil
	}
	if number < 0 || number > float64(db.MaxSafeInt) || math.Trunc(number) != number {
		return nil
	}
	result := int64(number)
	return &result
}

func jsonString(value any) *string {
	text, ok := value.(string)
	if !ok {
		return nil
	}
	return &text
}

func modelFrom(a, b any) (*string, bool) {
	left := jsonString(a)
	right := jsonString(b)
	if left != nil && *left == "" {
		left = nil
	}
	if right != nil && *right == "" {
		right = nil
	}
	if left != nil && right != nil && *left != *right {
		return nil, true
	}
	if left != nil {
		return left, false
	}
	return right, false
}

func safeAdd(a, b int64) (int64, bool) {
	if a < 0 || b < 0 || a > db.MaxSafeInt-b {
		return 0, false
	}
	return a + b, true
}
