// Package agentsettings implements the agent-settings, OpenCode connection and
// builder-alias configuration surface natively in Go, without the Python or
// Node helper bridges.
package agentsettings

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"net"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	// SettingsCap bounds agent-settings.json.
	SettingsCap = 128 * 1024
	// SourceCap bounds opencode.json/opencode.jsonc.
	SourceCap = 1024 * 1024
	// MaxModelIDBytes mirrors the 256-byte model-id cap.
	MaxModelIDBytes = 256
)

var (
	connectionRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`)
	effortRE     = regexp.MustCompile(`^[A-Za-z0-9._-]{1,64}$`)
	revisionRE   = regexp.MustCompile(`^[0-9a-f]{32}$`)
	sha256RE     = regexp.MustCompile(`^[0-9a-f]{64}$`)
	jaxEnvRE     = regexp.MustCompile(`^JAX_PROVIDER_[A-Z0-9_]+_API_KEY$`)
)

var connectionAdapters = map[string]bool{
	"xai":               true,
	"openrouter":        true,
	"openai-compatible": true,
}

var adapterNPM = map[string]string{
	"xai":               "@ai-sdk/xai",
	"openrouter":        "@openrouter/ai-sdk-provider",
	"openai-compatible": "@ai-sdk/openai-compatible",
}

var supportedNPM = map[string]bool{
	"@ai-sdk/xai":                 true,
	"@openrouter/ai-sdk-provider": true,
	"@ai-sdk/openai-compatible":   true,
	"@ai-sdk/openai":              true,
	"@ai-sdk/anthropic":           true,
}

var nativeEnv = map[string]bool{
	"OPENAI_API_KEY": true, "ANTHROPIC_API_KEY": true, "OPENROUTER_API_KEY": true,
	"XAI_API_KEY": true, "DEEPSEEK_API_KEY": true, "GOOGLE_GENERATIVE_AI_API_KEY": true,
	"GEMINI_API_KEY": true, "GROQ_API_KEY": true, "MISTRAL_API_KEY": true,
	"TOGETHER_API_KEY": true, "CEREBRAS_API_KEY": true, "COHERE_API_KEY": true,
	"FIREWORKS_API_KEY": true, "PERPLEXITY_API_KEY": true,
}

var reviewerEfforts = map[string]map[string]bool{
	"claude": {"low": true, "medium": true, "high": true, "xhigh": true, "max": true},
	"codex":  {"minimal": true, "low": true, "medium": true, "high": true, "xhigh": true},
	"agy":    {"low": true, "medium": true, "high": true, "xhigh": true},
}

var validReviewerRuntimes = map[string]bool{"claude": true, "codex": true, "agy": true}

var reviewerPreference = map[string][]string{
	"claude": {"codex", "agy", "claude"},
	"codex":  {"claude", "agy", "codex"},
	"agy":    {"codex", "claude", "agy"},
}

var percentileKeys = map[string]bool{"p50": true, "p75": true, "p90": true, "p99": true}

var quantizationSet = map[string]bool{
	"int4": true, "int8": true, "fp4": true, "mxfp4": true, "nvfp4": true, "fp6": true,
	"fp8": true, "mxfp8": true, "fp16": true, "bf16": true, "fp32": true, "unknown": true,
}

var routingKeys = map[string]bool{
	"sort": true, "allow_fallbacks": true, "preferred_min_throughput": true,
	"preferred_max_latency": true, "max_price": true, "only": true, "ignore": true,
	"quantizations": true,
}

// ProfileName selects a builder profile.
type ProfileName string

const (
	ProfileDefault  ProfileName = "default"
	ProfileFallback ProfileName = "fallback"
)

// CredentialRef is either the native provider credential or a named env var.
type CredentialRef struct {
	Kind string `json:"kind"`
	Env  string `json:"env,omitempty"`
}

// Percentile is one routing latency/throughput percentile map.
type Percentile map[string]float64

// PriceCeiling caps prompt/completion price.
type PriceCeiling struct {
	Prompt     *float64 `json:"prompt,omitempty"`
	Completion *float64 `json:"completion,omitempty"`
}

// Routing is the OpenRouter provider routing object.
type Routing struct {
	Sort                   string        `json:"sort"`
	AllowFallbacks         bool          `json:"allow_fallbacks"`
	PreferredMinThroughput Percentile    `json:"preferred_min_throughput,omitempty"`
	PreferredMaxLatency    Percentile    `json:"preferred_max_latency,omitempty"`
	MaxPrice               *PriceCeiling `json:"max_price,omitempty"`
	Only                   []string      `json:"only,omitempty"`
	Ignore                 []string      `json:"ignore,omitempty"`
	Quantizations          []string      `json:"quantizations,omitempty"`
}

// ReviewerSpec is one reviewer row.
type ReviewerSpec struct {
	Model  string `json:"model"`
	Effort string `json:"effort"`
}

// Reviewers carries the three runtime reviewer rows.
type Reviewers struct {
	Claude ReviewerSpec `json:"claude"`
	Codex  ReviewerSpec `json:"codex"`
	Agy    ReviewerSpec `json:"agy"`
}

// ReviewerRouting maps each tech lead to its configured cold reviewer runtime.
type ReviewerRouting struct {
	Claude string `json:"claude"`
	Codex  string `json:"codex"`
	Agy    string `json:"agy"`
}

// BuilderProfile is one builder alias profile.
type BuilderProfile struct {
	Connection string        `json:"connection"`
	Model      string        `json:"model"`
	Effort     *string       `json:"effort"`
	Credential CredentialRef `json:"credential"`
	Routing    *Routing      `json:"routing"`
}

// Builders carries both builder profiles.
type Builders struct {
	Default  BuilderProfile `json:"default"`
	Fallback BuilderProfile `json:"fallback"`
}

// SourceRevisions carries the published native source digests.
type SourceRevisions struct {
	OpenCodeJSON  string `json:"opencode.json"`
	OpenCodeJSONC string `json:"opencode.jsonc"`
}

// AgentSettings is the persisted settings document.
type AgentSettings struct {
	SchemaVersion   int             `json:"schema_version"`
	Revision        string          `json:"revision"`
	Reviewers       Reviewers       `json:"reviewers"`
	ReviewerRouting ReviewerRouting `json:"reviewer_routing"`
	Builders        *Builders       `json:"builders"`
	SourceRevisions SourceRevisions `json:"source_revisions"`
}

// SettingsDraft is the editable portion.
type SettingsDraft struct {
	Reviewers       Reviewers       `json:"reviewers"`
	ReviewerRouting ReviewerRouting `json:"reviewer_routing"`
	Builders        Builders        `json:"builders"`
}

// EditorRevision is the optimistic concurrency token.
type EditorRevision struct {
	Settings string          `json:"settings"`
	Sources  SourceRevisions `json:"sources"`
}

// ModelChoice is the sanitized model row served by the API.
type ModelChoice struct {
	ID             string   `json:"id"`
	Label          string   `json:"label"`
	Origin         string   `json:"origin"`
	Efforts        []string `json:"efforts"`
	NoEffort       bool     `json:"no_effort"`
	Compatible     bool     `json:"compatible"`
	Reason         *string  `json:"reason"`
	Context        *int64   `json:"context"`
	EffortTemplate *string  `json:"effort_template"`
}

// ConnectionChoice is the sanitized connection row served by the API.
type ConnectionChoice struct {
	ID         string         `json:"id"`
	Label      string         `json:"label"`
	Adapter    *string        `json:"adapter"`
	BaseURL    *string        `json:"base_url"`
	Auth       string         `json:"auth"`
	Health     string         `json:"health"`
	Credential *CredentialRef `json:"credential"`
	Editable   bool           `json:"editable"`
	Reason     *string        `json:"reason"`
	UsedBy     []ProfileName  `json:"used_by"`
	Models     []ModelChoice  `json:"models"`
	Pending    bool           `json:"pending,omitempty"`
}

// ModelInputKeys is the closed model-input key allowlist.
var ModelInputKeys = []string{"id", "label", "context", "limit", "reasoning", "tool_call", "effort_template", "efforts"}

// EffortTemplates is the closed effort-template enum.
var EffortTemplates = []string{"none", "reasoning", "reasoning_effort"}

// BootstrapDraft is the factory reviewer draft; builders start empty.
func BootstrapDraft() SettingsDraft {
	return SettingsDraft{
		Reviewers: Reviewers{
			Claude: ReviewerSpec{Model: "sonnet", Effort: "xhigh"},
			Codex:  ReviewerSpec{Model: "gpt-5.6-luna", Effort: "xhigh"},
			Agy:    ReviewerSpec{Model: "gemini-4-neon", Effort: "high"},
		},
		ReviewerRouting: ReviewerRouting{Claude: "codex", Codex: "claude", Agy: "codex"},
		Builders: Builders{
			Default:  BuilderProfile{Credential: CredentialRef{Kind: "native"}},
			Fallback: BuilderProfile{Credential: CredentialRef{Kind: "native"}},
		},
	}
}

// DefaultReviewerRouting picks the first enabled runtime in each lead's
// cross-model preference order, falling back to the first preference when none
// is enabled.
func DefaultReviewerRouting(agents core.AgentIntegrations) ReviewerRouting {
	enabled := map[string]bool{"claude": agents.Claude, "codex": agents.Codex, "agy": agents.Agy}
	pick := func(lead string) string {
		order := reviewerPreference[lead]
		for _, runtime := range order {
			if enabled[runtime] {
				return runtime
			}
		}
		return order[0]
	}
	return ReviewerRouting{Claude: pick("claude"), Codex: pick("codex"), Agy: pick("agy")}
}

func malformed() error { return configedit.Refuse("agent-settings-malformed") }

func isObject(value any) (map[string]any, bool) {
	obj, ok := value.(map[string]any)
	return obj, ok
}

func exactKeys(obj map[string]any, keys ...string) bool {
	if len(obj) != len(keys) {
		return false
	}
	for _, key := range keys {
		if _, ok := obj[key]; !ok {
			return false
		}
	}
	return true
}

func hasControlOrSpace(value string) bool {
	for _, r := range value {
		if unicode.IsSpace(r) || unicode.IsControl(r) {
			return true
		}
	}
	return false
}

func requireModel(value any) bool {
	model, ok := value.(string)
	if !ok || model == "" || strings.HasPrefix(model, "-") {
		return false
	}
	return !hasControlOrSpace(model) && len(model) <= MaxModelIDBytes
}

func finiteNumber(value any, positive, nonnegative bool) (float64, bool) {
	var f float64
	switch v := value.(type) {
	case float64:
		f = v
	case int:
		f = float64(v)
	case int64:
		f = float64(v)
	case json.Number:
		parsed, err := v.Float64()
		if err != nil {
			return 0, false
		}
		f = parsed
	default:
		return 0, false
	}
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	if positive && f <= 0 {
		return 0, false
	}
	if nonnegative && f < 0 {
		return 0, false
	}
	return f, true
}

func validatePercentile(value any) bool {
	obj, ok := isObject(value)
	if !ok || len(obj) != 1 {
		return false
	}
	for key, number := range obj {
		if !percentileKeys[key] {
			return false
		}
		if _, ok := finiteNumber(number, true, false); !ok {
			return false
		}
	}
	return true
}

func validatePrice(value any) bool {
	obj, ok := isObject(value)
	if !ok || len(obj) == 0 {
		return false
	}
	for key, number := range obj {
		if key != "prompt" && key != "completion" {
			return false
		}
		if _, ok := finiteNumber(number, false, true); !ok {
			return false
		}
	}
	return true
}

func validateEndpointIDs(value any) (map[string]bool, bool) {
	items, ok := value.([]any)
	if !ok || len(items) == 0 || len(items) > 128 {
		return nil, false
	}
	seen := map[string]bool{}
	for _, item := range items {
		text, ok := item.(string)
		if !ok || text == "" || len(text) > 256 || hasControlOrSpace(text) || seen[text] {
			return nil, false
		}
		seen[text] = true
	}
	return seen, true
}

func validateQuantizations(value any) bool {
	items, ok := value.([]any)
	if !ok || len(items) == 0 {
		return false
	}
	seen := map[string]bool{}
	for _, item := range items {
		text, ok := item.(string)
		if !ok || !quantizationSet[text] || seen[text] {
			return false
		}
		seen[text] = true
	}
	return true
}

// ValidateRouting validates a routing object (nil is allowed).
func ValidateRouting(value any) bool {
	if value == nil {
		return true
	}
	obj, ok := isObject(value)
	if !ok {
		return false
	}
	if _, ok := obj["sort"]; !ok {
		return false
	}
	if _, ok := obj["allow_fallbacks"]; !ok {
		return false
	}
	for key := range obj {
		if !routingKeys[key] {
			return false
		}
	}
	if obj["sort"] != "price" {
		return false
	}
	if _, ok := obj["allow_fallbacks"].(bool); !ok {
		return false
	}
	if value, ok := obj["preferred_min_throughput"]; ok && !validatePercentile(value) {
		return false
	}
	if value, ok := obj["preferred_max_latency"]; ok && !validatePercentile(value) {
		return false
	}
	if value, ok := obj["max_price"]; ok && !validatePrice(value) {
		return false
	}
	if value, ok := obj["quantizations"]; ok && !validateQuantizations(value) {
		return false
	}
	only := map[string]bool{}
	ignore := map[string]bool{}
	if value, ok := obj["only"]; ok {
		parsed, ok := validateEndpointIDs(value)
		if !ok {
			return false
		}
		only = parsed
	}
	if value, ok := obj["ignore"]; ok {
		parsed, ok := validateEndpointIDs(value)
		if !ok {
			return false
		}
		ignore = parsed
	}
	for id := range only {
		if ignore[id] {
			return false
		}
	}
	return true
}

// IsValidCredentialEnvName reports whether a credential env name is allowlisted.
func IsValidCredentialEnvName(env string) bool {
	return nativeEnv[env] || jaxEnvRE.MatchString(env)
}

// ValidateCredential validates a credential reference.
func ValidateCredential(value any) bool {
	obj, ok := isObject(value)
	if !ok {
		return false
	}
	kind, ok := obj["kind"].(string)
	if !ok {
		return false
	}
	if kind == "native" {
		return len(obj) == 1
	}
	if kind != "env" || len(obj) != 2 {
		return false
	}
	env, ok := obj["env"].(string)
	return ok && IsValidCredentialEnvName(env)
}

// ValidCredentialBinding reports whether value is a valid credential ref.
func ValidCredentialBinding(value any) bool { return ValidateCredential(value) }

func validateProfile(value any) bool {
	obj, ok := isObject(value)
	if !ok || !exactKeys(obj, "connection", "model", "effort", "credential", "routing") {
		return false
	}
	connection, ok := obj["connection"].(string)
	if !ok || !connectionRE.MatchString(connection) {
		return false
	}
	if !requireModel(obj["model"]) {
		return false
	}
	effort := obj["effort"]
	if effort != nil {
		text, ok := effort.(string)
		if !ok || !effortRE.MatchString(text) {
			return false
		}
	}
	if !ValidateCredential(obj["credential"]) {
		return false
	}
	return ValidateRouting(obj["routing"])
}

func validateReviewer(value any, runtime string) bool {
	obj, ok := isObject(value)
	if !ok || !exactKeys(obj, "model", "effort") {
		return false
	}
	if !requireModel(obj["model"]) {
		return false
	}
	effort, ok := obj["effort"].(string)
	return ok && reviewerEfforts[runtime][effort]
}

func hasUnpairedSurrogate(raw []byte) bool {
	inString := false
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		if !inString {
			if c == '"' {
				inString = true
			}
			continue
		}
		if c == '"' {
			inString = false
			continue
		}
		if c != '\\' {
			continue
		}
		if i+1 >= len(raw) {
			return false
		}
		if raw[i+1] != 'u' {
			i++
			continue
		}
		if i+6 > len(raw) {
			return false
		}
		code, err := strconv.ParseUint(string(raw[i+2:i+6]), 16, 16)
		if err != nil {
			i++
			continue
		}
		if code >= 0xD800 && code <= 0xDBFF {
			if i+12 <= len(raw) && raw[i+6] == '\\' && raw[i+7] == 'u' {
				low, err := strconv.ParseUint(string(raw[i+8:i+12]), 16, 16)
				if err == nil && low >= 0xDC00 && low <= 0xDFFF {
					i += 11
					continue
				}
			}
			return true
		}
		if code >= 0xDC00 && code <= 0xDFFF {
			return true
		}
		i += 5
	}
	return false
}

// DecodeAgentSettings strictly decodes and validates agent-settings.json.
func DecodeAgentSettings(raw []byte) (*AgentSettings, error) {
	if len(raw) > SettingsCap {
		return nil, configedit.Refuse("agent-settings-too-large")
	}
	if !utf8.Valid(raw) || hasUnpairedSurrogate(raw) {
		return nil, malformed()
	}
	parsed, err := configedit.ParseJSONObject(string(raw), false)
	if err != nil {
		return nil, malformed()
	}
	version, ok := parsed["schema_version"].(int64)
	if !ok || (version != 1 && version != 2) {
		return nil, malformed()
	}
	revision, ok := parsed["revision"].(string)
	if !ok || !revisionRE.MatchString(revision) {
		return nil, malformed()
	}
	sources, ok := parsed["source_revisions"].(map[string]any)
	if !ok || !exactKeys(sources, "opencode.json", "opencode.jsonc") {
		return nil, malformed()
	}
	for _, token := range sources {
		text, ok := token.(string)
		if !ok || (text != "absent" && !sha256RE.MatchString(text)) {
			return nil, malformed()
		}
	}
	reviewers, ok := parsed["reviewers"].(map[string]any)
	if !ok {
		return nil, malformed()
	}
	if version == 1 {
		if !exactKeys(parsed, "schema_version", "revision", "reviewers", "builders", "source_revisions") {
			return nil, malformed()
		}
		if !exactKeys(reviewers, "claude", "codex") ||
			!validateReviewer(reviewers["claude"], "claude") || !validateReviewer(reviewers["codex"], "codex") {
			return nil, malformed()
		}
		builders, ok := parsed["builders"].(map[string]any)
		if !ok || !exactKeys(builders, "default", "fallback") ||
			!validateProfile(builders["default"]) || !validateProfile(builders["fallback"]) {
			return nil, malformed()
		}
		encoded, err := json.Marshal(parsed)
		if err != nil {
			return nil, malformed()
		}
		var settings AgentSettings
		if err := json.Unmarshal(encoded, &settings); err != nil {
			return nil, malformed()
		}
		settings.SchemaVersion = 1
		settings.Reviewers.Agy = ReviewerSpec{Model: "gemini-4-neon", Effort: "high"}
		settings.ReviewerRouting = ReviewerRouting{Claude: "codex", Codex: "claude", Agy: "codex"}
		return &settings, nil
	}
	if !exactKeys(parsed, "schema_version", "revision", "reviewers", "reviewer_routing", "builders", "source_revisions") {
		return nil, malformed()
	}
	if !exactKeys(reviewers, "claude", "codex", "agy") ||
		!validateReviewer(reviewers["claude"], "claude") || !validateReviewer(reviewers["codex"], "codex") ||
		!validateReviewer(reviewers["agy"], "agy") {
		return nil, malformed()
	}
	routing, ok := parsed["reviewer_routing"].(map[string]any)
	if !ok || !exactKeys(routing, "claude", "codex", "agy") {
		return nil, malformed()
	}
	for _, lead := range []string{"claude", "codex", "agy"} {
		runtime, ok := routing[lead].(string)
		if !ok || !validReviewerRuntimes[runtime] {
			return nil, malformed()
		}
	}
	if parsed["builders"] != nil {
		builders, ok := parsed["builders"].(map[string]any)
		if !ok || !exactKeys(builders, "default", "fallback") ||
			!validateProfile(builders["default"]) || !validateProfile(builders["fallback"]) {
			return nil, malformed()
		}
	}
	encoded, err := json.Marshal(parsed)
	if err != nil {
		return nil, malformed()
	}
	var settings AgentSettings
	if err := json.Unmarshal(encoded, &settings); err != nil {
		return nil, malformed()
	}
	return &settings, nil
}

// ParseEditorRevision validates an editor revision body.
func ParseEditorRevision(value any) (*EditorRevision, bool) {
	obj, ok := isObject(value)
	if !ok || !exactKeys(obj, "settings", "sources") {
		return nil, false
	}
	settings, ok := obj["settings"].(string)
	if !ok || (settings != "absent" && !revisionRE.MatchString(settings)) {
		return nil, false
	}
	sources, ok := isObject(obj["sources"])
	if !ok || !exactKeys(sources, "opencode.json", "opencode.jsonc") {
		return nil, false
	}
	a, okA := sources["opencode.json"].(string)
	b, okB := sources["opencode.jsonc"].(string)
	if !okA || !okB {
		return nil, false
	}
	if (a != "absent" && !sha256RE.MatchString(a)) || (b != "absent" && !sha256RE.MatchString(b)) {
		return nil, false
	}
	return &EditorRevision{Settings: settings, Sources: SourceRevisions{OpenCodeJSON: a, OpenCodeJSONC: b}}, true
}

// ValidConnectionID reports whether a connection id matches the wire grammar.
func ValidConnectionID(id string) bool { return connectionRE.MatchString(id) }

// BlockedHost reports whether a URL host is a local/private/metadata target.
func BlockedHost(host string) bool {
	name := strings.ToLower(strings.TrimSuffix(host, "."))
	if name == "" || name == "localhost" || strings.HasSuffix(name, ".localhost") || name == "metadata.google.internal" {
		return true
	}
	ip := net.ParseIP(name)
	if ip == nil {
		return false
	}
	if ip.IsPrivate() || ip.IsLoopback() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() ||
		ip.IsMulticast() || ip.IsUnspecified() || !ip.IsGlobalUnicast() {
		return true
	}
	reserved := []string{
		"0.0.0.0/8", "100.64.0.0/10", "192.0.0.0/24", "192.0.2.0/24", "198.18.0.0/15",
		"198.51.100.0/24", "203.0.113.0/24", "240.0.0.0/4", "255.255.255.255/32",
		"2001:db8::/32", "64:ff9b::/96",
	}
	for _, cidr := range reserved {
		_, network, err := net.ParseCIDR(cidr)
		if err == nil && network.Contains(ip) {
			return true
		}
	}
	return false
}

func numericLabel(label string) bool {
	if label == "" {
		return false
	}
	if strings.HasPrefix(label, "0x") || strings.HasPrefix(label, "0X") {
		if len(label) == 2 {
			return false
		}
		for _, r := range label[2:] {
			if !isHexDigit(r) {
				return false
			}
		}
		return true
	}
	for _, r := range label {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func isHexDigit(r rune) bool {
	return (r >= '0' && r <= '9') || (r >= 'a' && r <= 'f') || (r >= 'A' && r <= 'F')
}

// ambiguousNumericHost rejects legacy numeric IPv4 spellings that URL parsers
// or resolvers can normalize into loopback/private addresses. A four-octet
// canonical decimal address is accepted here and then checked by BlockedHost.
func ambiguousNumericHost(host string) bool {
	labels := strings.Split(host, ".")
	for _, label := range labels {
		if !numericLabel(label) {
			return false
		}
	}
	if len(labels) != 4 {
		return true
	}
	for _, label := range labels {
		if len(label) > 3 || (len(label) > 1 && label[0] == '0') {
			return true
		}
		value, err := strconv.Atoi(label)
		if err != nil || value > 255 {
			return true
		}
	}
	ip := net.ParseIP(host)
	return ip == nil || ip.To4() == nil
}

// ValidateBaseURL enforces the https/SSRF URL contract.
func ValidateBaseURL(raw string) bool {
	if raw == "" {
		return false
	}
	for _, r := range raw {
		if r < 0x20 {
			return false
		}
	}
	parsed, err := url.Parse(raw)
	if err != nil || parsed.Scheme != "https" {
		return false
	}
	if parsed.User != nil || parsed.RawQuery != "" || parsed.Fragment != "" {
		return false
	}
	host := parsed.Hostname()
	if ambiguousNumericHost(host) {
		return false
	}
	return !BlockedHost(host)
}

// ParseProviderConnection parses the shared provider-connection shape.
func ParseProviderConnection(value any) (*ConnectionDraft, bool) {
	obj, ok := isObject(value)
	if !ok {
		return nil, false
	}
	for key := range obj {
		if key != "id" && key != "adapter" && key != "label" && key != "base_url" {
			return nil, false
		}
	}
	id, ok := obj["id"].(string)
	if !ok || !connectionRE.MatchString(id) {
		return nil, false
	}
	adapter, ok := obj["adapter"].(string)
	if !ok || !connectionAdapters[adapter] {
		return nil, false
	}
	draft := &ConnectionDraft{ID: id, Adapter: adapter}
	if value, exists := obj["label"]; exists {
		label, ok := value.(string)
		if !ok {
			return nil, false
		}
		draft.Label = &label
	}
	if value, exists := obj["base_url"]; exists && value != nil {
		raw, ok := value.(string)
		if !ok || !ValidateBaseURL(raw) {
			return nil, false
		}
		draft.BaseURL = &raw
	}
	return draft, true
}

// ConnectionDraft is a validated provider connection.
type ConnectionDraft struct {
	ID      string
	Adapter string
	Label   *string
	BaseURL *string
}

// ValidateModelInput validates the closed model-input object.
func ValidateModelInput(value any) bool {
	obj, ok := isObject(value)
	if !ok {
		return false
	}
	allowed := map[string]bool{}
	for _, key := range ModelInputKeys {
		allowed[key] = true
	}
	for key := range obj {
		if !allowed[key] {
			return false
		}
	}
	id, ok := obj["id"].(string)
	if !ok || !validModelID(id) {
		return false
	}
	if label, exists := obj["label"]; exists {
		text, ok := label.(string)
		if !ok || len(text) > MaxModelIDBytes {
			return false
		}
	}
	context, hasContext := obj["context"]
	limit, hasLimit := obj["limit"]
	if hasContext {
		n, ok := finiteNumber(context, true, false)
		if !ok || n != math.Trunc(n) {
			return false
		}
	}
	if hasContext && hasLimit {
		return false
	}
	var limitObj map[string]any
	if hasLimit {
		limitObj, ok = isObject(limit)
		if !ok {
			return false
		}
		for key, value := range limitObj {
			if key != "context" && key != "output" {
				return false
			}
			n, ok := finiteNumber(value, true, false)
			if !ok || n != math.Trunc(n) {
				return false
			}
		}
	}
	for _, key := range []string{"reasoning", "tool_call"} {
		if value, exists := obj[key]; exists {
			if _, ok := value.(bool); !ok {
				return false
			}
		}
	}
	template, hasTemplate := obj["effort_template"]
	var templateText string
	if hasTemplate {
		text, ok := template.(string)
		if !ok {
			return false
		}
		templateText = text
		valid := false
		for _, candidate := range EffortTemplates {
			if candidate == text {
				valid = true
			}
		}
		if !valid {
			return false
		}
	}
	var efforts []any
	if value, exists := obj["efforts"]; exists {
		efforts, ok = value.([]any)
		if !ok {
			return false
		}
		seen := map[string]bool{}
		for _, item := range efforts {
			text, ok := item.(string)
			if !ok || !effortRE.MatchString(text) || seen[text] {
				return false
			}
			seen[text] = true
		}
	}
	if reasoning, ok := obj["reasoning"].(bool); ok && !reasoning {
		if hasTemplate && templateText != "none" {
			return false
		}
		if len(efforts) > 0 {
			return false
		}
	}
	if hasTemplate {
		reasoning, or := obj["reasoning"].(bool)
		toolCall, ot := obj["tool_call"].(bool)
		if !or || !ot {
			return false
		}
		if len(limitObj) == 0 {
			return false
		}
		if _, ok := finiteNumber(limitObj["context"], true, false); !ok {
			return false
		}
		if _, ok := finiteNumber(limitObj["output"], true, false); !ok {
			return false
		}
		if !toolCall {
			return false
		}
		if templateText == "none" {
			if reasoning || len(efforts) > 0 {
				return false
			}
		} else if !reasoning || len(efforts) == 0 {
			return false
		}
	}
	return true
}

func validModelID(id string) bool {
	if id == "" || strings.HasPrefix(id, "jaxflow-builder-") {
		return false
	}
	if len(id) > MaxModelIDBytes || strings.ContainsAny(id, "\r\n\x00") {
		return false
	}
	return true
}

// ValidModelIDForRemoval validates a model id accepted by remove-model.
func ValidModelIDForRemoval(id string) bool {
	return id != "" && !strings.HasPrefix(id, "jaxflow-builder-") && !strings.ContainsAny(id, "\r\n\x00")
}

// MarshalSettingsEnvelope serializes one settings document compactly.
func MarshalSettingsEnvelope(settings *AgentSettings) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(settings); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// ParseReviewersDraft validates a draft body against the v2 schema.
func ParseReviewersDraft(reviewers, routing, builders any, includeBuilders bool) (*SettingsDraft, bool) {
	var builderValue any
	if includeBuilders {
		builderValue = builders
	}
	fake := map[string]any{
		"schema_version":   int64(2),
		"revision":         strings.Repeat("0", 32),
		"reviewers":        reviewers,
		"reviewer_routing": routing,
		"builders":         builderValue,
		"source_revisions": map[string]any{
			"opencode.json": "absent", "opencode.jsonc": "absent",
		},
	}
	encoded, err := json.Marshal(fake)
	if err != nil {
		return nil, false
	}
	settings, err := DecodeAgentSettings(encoded)
	if err != nil {
		return nil, false
	}
	draft := &SettingsDraft{Reviewers: settings.Reviewers, ReviewerRouting: settings.ReviewerRouting}
	if includeBuilders {
		if settings.Builders == nil {
			return nil, false
		}
		draft.Builders = *settings.Builders
	}
	return draft, true
}

// NumericInt converts a validated integral JSON number to int64.
func NumericInt(value any) (int64, bool) {
	f, ok := finiteNumber(value, false, false)
	if !ok || f != math.Trunc(f) {
		return 0, false
	}
	return int64(f), true
}

// ParseUUID validates the lowercase UUID wire shape.
var uuidRE = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

// ValidUUID reports whether raw is a canonical lowercase UUID.
func ValidUUID(raw string) bool { return uuidRE.MatchString(raw) }

// CredentialEnvStatus resolves a credential env value without exposing it.
func CredentialEnvStatus(paths Paths, name string, lookupEnv func(string) (string, bool)) (string, error) {
	if !IsValidCredentialEnvName(name) {
		return "", configedit.Refuse("invalid-env-name")
	}
	if lookupEnv != nil {
		if value, ok := lookupEnv(name); ok && value != "" {
			return "configured", nil
		}
	}
	if value, err := envFileValue(paths.Env, name); err != nil {
		return "", err
	} else if value != "" {
		return "configured", nil
	}
	return "missing", nil
}

// Errors used to classify intent failures.
var ErrUnsupportedModelInput = errors.New("unsupported-model-input")
