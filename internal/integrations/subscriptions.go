package integrations

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// RateWindow is one quota window; resetsAt is null when unknown.
type RateWindow struct {
	UsedPercent int     `json:"usedPercent"`
	ResetsAt    *string `json:"resetsAt"`
}

type ModelUsage struct {
	Name   string     `json:"name"`
	Weekly RateWindow `json:"weekly"`
}

// ProviderUsage mirrors the experiment's per-provider payload.
type ProviderUsage struct {
	Provider string       `json:"provider"`
	Plan     *string      `json:"plan"`
	FiveHour *RateWindow  `json:"fiveHour"`
	Weekly   *RateWindow  `json:"weekly"`
	Monthly  *RateWindow  `json:"monthly,omitempty"`
	Models   []ModelUsage `json:"models"`
}

type ProviderResult struct {
	OK    bool           `json:"ok"`
	Data  *ProviderUsage `json:"data,omitempty"`
	Stale bool           `json:"stale,omitempty"`
	Error string         `json:"error,omitempty"`
}

type SubscriptionsPayload struct {
	Anthropic ProviderResult `json:"anthropic"`
	Codex     ProviderResult `json:"codex"`
	Opencode  ProviderResult `json:"opencode"`
	Gemini    ProviderResult `json:"gemini"`
}

var (
	errSubsMissingCredentials = errors.New("missing-credentials")
	errSubsExpired            = errors.New("expired")
	errSubsRateLimited        = errors.New("rate-limited")
)

// SubscriptionCollector polls the four experimental quota endpoints. Tokens
// never leave this type: errors and payloads carry percentages only.
type SubscriptionCollector struct {
	HTTPClient    *http.Client
	UserHome      string
	OpenCodeGoKey func() string
	Now           func() time.Time
	AnthropicURL  string
	CodexURL      string
	OpenCodeURL   string
	GeminiBaseURL string

	mu           sync.Mutex
	lastGood     map[string]ProviderUsage
	backoffUntil map[string]time.Time
}

func NewSubscriptionCollector(client *http.Client, userHome string, openCodeGoKey func() string, now func() time.Time) *SubscriptionCollector {
	if client == nil {
		client = &http.Client{Timeout: 10 * time.Second}
	}
	if openCodeGoKey == nil {
		openCodeGoKey = func() string { return "" }
	}
	if now == nil {
		now = time.Now
	}
	return &SubscriptionCollector{
		HTTPClient:    client,
		UserHome:      userHome,
		OpenCodeGoKey: openCodeGoKey,
		Now:           now,
		AnthropicURL:  "https://api.anthropic.com/api/oauth/usage",
		CodexURL:      "https://chatgpt.com/backend-api/wham/usage",
		OpenCodeURL:   "https://opencode.ai/zen/go/v1/usage",
		GeminiBaseURL: "https://daily-cloudcode-pa.googleapis.com",
		lastGood:      make(map[string]ProviderUsage),
		backoffUntil:  make(map[string]time.Time),
	}
}

// Collect runs the enabled slots concurrently; a disabled slot performs zero
// credential reads and zero network calls.
func (c *SubscriptionCollector) Collect(ctx context.Context, enabled core.SubscriptionIntegrations) SubscriptionsPayload {
	var payload SubscriptionsPayload
	var wg sync.WaitGroup
	run := func(dst *ProviderResult, on bool, name string, fn func(context.Context) (ProviderUsage, error)) {
		defer wg.Done()
		if !on {
			*dst = ProviderResult{OK: false, Error: "disabled"}
			return
		}
		*dst = c.guarded(ctx, name, fn)
	}
	wg.Add(4)
	go run(&payload.Anthropic, enabled.Claude, "anthropic", c.fetchAnthropic)
	go run(&payload.Codex, enabled.Codex, "codex", c.fetchCodex)
	go run(&payload.Opencode, enabled.OpencodeGo, "opencode", c.fetchOpenCodeGo)
	go run(&payload.Gemini, enabled.Agy, "gemini", c.fetchGemini)
	wg.Wait()
	return payload
}

func staleResult(usage ProviderUsage) ProviderResult {
	return ProviderResult{OK: true, Data: &usage, Stale: true}
}

func (c *SubscriptionCollector) guarded(ctx context.Context, name string, fn func(context.Context) (ProviderUsage, error)) ProviderResult {
	c.mu.Lock()
	until := c.backoffUntil[name]
	last, hasLast := c.lastGood[name]
	c.mu.Unlock()
	if c.Now().Before(until) {
		if hasLast {
			return staleResult(last)
		}
		return ProviderResult{OK: false, Error: "rate-limited"}
	}
	data, err := fn(ctx)
	if err != nil {
		if errors.Is(err, errSubsRateLimited) {
			c.mu.Lock()
			last, hasLast = c.lastGood[name]
			c.mu.Unlock()
			if hasLast {
				return staleResult(last)
			}
		}
		return ProviderResult{OK: false, Error: err.Error()}
	}
	c.mu.Lock()
	c.lastGood[name] = data
	c.mu.Unlock()
	return ProviderResult{OK: true, Data: &data}
}

func (c *SubscriptionCollector) setBackoff(name string, delay time.Duration) {
	c.mu.Lock()
	c.backoffUntil[name] = c.Now().Add(delay)
	c.mu.Unlock()
}

func (c *SubscriptionCollector) inBackoff(name string, now time.Time) bool {
	c.mu.Lock()
	until := c.backoffUntil[name]
	c.mu.Unlock()
	return now.Before(until)
}

func retryAfterDuration(raw string) time.Duration {
	if raw != "" {
		if seconds, err := strconv.ParseFloat(strings.TrimSpace(raw), 64); err == nil &&
			seconds > 0 && !math.IsNaN(seconds) && !math.IsInf(seconds, 0) {
			return time.Duration(seconds * float64(time.Second))
		}
	}
	return 5 * time.Minute
}

func (c *SubscriptionCollector) requestJSON(ctx context.Context, method, url string, headers map[string]string, name string) ([]byte, error) {
	var body io.Reader
	if method == http.MethodPost {
		body = strings.NewReader("{}")
	}
	req, err := http.NewRequestWithContext(ctx, method, url, body)
	if err != nil {
		return nil, err
	}
	for key, value := range headers {
		req.Header.Set(key, value)
	}
	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	switch {
	case resp.StatusCode == http.StatusTooManyRequests:
		c.setBackoff(name, retryAfterDuration(resp.Header.Get("Retry-After")))
		return nil, errSubsRateLimited
	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden:
		return nil, errSubsExpired
	case resp.StatusCode < 200 || resp.StatusCode >= 300:
		return nil, fmt.Errorf("http-%d", resp.StatusCode)
	}
	return io.ReadAll(resp.Body)
}

func decodeUsageJSON(body []byte) (any, error) {
	var v any
	if err := json.Unmarshal(body, &v); err != nil {
		return nil, err
	}
	return v, nil
}

func (c *SubscriptionCollector) fetchAnthropic(ctx context.Context) (ProviderUsage, error) {
	raw, err := os.ReadFile(filepath.Join(c.UserHome, ".claude", ".credentials.json"))
	if err != nil {
		return ProviderUsage{}, errSubsMissingCredentials
	}
	token, err := core.ParseClaudeCreds(raw, c.Now().UnixMilli())
	if err != nil {
		return ProviderUsage{}, err
	}
	body, err := c.requestJSON(ctx, http.MethodGet, c.AnthropicURL, map[string]string{
		"Authorization":  "Bearer " + token,
		"Accept":         "application/json",
		"anthropic-beta": "oauth-2025-04-20",
	}, "anthropic")
	if err != nil {
		return ProviderUsage{}, err
	}
	v, err := decodeUsageJSON(body)
	if err != nil {
		return ProviderUsage{}, err
	}
	return ParseClaudeUsage(v, parseClaudePlan(raw)), nil
}

func (c *SubscriptionCollector) fetchCodex(ctx context.Context) (ProviderUsage, error) {
	raw, err := os.ReadFile(filepath.Join(c.UserHome, ".codex", "auth.json"))
	if err != nil {
		return ProviderUsage{}, errSubsMissingCredentials
	}
	token, err := core.ParseCodexCreds(raw)
	if err != nil {
		return ProviderUsage{}, err
	}
	headers := map[string]string{
		"Authorization": "Bearer " + token,
		"Accept":        "application/json",
		"User-Agent":    "CodexBar",
	}
	if accountID := parseCodexAccountID(raw); accountID != nil {
		headers["ChatGPT-Account-Id"] = *accountID
	}
	body, err := c.requestJSON(ctx, http.MethodGet, c.CodexURL, headers, "codex")
	if err != nil {
		return ProviderUsage{}, err
	}
	v, err := decodeUsageJSON(body)
	if err != nil {
		return ProviderUsage{}, err
	}
	return ParseCodexUsage(v), nil
}

func (c *SubscriptionCollector) fetchOpenCodeGo(ctx context.Context) (ProviderUsage, error) {
	token := c.OpenCodeGoKey()
	if token == "" {
		return ProviderUsage{}, errSubsMissingCredentials
	}
	body, err := c.requestJSON(ctx, http.MethodGet, c.OpenCodeURL, map[string]string{
		"Authorization": "Bearer " + token,
		"Accept":        "application/json",
	}, "opencode")
	if err != nil {
		return ProviderUsage{}, err
	}
	v, err := decodeUsageJSON(body)
	if err != nil {
		return ProviderUsage{}, err
	}
	return ParseOpenCodeGoUsage(v), nil
}

func (c *SubscriptionCollector) fetchGemini(ctx context.Context) (ProviderUsage, error) {
	raw, err := os.ReadFile(filepath.Join(c.UserHome, ".gemini", "antigravity-cli", "antigravity-oauth-token"))
	if err != nil {
		return ProviderUsage{}, errSubsMissingCredentials
	}
	now := c.Now()
	token, err := core.ParseGeminiCreds(raw, now.UnixMilli())
	if err != nil {
		return ProviderUsage{}, err
	}
	headers := map[string]string{
		"Authorization": "Bearer " + token,
		"Content-Type":  "application/json",
		"User-Agent":    "antigravity/1.5.20 linux/amd64",
	}
	var plan *string
	// The plan label is cosmetic: a failed tier read never blocks the quota.
	if !c.inBackoff("gemini-tier", now) {
		if body, err := c.requestJSON(ctx, http.MethodPost, c.GeminiBaseURL+"/v1internal:loadCodeAssist", headers, "gemini-tier"); err == nil {
			if v, err := decodeUsageJSON(body); err == nil {
				plan = parseGeminiPlan(v)
			}
		}
	}
	body, err := c.requestJSON(ctx, http.MethodPost, c.GeminiBaseURL+"/v1internal:fetchAvailableModels", headers, "gemini")
	if err != nil {
		return ProviderUsage{}, err
	}
	v, err := decodeUsageJSON(body)
	if err != nil {
		return ProviderUsage{}, err
	}
	return ParseGeminiUsage(v, plan), nil
}
