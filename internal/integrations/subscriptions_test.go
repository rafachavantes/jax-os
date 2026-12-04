package integrations

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func decodeFixture(t *testing.T, raw string) any {
	t.Helper()
	var v any
	if err := json.Unmarshal([]byte(raw), &v); err != nil {
		t.Fatal(err)
	}
	return v
}

func TestParseClaudeUsage(t *testing.T) {
	plan := "max"
	usage := ParseClaudeUsage(decodeFixture(t, `{
		"five_hour":{"utilization":12.6,"resets_at":"r5"},
		"seven_day":{"utilization":60.4,"resetsAt":"r7"},
		"seven_day_opus":{"utilization":10,"resetsAt":"ro"},
		"seven_day_sonnet":{"utilization":10,"resetsAt":"rs"},
		"limits":[{"kind":"weekly_scoped","percent":42.5,"resets_at":"rl","scope":{"model":{"display_name":"Opus"}}}]
	}`), &plan)
	if usage.Provider != "anthropic" || usage.Plan == nil || *usage.Plan != "max" {
		t.Fatalf("usage = %+v", usage)
	}
	if usage.FiveHour == nil || usage.FiveHour.UsedPercent != 13 || usage.FiveHour.ResetsAt == nil || *usage.FiveHour.ResetsAt != "r5" {
		t.Fatalf("fiveHour = %+v", usage.FiveHour)
	}
	if usage.Weekly == nil || usage.Weekly.UsedPercent != 60 || *usage.Weekly.ResetsAt != "r7" {
		t.Fatalf("weekly = %+v", usage.Weekly)
	}
	if len(usage.Models) != 2 {
		t.Fatalf("models = %+v", usage.Models)
	}
	if usage.Models[0].Name != "Opus" || usage.Models[0].Weekly.UsedPercent != 43 || *usage.Models[0].Weekly.ResetsAt != "rl" {
		t.Fatalf("weekly_scoped = %+v", usage.Models[0])
	}
	if usage.Models[1].Name != "Sonnet" || usage.Models[1].Weekly.UsedPercent != 10 {
		t.Fatalf("legacy sonnet = %+v", usage.Models[1])
	}
	raw, err := json.Marshal(usage)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "monthly") {
		t.Fatalf("anthropic must omit monthly: %s", raw)
	}
}

func TestParseCodexUsage(t *testing.T) {
	usage := ParseCodexUsage(decodeFixture(t, `{"rate_limit":{
		"primary_window":{"used_percent":1.4,"reset_at":1767225600,"limit_window_seconds":18000},
		"secondary_window":{"usage_percent":50,"reset_at":1767830400,"limit_window_seconds":604800}
	},"plan_type":"pro"}`))
	if usage.Provider != "codex" || usage.Plan == nil || *usage.Plan != "pro" {
		t.Fatalf("usage = %+v", usage)
	}
	if usage.FiveHour == nil || usage.FiveHour.UsedPercent != 1 {
		t.Fatalf("fiveHour = %+v", usage.FiveHour)
	}
	wantReset := time.UnixMilli(1767225600000).UTC().Format("2006-01-02T15:04:05.000Z")
	if usage.FiveHour.ResetsAt == nil || *usage.FiveHour.ResetsAt != wantReset {
		t.Fatalf("fiveHour resetsAt = %v", usage.FiveHour.ResetsAt)
	}
	if usage.Weekly == nil || usage.Weekly.UsedPercent != 50 {
		t.Fatalf("weekly = %+v", usage.Weekly)
	}

	// A long primary window is classified weekly even though it is primary.
	usage = ParseCodexUsage(decodeFixture(t, `{"rate_limit":{"primary_window":{"used_percent":5,"limit_window_seconds":604800}}}`))
	if usage.FiveHour != nil || usage.Weekly == nil || usage.Weekly.UsedPercent != 5 {
		t.Fatalf("long primary = %+v", usage)
	}
	// No window length falls back to the slot name.
	usage = ParseCodexUsage(decodeFixture(t, `{"rate_limit":{"secondary_window":{"used_percent":7}}}`))
	if usage.FiveHour != nil || usage.Weekly == nil || usage.Weekly.UsedPercent != 7 || usage.Weekly.ResetsAt != nil {
		t.Fatalf("fallback slot = %+v", usage)
	}
}

func TestParseOpenCodeGoUsage(t *testing.T) {
	usage := ParseOpenCodeGoUsage(decodeFixture(t, `{"usage":{
		"rolling":{"percent":10,"resetsAt":"a"},
		"weekly":{"percent":20},
		"monthly":{"percent":30,"resetsAt":"m"}
	}}`))
	if usage.Provider != "opencode" || usage.Plan != nil {
		t.Fatalf("usage = %+v", usage)
	}
	if usage.FiveHour == nil || usage.FiveHour.UsedPercent != 10 || *usage.FiveHour.ResetsAt != "a" {
		t.Fatalf("fiveHour = %+v", usage.FiveHour)
	}
	if usage.Weekly == nil || usage.Weekly.UsedPercent != 20 || usage.Weekly.ResetsAt != nil {
		t.Fatalf("weekly = %+v", usage.Weekly)
	}
	if usage.Monthly == nil || usage.Monthly.UsedPercent != 30 || *usage.Monthly.ResetsAt != "m" {
		t.Fatalf("monthly = %+v", usage.Monthly)
	}
	raw, err := json.Marshal(usage)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"monthly"`) {
		t.Fatalf("opencode must emit monthly: %s", raw)
	}
}

func TestParseGeminiUsage(t *testing.T) {
	usage := ParseGeminiUsage(decodeFixture(t, `{"models":{
		"gemini-2.5-pro":{"quotaInfo":{"remainingFraction":0.25,"resetTime":"rg"}},
		"gemini-2.5-flash":{"quotaInfo":{"remainingFraction":0.5,"resetTime":"rf"}},
		"claude-x":{"quotaInfo":{"remainingFraction":0.8,"resetTime":"rc"}},
		"gpt-x":{"quotaInfo":{"remainingFraction":0.6}}
	}}`), nil)
	if usage.Provider != "gemini" || usage.Weekly != nil {
		t.Fatalf("usage = %+v", usage)
	}
	if usage.FiveHour == nil || usage.FiveHour.UsedPercent != 75 || *usage.FiveHour.ResetsAt != "rg" {
		t.Fatalf("fiveHour = %+v", usage.FiveHour)
	}
	if len(usage.Models) != 2 || usage.Models[0].Name != "Gemini" || usage.Models[0].Weekly.UsedPercent != 75 {
		t.Fatalf("models = %+v", usage.Models)
	}
	if usage.Models[1].Name != "Claude / GPT" || usage.Models[1].Weekly.UsedPercent != 40 || usage.Models[1].Weekly.ResetsAt != nil {
		t.Fatalf("other = %+v", usage.Models[1])
	}

	clamped := ParseGeminiUsage(decodeFixture(t, `{"models":{"gemini-x":{"quotaInfo":{"remainingFraction":1.7}}}}`), nil)
	if clamped.FiveHour == nil || clamped.FiveHour.UsedPercent != 0 {
		t.Fatalf("clamped = %+v", clamped.FiveHour)
	}
}

func writeCredFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func claudeCreds(expiresAtMs int64) string {
	return fmt.Sprintf(`{"claudeAiOauth":{"accessToken":"tok-claude","expiresAt":%d,"subscriptionType":"max"}}`, expiresAtMs)
}

func fixedNow() time.Time {
	return time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
}

func TestSubscriptionsDisabledSlotsDoNoIO(t *testing.T) {
	var requests int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&requests, 1)
		_, _ = w.Write([]byte(`{}`))
	}))
	t.Cleanup(srv.Close)
	collector := NewSubscriptionCollector(srv.Client(), t.TempDir(), func() string { return "" }, fixedNow)
	collector.AnthropicURL = srv.URL
	collector.CodexURL = srv.URL
	collector.OpenCodeURL = srv.URL
	collector.GeminiBaseURL = srv.URL

	payload := collector.Collect(context.Background(), core.SubscriptionIntegrations{})
	for name, result := range map[string]ProviderResult{
		"anthropic": payload.Anthropic, "codex": payload.Codex,
		"opencode": payload.Opencode, "gemini": payload.Gemini,
	} {
		if result.OK || result.Error != "disabled" {
			t.Fatalf("%s = %+v", name, result)
		}
	}
	if got := atomic.LoadInt32(&requests); got != 0 {
		t.Fatalf("disabled slots made %d requests", got)
	}
}

func TestSubscriptionsMissingAndExpiredCredentials(t *testing.T) {
	now := fixedNow()
	collector := NewSubscriptionCollector(nil, t.TempDir(), func() string { return "" }, func() time.Time { return now })
	payload := collector.Collect(context.Background(), core.SubscriptionIntegrations{Claude: true, Codex: true, OpencodeGo: true, Agy: true})
	for name, result := range map[string]ProviderResult{
		"anthropic": payload.Anthropic, "codex": payload.Codex,
		"opencode": payload.Opencode, "gemini": payload.Gemini,
	} {
		if result.OK || result.Error != "missing-credentials" {
			t.Fatalf("%s = %+v", name, result)
		}
	}

	home := t.TempDir()
	writeCredFile(t, filepath.Join(home, ".claude", ".credentials.json"), claudeCreds(now.Add(2*time.Minute).UnixMilli()))
	writeCredFile(t, filepath.Join(home, ".gemini", "antigravity-cli", "antigravity-oauth-token"),
		`{"token":{"access_token":"tok-gemini","expiry":"`+now.Add(2*time.Minute).Format(time.RFC3339)+`"}}`)
	collector = NewSubscriptionCollector(nil, home, func() string { return "" }, func() time.Time { return now })
	payload = collector.Collect(context.Background(), core.SubscriptionIntegrations{Claude: true, Agy: true})
	if payload.Anthropic.Error != "expired" || payload.Gemini.Error != "expired" {
		t.Fatalf("payload = %+v", payload)
	}
}

func TestSubscriptionsHTTPStatusMapping(t *testing.T) {
	now := fixedNow()
	home := t.TempDir()
	writeCredFile(t, filepath.Join(home, ".claude", ".credentials.json"), claudeCreds(now.Add(24*time.Hour).UnixMilli()))
	for _, tc := range []struct {
		status int
		want   string
	}{{401, "expired"}, {403, "expired"}, {500, "http-500"}} {
		t.Run(tc.want, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
			}))
			t.Cleanup(srv.Close)
			collector := NewSubscriptionCollector(srv.Client(), home, nil, func() time.Time { return now })
			collector.AnthropicURL = srv.URL
			payload := collector.Collect(context.Background(), core.SubscriptionIntegrations{Claude: true})
			if payload.Anthropic.OK || payload.Anthropic.Error != tc.want {
				t.Fatalf("status %d -> %+v", tc.status, payload.Anthropic)
			}
			raw, err := json.Marshal(payload)
			if err != nil {
				t.Fatal(err)
			}
			if strings.Contains(string(raw), "tok-claude") {
				t.Fatalf("token leaked in error payload: %s", raw)
			}
		})
	}
}

func TestSubscriptionsRateLimitBackoffServesLastGood(t *testing.T) {
	now := fixedNow()
	home := t.TempDir()
	writeCredFile(t, filepath.Join(home, ".claude", ".credentials.json"), claudeCreds(now.Add(24*time.Hour).UnixMilli()))
	var requests int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if atomic.AddInt32(&requests, 1) == 1 {
			_, _ = w.Write([]byte(`{"five_hour":{"utilization":10}}`))
			return
		}
		w.Header().Set("Retry-After", "60")
		w.WriteHeader(429)
	}))
	t.Cleanup(srv.Close)
	collector := NewSubscriptionCollector(srv.Client(), home, nil, func() time.Time { return now })
	collector.AnthropicURL = srv.URL
	enabled := core.SubscriptionIntegrations{Claude: true}

	first := collector.Collect(context.Background(), enabled).Anthropic
	if !first.OK || first.Stale {
		t.Fatalf("first = %+v", first)
	}
	second := collector.Collect(context.Background(), enabled).Anthropic
	if !second.OK || !second.Stale || second.Data == nil || second.Data.FiveHour == nil || second.Data.FiveHour.UsedPercent != 10 {
		t.Fatalf("second = %+v", second)
	}
	third := collector.Collect(context.Background(), enabled).Anthropic
	if !third.OK || !third.Stale {
		t.Fatalf("third = %+v", third)
	}
	if got := atomic.LoadInt32(&requests); got != 2 {
		t.Fatalf("third call must stay in backoff, requests = %d", got)
	}
}

func TestSubscriptionsRateLimitedWithoutLastGood(t *testing.T) {
	now := fixedNow()
	home := t.TempDir()
	writeCredFile(t, filepath.Join(home, ".claude", ".credentials.json"), claudeCreds(now.Add(24*time.Hour).UnixMilli()))
	var requests int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&requests, 1)
		w.WriteHeader(429)
	}))
	t.Cleanup(srv.Close)
	collector := NewSubscriptionCollector(srv.Client(), home, nil, func() time.Time { return now })
	collector.AnthropicURL = srv.URL
	enabled := core.SubscriptionIntegrations{Claude: true}
	first := collector.Collect(context.Background(), enabled).Anthropic
	if first.OK || first.Error != "rate-limited" {
		t.Fatalf("first = %+v", first)
	}
	second := collector.Collect(context.Background(), enabled).Anthropic
	if second.OK || second.Error != "rate-limited" {
		t.Fatalf("second = %+v", second)
	}
	if got := atomic.LoadInt32(&requests); got != 1 {
		t.Fatalf("backoff must avoid a second request: %d", got)
	}
}

func TestSubscriptionsGeminiTierRateLimitBackoff(t *testing.T) {
	now := fixedNow()
	home := t.TempDir()
	writeCredFile(t, filepath.Join(home, ".gemini", "antigravity-cli", "antigravity-oauth-token"),
		`{"token":{"access_token":"tok-gemini","expiry":"`+now.Add(24*time.Hour).Format(time.RFC3339)+`"}}`)

	var tierCalls, quotaCalls int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/gemini/v1internal:loadCodeAssist":
			if atomic.AddInt32(&tierCalls, 1) == 1 {
				w.Header().Set("Retry-After", "60")
				w.WriteHeader(http.StatusTooManyRequests)
				return
			}
			_, _ = w.Write([]byte(`{"paidTier":{"name":"Pro"}}`))
		case "/gemini/v1internal:fetchAvailableModels":
			atomic.AddInt32(&quotaCalls, 1)
			_, _ = w.Write([]byte(`{"models":{"gemini-pro":{"quotaInfo":{"remainingFraction":0.25}}}}`))
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)

	collector := NewSubscriptionCollector(srv.Client(), home, nil, func() time.Time { return now })
	collector.GeminiBaseURL = srv.URL + "/gemini"
	enabled := core.SubscriptionIntegrations{Agy: true}

	first := collector.Collect(context.Background(), enabled).Gemini
	if !first.OK || first.Stale || first.Data == nil || first.Data.Plan != nil || first.Data.FiveHour == nil || first.Data.FiveHour.UsedPercent != 75 {
		t.Fatalf("first = %+v", first)
	}
	if gotTier, gotQuota := atomic.LoadInt32(&tierCalls), atomic.LoadInt32(&quotaCalls); gotTier != 1 || gotQuota != 1 {
		t.Fatalf("after first: tierCalls=%d quotaCalls=%d", gotTier, gotQuota)
	}

	now = fixedNow().Add(10 * time.Second)
	second := collector.Collect(context.Background(), enabled).Gemini
	if !second.OK || second.Stale || second.Data == nil || second.Data.Plan != nil || second.Data.FiveHour == nil || second.Data.FiveHour.UsedPercent != 75 {
		t.Fatalf("second = %+v", second)
	}
	if gotTier, gotQuota := atomic.LoadInt32(&tierCalls), atomic.LoadInt32(&quotaCalls); gotTier != 1 || gotQuota != 2 {
		t.Fatalf("during backoff: tierCalls=%d quotaCalls=%d", gotTier, gotQuota)
	}

	now = fixedNow().Add(61 * time.Second)
	third := collector.Collect(context.Background(), enabled).Gemini
	if !third.OK || third.Stale || third.Data == nil || third.Data.Plan == nil || *third.Data.Plan != "Pro" || third.Data.FiveHour == nil || third.Data.FiveHour.UsedPercent != 75 {
		t.Fatalf("third = %+v", third)
	}
	if gotTier, gotQuota := atomic.LoadInt32(&tierCalls), atomic.LoadInt32(&quotaCalls); gotTier != 2 || gotQuota != 3 {
		t.Fatalf("after backoff: tierCalls=%d quotaCalls=%d", gotTier, gotQuota)
	}
}

func TestSubscriptionsHeadersAndPayloads(t *testing.T) {
	now := fixedNow()
	home := t.TempDir()
	writeCredFile(t, filepath.Join(home, ".claude", ".credentials.json"), claudeCreds(now.Add(24*time.Hour).UnixMilli()))
	writeCredFile(t, filepath.Join(home, ".codex", "auth.json"),
		`{"tokens":{"access_token":"tok-codex","account_id":"acct-1"}}`)
	writeCredFile(t, filepath.Join(home, ".gemini", "antigravity-cli", "antigravity-oauth-token"),
		`{"token":{"access_token":"tok-gemini","expiry":"`+now.Add(24*time.Hour).Format(time.RFC3339)+`"}}`)

	var claudeHeader, codexHeader, accountHeader, openCodeHeader, geminiAgent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/anthropic":
			claudeHeader = r.Header.Get("Authorization") + "|" + r.Header.Get("anthropic-beta")
			if r.Method != http.MethodGet {
				t.Errorf("anthropic method = %s", r.Method)
			}
			_, _ = w.Write([]byte(`{"five_hour":{"utilization":1}}`))
		case "/codex":
			codexHeader = r.Header.Get("Authorization") + "|" + r.Header.Get("User-Agent")
			accountHeader = r.Header.Get("ChatGPT-Account-Id")
			_, _ = w.Write([]byte(`{"rate_limit":{}}`))
		case "/opencode":
			openCodeHeader = r.Header.Get("Authorization")
			_, _ = w.Write([]byte(`{"usage":{}}`))
		case "/gemini/v1internal:loadCodeAssist":
			geminiAgent = r.Header.Get("User-Agent")
			_, _ = w.Write([]byte(`{"paidTier":{"name":"Pro"}}`))
		case "/gemini/v1internal:fetchAvailableModels":
			_, _ = w.Write([]byte(`{"models":{"gemini-pro":{"quotaInfo":{"remainingFraction":0.25}}}}`))
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
		}
	}))
	t.Cleanup(srv.Close)

	collector := NewSubscriptionCollector(srv.Client(), home, func() string { return "tok-opencode" }, func() time.Time { return now })
	collector.AnthropicURL = srv.URL + "/anthropic"
	collector.CodexURL = srv.URL + "/codex"
	collector.OpenCodeURL = srv.URL + "/opencode"
	collector.GeminiBaseURL = srv.URL + "/gemini"
	payload := collector.Collect(context.Background(), core.SubscriptionIntegrations{Claude: true, Codex: true, OpencodeGo: true, Agy: true})
	for name, result := range map[string]ProviderResult{
		"anthropic": payload.Anthropic, "codex": payload.Codex,
		"opencode": payload.Opencode, "gemini": payload.Gemini,
	} {
		if !result.OK {
			t.Fatalf("%s = %+v", name, result)
		}
	}
	if claudeHeader != "Bearer tok-claude|oauth-2025-04-20" {
		t.Fatalf("claude headers = %q", claudeHeader)
	}
	if codexHeader != "Bearer tok-codex|CodexBar" || accountHeader != "acct-1" {
		t.Fatalf("codex headers = %q %q", codexHeader, accountHeader)
	}
	if openCodeHeader != "Bearer tok-opencode" {
		t.Fatalf("opencode header = %q", openCodeHeader)
	}
	if geminiAgent != "antigravity/1.5.20 linux/amd64" {
		t.Fatalf("gemini agent = %q", geminiAgent)
	}
	if payload.Gemini.Data.Plan == nil || *payload.Gemini.Data.Plan != "Pro" {
		t.Fatalf("gemini plan = %+v", payload.Gemini.Data.Plan)
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{"tok-claude", "tok-codex", "tok-opencode", "tok-gemini", "acct-1"} {
		if strings.Contains(string(raw), secret) {
			t.Fatalf("payload leaked %q: %s", secret, raw)
		}
	}
}
