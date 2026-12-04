package integrations

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
)

const (
	openRouterOrigin = "https://openrouter.ai"
	openRouterCap    = 2 * 1024 * 1024
	openRouterFresh  = 60 * time.Second
	openRouterTTL    = 10 * time.Second
)

// ErrUnavailable is the stable comparison refusal.
var ErrUnavailable = errors.New("unavailable")

// OpenRouterCredential carries the resolved token and its cache identity.
type OpenRouterCredential struct {
	Token    string
	Identity string
	Revision string
}

// EndpointPrices are prices per 1M tokens.
type EndpointPrices struct {
	Prompt     *float64 `json:"prompt"`
	Completion *float64 `json:"completion"`
}

// EndpointWindow is one latency/throughput window.
type EndpointWindow struct {
	P50    *float64 `json:"p50,omitempty"`
	P75    *float64 `json:"p75,omitempty"`
	P90    *float64 `json:"p90,omitempty"`
	P99    *float64 `json:"p99,omitempty"`
	Window string   `json:"window"`
}

// EndpointRow is one deduplicated provider endpoint.
type EndpointRow struct {
	Tag                 *string         `json:"tag"`
	Provider            *string         `json:"provider"`
	Prices              EndpointPrices  `json:"prices"`
	Latency             *EndpointWindow `json:"latency"`
	Throughput          *EndpointWindow `json:"throughput"`
	SupportedParameters []string        `json:"supported_parameters"`
	Partial             bool            `json:"partial"`
	Eligible            bool            `json:"eligible"`
	Quantization        *string         `json:"quantization"`
}

// EndpointComparison is the wire response.
type EndpointComparison struct {
	Connection string        `json:"connection"`
	Model      string        `json:"model"`
	FetchedAt  string        `json:"fetched_at"`
	Stale      bool          `json:"stale"`
	Error      *string       `json:"error"`
	Endpoints  []EndpointRow `json:"endpoints"`
}

// CompareInput is one comparison request.
type CompareInput struct {
	Connection string
	Model      string
	Models     []string
	Credential OpenRouterCredential
	Refresh    bool
}

type freshEntry struct {
	at   time.Time
	data EndpointComparison
}

type inflightCall struct {
	done   chan struct{}
	result EndpointComparison
	err    error
}

// OpenRouterClient caches OpenRouter comparisons with a 60s TTL and a
// last-good stale fallback.
type OpenRouterClient struct {
	client   *http.Client
	origin   string
	now      func() time.Time
	mu       sync.Mutex
	fresh    map[string]freshEntry
	lastGood map[string]EndpointComparison
	inflight map[string]*inflightCall
}

// NewOpenRouterClient builds a client with redirects disabled.
func NewOpenRouterClient(client *http.Client, now func() time.Time) *OpenRouterClient {
	return NewOpenRouterClientWithOrigin(client, now, openRouterOrigin)
}

// NewOpenRouterClientWithOrigin builds a client against an alternate origin
// (used by tests; production always uses openrouter.ai).
func NewOpenRouterClientWithOrigin(client *http.Client, now func() time.Time, origin string) *OpenRouterClient {
	copied := &http.Client{Timeout: openRouterTTL}
	if client != nil {
		*copied = *client
		if copied.Timeout == 0 {
			copied.Timeout = openRouterTTL
		}
	}
	copied.CheckRedirect = func(*http.Request, []*http.Request) error {
		return errors.New("redirects disabled")
	}
	if now == nil {
		now = time.Now
	}
	if origin == "" {
		origin = openRouterOrigin
	}
	return &OpenRouterClient{
		client:   copied,
		origin:   origin,
		now:      now,
		fresh:    map[string]freshEntry{},
		lastGood: map[string]EndpointComparison{},
		inflight: map[string]*inflightCall{},
	}
}

func splitModel(model string) (string, string, error) {
	index := strings.IndexByte(model, '/')
	if index <= 0 || index == len(model)-1 {
		return "", "", ErrUnavailable
	}
	author := model[:index]
	slug := model[index+1:]
	parts := append([]string{author}, strings.Split(slug, "/")...)
	for _, part := range parts {
		if part == "" || part == "." || part == ".." {
			return "", "", ErrUnavailable
		}
	}
	return author, slug, nil
}

func cacheKey(input CompareInput) string {
	return input.Connection + "\n" + input.Model + "\n" + input.Credential.Identity + "\n" + input.Credential.Revision
}

// CompareEndpoints validates and fetches one comparison, using the fresh cache,
// single-flight, and stale fallback.
func (c *OpenRouterClient) CompareEndpoints(ctx context.Context, input CompareInput) (EndpointComparison, error) {
	if !agentsettings.ValidConnectionID(input.Connection) || input.Credential.Token == "" {
		return EndpointComparison{}, ErrUnavailable
	}
	if _, _, err := splitModel(input.Model); err != nil {
		return EndpointComparison{}, err
	}
	found := false
	for _, model := range input.Models {
		if model == input.Model {
			found = true
			break
		}
	}
	if !found {
		return EndpointComparison{}, ErrUnavailable
	}
	key := cacheKey(input)
	now := c.now()
	if !input.Refresh {
		c.mu.Lock()
		entry, ok := c.fresh[key]
		c.mu.Unlock()
		if ok && now.Sub(entry.at) < openRouterFresh {
			return entry.data, nil
		}
	}
	c.mu.Lock()
	if call, ok := c.inflight[key]; ok {
		c.mu.Unlock()
		<-call.done
		return call.result, call.err
	}
	call := &inflightCall{done: make(chan struct{})}
	c.inflight[key] = call
	c.mu.Unlock()

	data, err := c.fetch(ctx, input, now)
	c.mu.Lock()
	if err != nil {
		if good, ok := c.lastGood[key]; ok {
			errorText := "unavailable"
			data = good
			data.Stale = true
			data.Error = &errorText
			err = nil
		}
	} else {
		c.fresh[key] = freshEntry{at: now, data: data}
		c.lastGood[key] = data
	}
	call.result = data
	call.err = err
	delete(c.inflight, key)
	close(call.done)
	c.mu.Unlock()
	return data, err
}

func (c *OpenRouterClient) fetch(ctx context.Context, input CompareInput, at time.Time) (EndpointComparison, error) {
	author, slug, err := splitModel(input.Model)
	if err != nil {
		return EndpointComparison{}, err
	}
	target := c.origin + "/api/v1/models/" + url.PathEscape(author) + "/" + url.PathEscape(slug) + "/endpoints"
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
	if err != nil {
		return EndpointComparison{}, ErrUnavailable
	}
	request.Header.Set("Authorization", "Bearer "+input.Credential.Token)
	request.Header.Set("Accept", "application/json")
	response, err := c.client.Do(request)
	if err != nil {
		return EndpointComparison{}, ErrUnavailable
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode < 200 || response.StatusCode > 299 {
		return EndpointComparison{}, ErrUnavailable
	}
	if declared := response.Header.Get("Content-Length"); declared != "" {
		if size, err := strconv.ParseInt(declared, 10, 64); err == nil && size > openRouterCap {
			return EndpointComparison{}, ErrUnavailable
		}
	}
	raw, err := io.ReadAll(io.LimitReader(response.Body, openRouterCap+1))
	if err != nil || len(raw) > openRouterCap || !utf8.Valid(raw) {
		return EndpointComparison{}, ErrUnavailable
	}
	var parsed map[string]any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return EndpointComparison{}, ErrUnavailable
	}
	return projectComparison(parsed, input.Connection, input.Model, at)
}

func numberOrString(raw any) (float64, bool) {
	switch value := raw.(type) {
	case float64:
		return value, true
	case string:
		if value == "" {
			return 0, false
		}
		parsed, err := strconv.ParseFloat(value, 64)
		return parsed, err == nil
	case json.Number:
		parsed, err := value.Float64()
		return parsed, err == nil
	}
	return 0, false
}

func million(raw any) (*float64, bool) {
	if raw == nil || raw == "" {
		return nil, false
	}
	value, ok := numberOrString(raw)
	if !ok || value < 0 {
		return nil, true
	}
	scaled := value * 1_000_000
	return &scaled, false
}

var percentileOrder = []string{"p50", "p75", "p90", "p99"}

func percentiles(raw any, scale float64) (*EndpointWindow, bool) {
	if raw == nil {
		return nil, false
	}
	obj, ok := raw.(map[string]any)
	if !ok {
		return nil, true
	}
	window := &EndpointWindow{Window: "30m"}
	count := 0
	for _, key := range percentileOrder {
		value, ok := obj[key].(float64)
		if !ok || value != value {
			continue
		}
		scaled := value / scale
		switch key {
		case "p50":
			window.P50 = &scaled
		case "p75":
			window.P75 = &scaled
		case "p90":
			window.P90 = &scaled
		case "p99":
			window.P99 = &scaled
		}
		count++
	}
	if count > 0 {
		return window, false
	}
	invalid := false
	for _, key := range percentileOrder {
		if _, ok := obj[key]; ok {
			invalid = true
		}
	}
	return nil, invalid
}

func supportedParams(raw any) ([]string, bool) {
	if raw == nil {
		return nil, false
	}
	items, ok := raw.([]any)
	if !ok {
		return nil, true
	}
	out := make([]string, 0, len(items))
	for _, item := range items {
		text, ok := item.(string)
		if !ok {
			return nil, true
		}
		out = append(out, text)
	}
	return out, false
}

func trimmedString(raw any) *string {
	text, ok := raw.(string)
	if !ok {
		return nil
	}
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return nil
	}
	return &trimmed
}

func projectRow(raw any) *EndpointRow {
	obj, ok := raw.(map[string]any)
	if !ok {
		return nil
	}
	pricing, _ := obj["pricing"].(map[string]any)
	prompt, promptInvalid := million(pricing["prompt"])
	completion, completionInvalid := million(pricing["completion"])
	latency, latencyInvalid := percentiles(obj["latency_last_30m"], 1000)
	throughput, throughputInvalid := percentiles(obj["throughput_last_30m"], 1)
	params, paramsInvalid := supportedParams(obj["supported_parameters"])
	tag := trimmedString(obj["tag"])
	quantization := trimmedString(obj["quantization"])
	var provider *string
	if text, ok := obj["provider_name"].(string); ok && text != "" {
		provider = &text
	}
	return &EndpointRow{
		Tag:                 tag,
		Provider:            provider,
		Prices:              EndpointPrices{Prompt: prompt, Completion: completion},
		Latency:             latency,
		Throughput:          throughput,
		SupportedParameters: params,
		Partial:             promptInvalid || completionInvalid || latencyInvalid || throughputInvalid || paramsInvalid,
		Eligible:            tag != nil,
		Quantization:        quantization,
	}
}

func projectComparison(parsed map[string]any, connection, model string, at time.Time) (EndpointComparison, error) {
	data, ok := parsed["data"].(map[string]any)
	if !ok {
		return EndpointComparison{}, ErrUnavailable
	}
	endpoints, ok := data["endpoints"].([]any)
	if !ok {
		return EndpointComparison{}, ErrUnavailable
	}
	seen := map[string]bool{}
	rows := []EndpointRow{}
	for _, item := range endpoints {
		row := projectRow(item)
		if row == nil {
			continue
		}
		if row.Tag != nil {
			if seen[*row.Tag] {
				continue
			}
			seen[*row.Tag] = true
		}
		rows = append(rows, *row)
	}
	return EndpointComparison{
		Connection: connection,
		Model:      model,
		FetchedAt:  at.UTC().Format("2006-01-02T15:04:05.000Z"),
		Stale:      false,
		Error:      nil,
		Endpoints:  rows,
	}, nil
}
