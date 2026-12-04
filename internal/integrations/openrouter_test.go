package integrations

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func orFixedNow(t time.Time) func() time.Time { return func() time.Time { return t } }

func testInput() CompareInput {
	return CompareInput{
		Connection: "conn", Model: "author/model",
		Models:     []string{"author/model"},
		Credential: OpenRouterCredential{Token: "token", Identity: "OPENROUTER_API_KEY", Revision: "rev"},
	}
}

func TestCompareEndpointsScalesAndCaches(t *testing.T) {
	var calls int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&calls, 1)
		if r.Header.Get("Authorization") != "Bearer token" {
			t.Errorf("bad auth header: %s", r.Header.Get("Authorization"))
		}
		if r.URL.Path != "/api/v1/models/author/model/endpoints" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":{"endpoints":[
			{"tag":"a","provider_name":"A","pricing":{"prompt":"0.000001","completion":"0.000002"},"latency_last_30m":{"p50":1500},"throughput_last_30m":{"p50":30},"supported_parameters":["tools"],"quantization":"fp8"},
			{"tag":"a","provider_name":"dup","pricing":{}},
			{"provider_name":"B","pricing":{"prompt":-1}}
		]}}`))
	}))
	defer server.Close()
	now := time.Unix(1000, 0)
	client := NewOpenRouterClientWithOrigin(server.Client(), orFixedNow(now), server.URL)
	result, err := client.CompareEndpoints(context.Background(), testInput())
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Endpoints) != 2 {
		t.Fatalf("rows: %#v", result.Endpoints)
	}
	first := result.Endpoints[0]
	if first.Prices.Prompt == nil || *first.Prices.Prompt != 1 || first.Prices.Completion == nil || *first.Prices.Completion != 2 {
		t.Fatalf("prices: %#v", first.Prices)
	}
	if first.Latency == nil || first.Latency.P50 == nil || *first.Latency.P50 != 1.5 || first.Latency.Window != "30m" {
		t.Fatalf("latency: %#v", first.Latency)
	}
	if first.Throughput == nil || first.Throughput.P50 == nil || *first.Throughput.P50 != 30 {
		t.Fatalf("throughput: %#v", first.Throughput)
	}
	if !first.Eligible || first.Partial {
		t.Fatalf("flags: %#v", first)
	}
	if result.Endpoints[1].Partial == false || result.Endpoints[1].Eligible {
		t.Fatalf("invalid row flags: %#v", result.Endpoints[1])
	}
	if _, err := client.CompareEndpoints(context.Background(), testInput()); err != nil {
		t.Fatal(err)
	}
	if atomic.LoadInt32(&calls) != 1 {
		t.Fatalf("cache miss: calls=%d", calls)
	}
	refresh := testInput()
	refresh.Refresh = true
	if _, err := client.CompareEndpoints(context.Background(), refresh); err != nil {
		t.Fatal(err)
	}
	if atomic.LoadInt32(&calls) != 2 {
		t.Fatalf("refresh did not bypass: calls=%d", calls)
	}
}

func TestCompareEndpointsRejectsMalformedModels(t *testing.T) {
	client := NewOpenRouterClient(nil, nil)
	bad := []string{"author/..", "author/.", "author/foo/../bar", "author/foo//bar", "noseparator", "author/"}
	for _, model := range bad {
		input := CompareInput{Connection: "conn", Model: model, Models: []string{model}, Credential: OpenRouterCredential{Token: "token"}}
		if _, err := client.CompareEndpoints(context.Background(), input); err == nil {
			t.Fatalf("expected refusal for %s", model)
		}
	}
}

func TestCompareEndpointsStaleFallback(t *testing.T) {
	var fail atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if fail.Load() {
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		_, _ = w.Write([]byte(`{"data":{"endpoints":[{"tag":"a"}]}}`))
	}))
	defer server.Close()
	now := time.Unix(2000, 0)
	client := NewOpenRouterClientWithOrigin(server.Client(), orFixedNow(now), server.URL)
	first, err := client.CompareEndpoints(context.Background(), testInput())
	if err != nil {
		t.Fatal(err)
	}
	if first.Stale {
		t.Fatal("fresh result stale")
	}
	fail.Store(true)
	refresh := testInput()
	refresh.Refresh = true
	stale, err := client.CompareEndpoints(context.Background(), refresh)
	if err != nil {
		t.Fatal(err)
	}
	if !stale.Stale || stale.Error == nil || *stale.Error != "unavailable" {
		t.Fatalf("stale fallback: %#v", stale)
	}
}

func TestCompareEndpointsRefusesRedirectsAndOversize(t *testing.T) {
	redirect := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/elsewhere", http.StatusFound)
	}))
	defer redirect.Close()
	client := NewOpenRouterClientWithOrigin(redirect.Client(), nil, redirect.URL)
	if _, err := client.CompareEndpoints(context.Background(), testInput()); err == nil {
		t.Fatal("redirect should be refused")
	}

	big := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "3000000")
		_, _ = w.Write([]byte(strings.Repeat("x", 10)))
	}))
	defer big.Close()
	client = NewOpenRouterClientWithOrigin(big.Client(), nil, big.URL)
	if _, err := client.CompareEndpoints(context.Background(), testInput()); err == nil {
		t.Fatal("oversize should be refused")
	}
}
