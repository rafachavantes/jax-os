package update

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func policyWith(requireHTTPS bool, hosts ...string) URLPolicy {
	set := make(map[string]struct{}, len(hosts))
	for _, host := range hosts {
		set[strings.ToLower(host)] = struct{}{}
	}
	return URLPolicy{RequireHTTPS: requireHTTPS, AllowedHosts: set}
}

func doRequest(t *testing.T, client *http.Client, rawURL string) (*http.Response, error) {
	t.Helper()
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, rawURL, nil)
	if err != nil {
		t.Fatal(err)
	}
	return client.Do(req)
}

func classifyErrCode(err error) string {
	if serr := ClassifyNetError(err); serr != nil {
		return serr.Code
	}
	return ""
}

func TestSafeClientNilBaseTransport(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, "ok")
	}))
	defer srv.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, srv.URL, nil)
	if err != nil {
		t.Fatal(err)
	}
	body, status, serr := DoSafe(client, req, 1024)
	if serr != nil || status != 200 || string(body) != "ok" {
		t.Fatalf("DoSafe = %q, %d, %v", body, status, serr)
	}
}

func TestSafeClientRejectsNonHTTPSInitial(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { hits.Add(1) }))
	defer srv.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(true, "127.0.0.1"), nil)
	_, err := doRequest(t, client, srv.URL)
	if code := classifyErrCode(err); code != "request-failed" {
		t.Fatalf("code = %q, err = %v", code, err)
	}
	if hits.Load() != 0 {
		t.Fatalf("destination was hit %d times", hits.Load())
	}
}

func TestSafeClientRejectsDisallowedHostInitial(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {}))
	defer srv.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "example.com"), nil)
	_, err := doRequest(t, client, srv.URL)
	if code := classifyErrCode(err); code != "request-failed" {
		t.Fatalf("code = %q, err = %v", code, err)
	}
}

func TestSafeClientRejectsUserinfoInitial(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { hits.Add(1) }))
	defer srv.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	target := strings.Replace(srv.URL, "http://", "http://user:pass@", 1)
	_, err := doRequest(t, client, target)
	if code := classifyErrCode(err); code != "request-failed" {
		t.Fatalf("code = %q, err = %v", code, err)
	}
	if hits.Load() != 0 {
		t.Fatalf("destination was hit %d times", hits.Load())
	}
}

func TestSafeClientRejectsRedirectDowngrade(t *testing.T) {
	var hits atomic.Int32
	dest := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { hits.Add(1) }))
	defer dest.Close()
	origin := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, dest.URL, http.StatusFound)
	}))
	defer origin.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(true, "127.0.0.1"), origin.Client().Transport)
	_, err := doRequest(t, client, origin.URL)
	if code := classifyErrCode(err); code != "redirect-blocked" {
		t.Fatalf("code = %q, err = %v", code, err)
	}
	if hits.Load() != 0 {
		t.Fatalf("downgraded destination was hit %d times", hits.Load())
	}
}

func TestSafeClientRejectsRedirectDisallowedHost(t *testing.T) {
	var hits atomic.Int32
	dest := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { hits.Add(1) }))
	defer dest.Close()
	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, strings.Replace(dest.URL, "127.0.0.1", "localhost", 1), http.StatusFound)
	}))
	defer origin.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, origin.URL, nil)
	_, err := client.Do(req)
	if code := classifyErrCode(err); code != "redirect-blocked" {
		t.Fatalf("code = %q, err = %v", code, err)
	}
	if hits.Load() != 0 {
		t.Fatalf("destination was hit %d times", hits.Load())
	}
}

func TestSafeClientRejectsRedirectUserinfo(t *testing.T) {
	var hits atomic.Int32
	dest := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { hits.Add(1) }))
	defer dest.Close()
	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		location := strings.Replace(dest.URL, "http://", "http://user:pass@", 1)
		w.Header().Set("Location", location)
		w.WriteHeader(http.StatusFound)
	}))
	defer origin.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	_, err := doRequest(t, client, origin.URL)
	if code := classifyErrCode(err); code != "redirect-blocked" {
		t.Fatalf("code = %q, err = %v", code, err)
	}
	if hits.Load() != 0 {
		t.Fatalf("destination was hit %d times", hits.Load())
	}
}

func TestSafeClientTooManyRedirects(t *testing.T) {
	var srv *httptest.Server
	var hops atomic.Int32
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hops.Add(1)
		http.Redirect(w, r, srv.URL+"/next", http.StatusFound)
	}))
	defer srv.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, srv.URL, nil)
	_, err := client.Do(req)
	if code := classifyErrCode(err); code != "redirect-blocked" {
		t.Fatalf("code = %q, err = %v", code, err)
	}
	if hops.Load() > 6 {
		t.Fatalf("followed %d hops", hops.Load())
	}
}

func TestSafeClientMalformedLocationSanitized(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Location", "://bad?sig=TOPSECRET")
		w.WriteHeader(http.StatusFound)
	}))
	defer srv.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, srv.URL, nil)
	_, _, serr := DoSafe(client, req, 1024)
	if serr == nil || serr.Code != "redirect-invalid" {
		t.Fatalf("serr = %#v", serr)
	}
	if strings.Contains(serr.Diagnostic(), "TOPSECRET") || strings.Contains(serr.Error(), "TOPSECRET") {
		t.Fatalf("secret leaked: %v", serr)
	}
}

func TestSafeClientStripsRefererOnRedirect(t *testing.T) {
	var referer atomic.Value
	dest := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		referer.Store(r.Header.Get("Referer"))
		_, _ = io.WriteString(w, "ok")
	}))
	defer dest.Close()
	origin := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, dest.URL+"/asset", http.StatusFound)
	}))
	defer origin.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(true, "127.0.0.1"), origin.Client().Transport)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, origin.URL+"/start?sig=TOPSECRET", nil)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if got, _ := referer.Load().(string); got != "" {
		t.Fatalf("Referer leaked on redirect: %q", got)
	}
}

func TestDoSafeResponseTooLarge(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, strings.Repeat("x", 100))
	}))
	defer srv.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, srv.URL, nil)
	_, _, serr := DoSafe(client, req, 10)
	if serr == nil || serr.Code != "response-too-large" {
		t.Fatalf("serr = %#v", serr)
	}
}

func TestDoSafeStreamResponseTooLarge(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, strings.Repeat("x", 100))
	}))
	defer srv.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, srv.URL, nil)
	var sink strings.Builder
	n, serr := DoSafeStream(client, req, 10, &sink)
	if serr == nil || serr.Code != "response-too-large" || n > 10 {
		t.Fatalf("n = %d, serr = %#v", n, serr)
	}
}

func TestDoSafeStreamRejectsNon200BeforeWriting(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, "error-body")
	}))
	defer srv.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, srv.URL, nil)
	var sink strings.Builder
	n, serr := DoSafeStream(client, req, 1024, &sink)
	if serr == nil || serr.Code != "http-status" || serr.HTTPStatus != http.StatusInternalServerError {
		t.Fatalf("serr = %#v", serr)
	}
	if n != 0 || sink.Len() != 0 {
		t.Fatalf("non-200 wrote %d bytes (%q) to dst", n, sink.String())
	}
}

type boundaryErrBody struct {
	data []byte
	pos  int
	err  error
}

func (b *boundaryErrBody) Read(p []byte) (int, error) {
	if b.pos < len(b.data) {
		n := copy(p, b.data[b.pos:])
		b.pos += n
		return n, nil
	}
	return 0, b.err
}

func (b *boundaryErrBody) Close() error { return nil }

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestDoSafeStreamExactCapBoundary(t *testing.T) {
	t.Run("exact cap with EOF succeeds", func(t *testing.T) {
		payload := "exact-16-bytes!!"
		rt := roundTripFunc(func(_ *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Body:       &boundaryErrBody{data: []byte(payload), err: io.EOF},
			}, nil
		})
		client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), rt)
		req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, "http://127.0.0.1/bin", nil)
		var sink strings.Builder
		n, serr := DoSafeStream(client, req, int64(len(payload)), &sink)
		if serr != nil || n != len(payload) || sink.String() != payload {
			t.Fatalf("n = %d, serr = %#v, sink = %q", n, serr, sink.String())
		}
	})
	t.Run("exact cap with non-EOF error fails", func(t *testing.T) {
		payload := "exact-16-bytes!!"
		rt := roundTripFunc(func(_ *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Body:       &boundaryErrBody{data: []byte(payload), err: io.ErrUnexpectedEOF},
			}, nil
		})
		client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), rt)
		req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, "http://127.0.0.1/bin", nil)
		var sink strings.Builder
		n, serr := DoSafeStream(client, req, int64(len(payload)), &sink)
		if serr == nil || serr.Code != "request-failed" || n != len(payload) {
			t.Fatalf("n = %d, serr = %#v", n, serr)
		}
	})
	t.Run("exact cap with deadline exceeded classifies timeout", func(t *testing.T) {
		payload := "exact-16-bytes!!"
		rt := roundTripFunc(func(_ *http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Body:       &boundaryErrBody{data: []byte(payload), err: context.DeadlineExceeded},
			}, nil
		})
		client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), rt)
		req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, "http://127.0.0.1/bin", nil)
		var sink strings.Builder
		_, serr := DoSafeStream(client, req, int64(len(payload)), &sink)
		if serr == nil || serr.Code != "network-timeout" {
			t.Fatalf("serr = %#v", serr)
		}
	})
}

func TestDoSafetPostRedirectTransferFailure(t *testing.T) {
	dest := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "500")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("short"))
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		conn, _, err := w.(http.Hijacker).Hijack()
		if err == nil {
			_ = conn.Close()
		}
	}))
	defer dest.Close()
	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, dest.URL, http.StatusFound)
	}))
	defer origin.Close()
	client := NewSafeHTTPClient(2*time.Second, policyWith(false, "127.0.0.1"), nil)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, origin.URL+"/signed?sig=TOPSECRET", nil)
	_, _, serr := DoSafe(client, req, 1024)
	if serr == nil {
		t.Fatal("expected a transfer failure")
	}
	if strings.Contains(serr.Diagnostic(), "TOPSECRET") {
		t.Fatalf("secret leaked: %v", serr)
	}
	if serr.Code != "download-failed" && serr.Code != "invalid-response" {
		t.Fatalf("code = %q", serr.Code)
	}
}

func TestClassifyNetError(t *testing.T) {
	if got := ClassifyNetError(context.DeadlineExceeded); got == nil || got.Code != "network-timeout" {
		t.Fatalf("deadline: %#v", got)
	}
	var timeoutErr net.Error = timeoutError{}
	if got := ClassifyNetError(timeoutErr); got == nil || got.Code != "network-timeout" {
		t.Fatalf("timeout: %#v", got)
	}
	original := &SafeError{Code: "redirect-blocked"}
	if got := ClassifyNetError(original); got != original {
		t.Fatalf("SafeError not preserved: %#v", got)
	}
	plain := errors.New("boom")
	if got := ClassifyNetError(plain); got == nil || got.Code != "request-failed" {
		t.Fatalf("plain: %#v", got)
	}
}

type timeoutError struct{}

func (timeoutError) Error() string   { return "timeout" }
func (timeoutError) Timeout() bool   { return true }
func (timeoutError) Temporary() bool { return true }
