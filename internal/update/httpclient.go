package update

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// SafeError is a network failure reduced to a fixed code. It never carries raw
// URL, Location, or transport text, so it is safe to surface in CLI output,
// JSON envelopes, API responses, and logs.
type SafeError struct {
	Code       string
	HTTPStatus int
}

func (e *SafeError) Error() string { return e.Diagnostic() }

// Diagnostic renders only the fixed code (plus the numeric status for
// http-status), never interpolating transport or redirect details.
func (e *SafeError) Diagnostic() string {
	switch e.Code {
	case "":
		return "request-failed"
	case "http-status":
		if e.HTTPStatus > 0 {
			return fmt.Sprintf("http-status %d", e.HTTPStatus)
		}
		return "http-status"
	default:
		return e.Code
	}
}

// URLPolicy constrains every request and redirect hop.
type URLPolicy struct {
	RequireHTTPS bool
	AllowedHosts map[string]struct{}
}

var (
	// GitHubMetaHosts is the checker's GitHub metadata host set.
	GitHubMetaHosts = []string{"api.github.com", "github.com"}
	// NPMHosts is the checker's npm metadata host set.
	NPMHosts = []string{"registry.npmjs.org"}
	// GitHubReleaseHosts is the updater's release metadata and asset host set.
	GitHubReleaseHosts = []string{"api.github.com", "github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"}
)

// Policy builds a URLPolicy from a host allowlist.
func Policy(requireHTTPS bool, hosts []string) URLPolicy {
	set := make(map[string]struct{}, len(hosts))
	for _, host := range hosts {
		set[strings.ToLower(host)] = struct{}{}
	}
	return URLPolicy{RequireHTTPS: requireHTTPS, AllowedHosts: set}
}

// ValidateURL enforces scheme, userinfo, and host allowlist rules.
func ValidateURL(raw string, policy URLPolicy) (*url.URL, *SafeError) {
	parsed, err := url.Parse(raw)
	if err != nil || parsed.Host == "" {
		return nil, &SafeError{Code: "request-failed"}
	}
	if parsed.User != nil {
		return nil, &SafeError{Code: "request-failed"}
	}
	if policy.RequireHTTPS && parsed.Scheme != "https" {
		return nil, &SafeError{Code: "request-failed"}
	}
	if parsed.Scheme != "https" && parsed.Scheme != "http" {
		return nil, &SafeError{Code: "request-failed"}
	}
	host := strings.ToLower(parsed.Hostname())
	if host == "" {
		return nil, &SafeError{Code: "request-failed"}
	}
	if _, ok := policy.AllowedHosts[host]; !ok {
		return nil, &SafeError{Code: "request-failed"}
	}
	return parsed, nil
}

// NewSafeHTTPClient wraps baseTransport (nil selects http.DefaultTransport)
// with URL validation on every request and redirect hop, a 5-hop redirect cap,
// and Referer stripping on every redirect.
func NewSafeHTTPClient(timeout time.Duration, policy URLPolicy, baseTransport http.RoundTripper) *http.Client {
	if baseTransport == nil {
		baseTransport = http.DefaultTransport
	}
	return &http.Client{
		Timeout:   timeout,
		Transport: &safeTransport{base: baseTransport, policy: policy},
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 5 {
				return &SafeError{Code: "redirect-blocked"}
			}
			req.Header.Del("Referer")
			if _, serr := ValidateURL(req.URL.String(), policy); serr != nil {
				return &SafeError{Code: "redirect-blocked", HTTPStatus: serr.HTTPStatus}
			}
			return nil
		},
	}
}

type safeTransport struct {
	base   http.RoundTripper
	policy URLPolicy
}

func (t *safeTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.URL == nil {
		return nil, &SafeError{Code: "request-failed"}
	}
	if _, serr := ValidateURL(req.URL.String(), t.policy); serr != nil {
		return nil, serr
	}
	return t.base.RoundTrip(req)
}

// ReadLimitedBody reads at most maxBytes, failing with response-too-large when
// the response carries more.
func ReadLimitedBody(r io.Reader, maxBytes int64) ([]byte, *SafeError) {
	data, err := io.ReadAll(io.LimitReader(r, maxBytes+1))
	if err != nil {
		return nil, classifyNetError(err, "download-failed")
	}
	if int64(len(data)) > maxBytes {
		return nil, &SafeError{Code: "response-too-large"}
	}
	return data, nil
}

// DoSafe performs the request and reads a bounded body, returning only fixed
// error-code diagnostics.
func DoSafe(client *http.Client, req *http.Request, maxBytes int64) ([]byte, int, *SafeError) {
	resp, err := client.Do(req)
	if err != nil {
		return nil, 0, ClassifyNetError(err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, serr := ReadLimitedBody(resp.Body, maxBytes)
	if serr != nil {
		serr.HTTPStatus = resp.StatusCode
		return nil, resp.StatusCode, serr
	}
	return body, resp.StatusCode, nil
}

// DoSafeStream streams a bounded body into dst, never writing more than
// maxBytes and never letting raw transport errors escape.
func DoSafeStream(client *http.Client, req *http.Request, maxBytes int64, dst io.Writer) (int, *SafeError) {
	resp, err := client.Do(req)
	if err != nil {
		return 0, ClassifyNetError(err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return 0, &SafeError{Code: "http-status", HTTPStatus: resp.StatusCode}
	}
	written, err := io.Copy(dst, io.LimitReader(resp.Body, maxBytes))
	if err != nil {
		return int(written), classifyNetError(err, "download-failed")
	}
	var probe [1]byte
	var n int
	var readErr error
	for range 16 {
		n, readErr = resp.Body.Read(probe[:])
		if n > 0 || readErr != nil {
			break
		}
	}
	if n > 0 {
		return int(written), &SafeError{Code: "response-too-large"}
	}
	if errors.Is(readErr, io.EOF) {
		return int(written), nil
	}
	if readErr != nil {
		return int(written), ClassifyNetError(readErr)
	}
	return int(written), &SafeError{Code: "download-failed"}
}

// ClassifyNetError reduces any transport error to a fixed code.
func ClassifyNetError(err error) *SafeError {
	return classifyNetError(err, "request-failed")
}

func classifyNetError(err error, fallback string) *SafeError {
	var serr *SafeError
	if errors.As(err, &serr) {
		return serr
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return &SafeError{Code: "network-timeout"}
	}
	var nerr net.Error
	if errors.As(err, &nerr) && nerr.Timeout() {
		return &SafeError{Code: "network-timeout"}
	}
	// net/http embeds the raw Location header in its redirect parse error; this
	// inspection is internal only and never returned to callers.
	if err != nil && strings.Contains(err.Error(), "failed to parse Location header") {
		return &SafeError{Code: "redirect-invalid"}
	}
	return &SafeError{Code: fallback}
}
