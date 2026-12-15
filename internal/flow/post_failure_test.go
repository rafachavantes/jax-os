package flow

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
	"testing"
	"time"
)

const (
	postFailureSecretToken = "tok-SECRET-9f3a"
	postFailureSecretPass  = "pass-SECRET-1c2d"
	postFailureSecretPath  = "path-SECRET-7e8f"
	postFailureSecretQuery = "query-SECRET-4a5b"
	postFailureSecretFrag  = "frag-SECRET-6c7d"
)

type testTimeoutError struct{ message string }

func (e testTimeoutError) Error() string   { return e.message }
func (e testTimeoutError) Timeout() bool   { return true }
func (e testTimeoutError) Temporary() bool { return false }

func assertNoPostFailureSecrets(t *testing.T, where, text string, secrets ...string) {
	t.Helper()
	for _, secret := range secrets {
		if strings.Contains(text, secret) {
			t.Fatalf("%s leaked %q: %q", where, secret, text)
		}
	}
}

type postTransportCase struct {
	name       string
	eventsURL  string
	wantTarget string
	wantKind   string
	cause      error
	secrets    []string
}

func postTransportCases() []postTransportCase {
	return []postTransportCase{
		{
			name:       "safe origin",
			eventsURL:  "http://127.0.0.1:3100/api/workflow/events",
			wantTarget: "http://127.0.0.1:3100/api/workflow/events",
			wantKind:   "connection-refused",
			cause:      fmt.Errorf("dial failed token=%s\ninjected-line: %w", postFailureSecretToken, syscall.ECONNREFUSED),
		},
		{
			name:       "secret bearing url",
			eventsURL:  "http://user:" + postFailureSecretPass + "@127.0.0.1:3100/" + postFailureSecretPath + "?token=" + postFailureSecretQuery + "#" + postFailureSecretFrag,
			wantTarget: "http://127.0.0.1:3100/<redacted>",
			wantKind:   "timeout",
			cause:      fmt.Errorf("secret raw %s\ninjected-line: %w", postFailureSecretToken, context.DeadlineExceeded),
			secrets:    []string{postFailureSecretPass, postFailureSecretPath, postFailureSecretQuery, postFailureSecretFrag},
		},
	}
}

func stubPostOnce(t *testing.T, e *Env, status int, decoded map[string]any, err error) {
	t.Helper()
	calls := 0
	e.Post = func(string, any) (int, map[string]any, error) {
		calls++
		return status, decoded, err
	}
	t.Cleanup(func() {
		if calls != 1 {
			t.Errorf("post calls = %d, want 1", calls)
		}
	})
}

func stubPostTransport(t *testing.T, e *Env, tc postTransportCase) {
	t.Helper()
	e.EventsURL = tc.eventsURL
	stubPostOnce(t, e, 0, nil, tc.cause)
}

func TestPostFailureFormatterGolden(t *testing.T) {
	e, out, errb := testEnv(t)
	transportErr := newWorkflowPostError("http://127.0.0.1:3100/api/workflow/events", 5001*time.Millisecond, context.DeadlineExceeded)
	code := failRefusal(e, e.hubRefusal(transportErr))
	if code != REFUSED {
		t.Fatalf("code = %d, want %d", code, REFUSED)
	}
	want := "hub-unreachable\nhint: POST http://127.0.0.1:3100/api/workflow/events elapsed_ms=5001 kind=timeout\n"
	if errb.String() != want {
		t.Fatalf("stderr = %q, want %q", errb.String(), want)
	}
	if out.String() != "" {
		t.Fatalf("stdout = %q, want empty", out.String())
	}
}

func TestPostFailurePostEventTransportKinds(t *testing.T) {
	cases := []struct {
		name  string
		cause error
		kind  string
	}{
		{"wrapped deadline", fmt.Errorf("post failed: %w", context.DeadlineExceeded), "timeout"},
		{"wrapped net timeout", fmt.Errorf("post timed out: %w", testTimeoutError{"secret-timeout\ninjected"}), "timeout"},
		{"wrapped refused", fmt.Errorf("dial failed: %w", syscall.ECONNREFUSED), "connection-refused"},
		{"wrapped canceled", fmt.Errorf("post canceled: %w", context.Canceled), "other"},
		{"arbitrary secret and newline", errors.New("boom token=" + postFailureSecretToken + "\ninjected-line"), "other"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, out, errb := testEnv(t)
			e.EventsURL = "http://127.0.0.1:3100/api/workflow/events"
			stubPostOnce(t, e, 0, nil, tc.cause)
			_, err := e.PostEvent(map[string]any{"type": "run-started"})
			if err == nil {
				t.Fatal("PostEvent accepted a transport failure")
			}
			if !errors.Is(err, tc.cause) {
				t.Fatalf("errors.Is(%v, cause) = false", err)
			}
			var transport *workflowPostError
			if !errors.As(err, &transport) {
				t.Fatalf("error %T is not a workflowPostError", err)
			}
			if transport.Unwrap() != tc.cause {
				t.Fatalf("Unwrap = %v, want original cause", transport.Unwrap())
			}
			if tc.kind == "timeout" {
				var netErr net.Error
				if !errors.As(err, &netErr) || !netErr.Timeout() {
					t.Fatalf("errors.As net.Error timeout failed for %v", err)
				}
			}
			assertTransportRefusal(t, e, out, errb, e.hubRefusal(err), "http://127.0.0.1:3100/api/workflow/events", tc.kind, "secret-timeout")
			if out.String() != "" {
				t.Fatalf("stdout = %q, want empty", out.String())
			}
			assertNoPostFailureSecrets(t, "transport error", err.Error(), postFailureSecretToken, "injected-line", "secret-timeout")
		})
	}
}

func TestPostFailureTargetSanitization(t *testing.T) {
	longPath := strings.Repeat("a", 200)
	overlongHost := strings.Repeat("a", 102) + ".example:3100"
	limitHost := strings.Repeat("a", 101)
	overLimitHost := strings.Repeat("a", 102)
	cases := []struct {
		name    string
		raw     string
		want    string
		secrets []string
	}{
		{"allowed events", "http://127.0.0.1:3100/api/workflow/events", "http://127.0.0.1:3100/api/workflow/events", nil},
		{"allowed restore over https", "https://hub.example:8443/api/workflow/checkpoints/restore", "https://hub.example:8443/api/workflow/checkpoints/restore", nil},
		{"ipv6 with port", "http://[::1]:3100/api/workflow/events", "http://[::1]:3100/api/workflow/events", nil},
		{"ipv6 without port", "http://[2001:db8::1]/api/workflow/checkpoints/restore", "http://[2001:db8::1]/api/workflow/checkpoints/restore", nil},
		{
			"userinfo query fragment",
			"http://user:" + postFailureSecretPass + "@127.0.0.1:3100/api/workflow/events?token=" + postFailureSecretQuery + "#" + postFailureSecretFrag,
			"http://127.0.0.1:3100/api/workflow/events",
			[]string{postFailureSecretPass, postFailureSecretQuery, postFailureSecretFrag},
		},
		{"encoded path alias", "http://127.0.0.1:3100/api/workflow/%65vents", "http://127.0.0.1:3100/<redacted>", []string{"%65vents"}},
		{"encoded traversal suffix", "http://127.0.0.1:3100/api/workflow/events%2f..%2f" + postFailureSecretPath, "http://127.0.0.1:3100/<redacted>", []string{postFailureSecretPath}},
		{
			"unknown secret path",
			"http://127.0.0.1:3100/" + postFailureSecretPath + "?token=" + postFailureSecretQuery + "#" + postFailureSecretFrag,
			"http://127.0.0.1:3100/<redacted>",
			[]string{postFailureSecretPath, postFailureSecretQuery, postFailureSecretFrag},
		},
		{"user prefix before allowed path", "http://127.0.0.1:3100/x/api/workflow/events", "http://127.0.0.1:3100/<redacted>", nil},
		{"user suffix after allowed path", "http://127.0.0.1:3100/api/workflow/events/extra", "http://127.0.0.1:3100/<redacted>", nil},
		{"invalid escape", "http://127.0.0.1:3100/api/workflow/%zz", "<redacted>", nil},
		{"missing origin", "/api/workflow/events", "<redacted>", nil},
		{"scheme relative", "//127.0.0.1:3100/api/workflow/events", "<redacted>", nil},
		{"empty hostname", "http:///api/workflow/events", "<redacted>", nil},
		{"non-http scheme", "ftp://127.0.0.1:3100/api/workflow/events", "<redacted>", nil},
		{"file scheme", "file:///api/workflow/events", "<redacted>", nil},
		{"javascript scheme", "javascript:alert(1)", "<redacted>", nil},
		{"invalid port", "http://127.0.0.1:abc/api/workflow/events", "<redacted>", nil},
		{"control newline", "http://127.0.0.1:3100/api/workflow/events\n" + postFailureSecretToken, "<redacted>", []string{postFailureSecretToken}},
		{"control carriage return", "http://127.0.0.1:3100/api/workflow/events\r" + postFailureSecretToken, "<redacted>", []string{postFailureSecretToken}},
		{"control tab", "http://127.0.0.1:3100/api/workflow/events\tx", "<redacted>", nil},
		{"control encoded in path", "http://127.0.0.1:3100/api/workflow/events%09", "http://127.0.0.1:3100/<redacted>", nil},
		{"overlong unknown path", "http://127.0.0.1:3100/" + longPath + "?token=" + postFailureSecretQuery, "http://127.0.0.1:3100/<redacted>", []string{longPath, postFailureSecretQuery}},
		{"overlong host", "http://" + overlongHost + "/api/workflow/events", "<redacted>", []string{overlongHost}},
		{"rendered target at limit", "http://" + limitHost + "/api/workflow/events", "http://" + limitHost + "/api/workflow/events", nil},
		{"rendered target over limit", "http://" + overLimitHost + "/api/workflow/events", "<redacted>", []string{overLimitHost}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, out, errb := testEnv(t)
			transportErr := newWorkflowPostError(tc.raw, time.Second, fmt.Errorf("raw failure %s\nsecond line", postFailureSecretToken))
			code := failRefusal(e, e.hubRefusal(transportErr))
			if code != REFUSED {
				t.Fatalf("code = %d, want %d", code, REFUSED)
			}
			want := "hub-unreachable\nhint: POST " + tc.want + " elapsed_ms=1000 kind=other\n"
			if errb.String() != want {
				t.Fatalf("stderr = %q, want %q", errb.String(), want)
			}
			if out.String() != "" {
				t.Fatalf("stdout = %q, want empty", out.String())
			}
			secrets := append([]string{postFailureSecretToken, "second line"}, tc.secrets...)
			assertNoPostFailureSecrets(t, "stderr", errb.String(), secrets...)
			assertNoPostFailureSecrets(t, "stdout", out.String(), secrets...)
			assertNoPostFailureSecrets(t, "transport error", transportErr.Error(), secrets...)
		})
	}
}

func TestPostFailurePostEventResponses(t *testing.T) {
	t.Run("409 claimed", func(t *testing.T) {
		e, _, _ := testEnv(t)
		e.Post = func(string, any) (int, map[string]any, error) { return 409, nil, nil }
		decoded, err := e.PostEvent(map[string]any{"type": "run-finished"})
		if err != nil || decoded["claimed"] != true {
			t.Fatalf("decoded = %v, err = %v", decoded, err)
		}
	})

	t.Run("non-2xx rejected", func(t *testing.T) {
		e, _, errb := testEnv(t)
		e.Post = func(string, any) (int, map[string]any, error) {
			return 500, map[string]any{"error": "upstream down"}, nil
		}
		_, err := e.PostEvent(map[string]any{"type": "run-finished"})
		var rejected *HubRejected
		if !errors.As(err, &rejected) || rejected.Status != 500 || rejected.Detail != "upstream down" {
			t.Fatalf("err = %#v", err)
		}
		var transport *workflowPostError
		if errors.As(err, &transport) {
			t.Fatal("HubRejected was wrapped as a transport error")
		}
		code := failRefusal(e, e.hubRefusal(err))
		if code != REFUSED || errb.String() != "hub-rejected: 500 upstream down\n" {
			t.Fatalf("code = %d, stderr = %q", code, errb.String())
		}
	})

	t.Run("200 ok false rejected", func(t *testing.T) {
		e, _, _ := testEnv(t)
		e.Post = func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": false, "error": "bad payload"}, nil
		}
		_, err := e.PostEvent(map[string]any{"type": "run-finished"})
		var rejected *HubRejected
		if !errors.As(err, &rejected) || rejected.Status != 200 || rejected.Detail != "bad payload" {
			t.Fatalf("err = %#v", err)
		}
		refusal := e.hubRefusal(err)
		if refusal.Code != "hub-rejected: 200 bad payload" || refusal.Hint != "" {
			t.Fatalf("refusal = %#v", refusal)
		}
	})

	t.Run("successful body", func(t *testing.T) {
		e, _, _ := testEnv(t)
		e.Post = func(string, any) (int, map[string]any, error) {
			return 200, map[string]any{"ok": true, "data": map[string]any{"id": float64(1)}}, nil
		}
		decoded, err := e.PostEvent(map[string]any{"type": "run-finished"})
		if err != nil || decoded["ok"] != true {
			t.Fatalf("decoded = %v, err = %v", decoded, err)
		}
	})

	t.Run("injected HubRejected", func(t *testing.T) {
		e, _, _ := testEnv(t)
		injected := &HubRejected{Status: 503, Detail: "retry-later"}
		calls := 0
		e.Post = func(string, any) (int, map[string]any, error) {
			calls++
			return 0, nil, injected
		}
		_, err := e.PostEvent(map[string]any{"type": "run-finished"})
		if calls != 1 {
			t.Fatalf("calls = %d", calls)
		}
		if err != injected {
			t.Fatalf("err = %#v, want the injected HubRejected", err)
		}
		refusal := e.hubRefusal(err)
		if refusal.Code != "hub-rejected: 503 retry-later" || refusal.Hint != "" {
			t.Fatalf("refusal = %#v", refusal)
		}
	})
}

func TestPostFailureBareRefusalHasNoHint(t *testing.T) {
	e, _, _ := testEnv(t)
	refusal := e.hubRefusal(errors.New("plain error"))
	if refusal.Code != "hub-unreachable" || refusal.Hint != "" {
		t.Fatalf("refusal = %#v", refusal)
	}
}

func TestPostFailureRawPostAndMissionPathUnchanged(t *testing.T) {
	e, _, _ := testEnv(t)
	cause := fmt.Errorf("raw %s\nline: %w", postFailureSecretToken, context.DeadlineExceeded)
	calls := 0
	e.Post = func(string, any) (int, map[string]any, error) {
		calls++
		return 0, nil, cause
	}
	if _, _, err := e.post(e.APIBaseURL+"/api/mission", map[string]any{}); err != cause {
		t.Fatalf("raw post error = %v, want unchanged cause", err)
	}
	if calls != 1 {
		t.Fatalf("raw post calls = %d", calls)
	}
	calls = 0
	_, err := RunMissionStart(e, "name", "goal", []string{"m"}, false)
	refusal, ok := asRefusal(err)
	if !ok || refusal.Code != "mission-hub-unreachable" || refusal.Hint != "" {
		t.Fatalf("mission refusal = %#v", refusal)
	}
	if calls != 1 {
		t.Fatalf("mission post calls = %d", calls)
	}
}

func TestPostFailureWorkerCallbackSanitizedSpool(t *testing.T) {
	e, out, errb := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "control")
	runID := "aaaaaaaaaaaa"
	e.EventsURL = "http://127.0.0.1:3100/api/workflow/events"
	calls := 0
	e.Post = func(string, any) (int, map[string]any, error) {
		calls++
		return 0, nil, fmt.Errorf("dial failed token=%s\nsecond line: %w", postFailureSecretToken, context.DeadlineExceeded)
	}
	event := map[string]any{
		"run_id": runID, "project": "control", "role": "reviewer", "type": "run-finished",
		"payload": map[string]any{"contract_status": "ok", "verdict": "approve"},
	}
	if deliverTerminalEvent(e, repo, runID, event) {
		t.Fatal("deliverTerminalEvent reported success on a failed POST")
	}
	if calls != 1 {
		t.Fatalf("post calls = %d, want 1", calls)
	}
	spool := spoolPath(repo, runID)
	raw, err := os.ReadFile(spool)
	if err != nil {
		t.Fatalf("spool was not retained: %v", err)
	}
	var retained map[string]any
	if err := json.Unmarshal(raw, &retained); err != nil || retained["run_id"] != runID {
		t.Fatalf("spool content = %q, %v", raw, err)
	}
	prefix := "event delivery FAILED: POST http://127.0.0.1:3100/api/workflow/events elapsed_ms="
	if !strings.HasPrefix(out.String(), prefix) || !strings.HasSuffix(out.String(), " kind=timeout\n") {
		t.Fatalf("stdout = %q", out.String())
	}
	if strings.Count(out.String(), "\n") != 1 {
		t.Fatalf("stdout has injected lines: %q", out.String())
	}
	if errb.String() != "" {
		t.Fatalf("stderr = %q", errb.String())
	}
	assertNoPostFailureSecrets(t, "stdout", out.String(), postFailureSecretToken, "second line")
	assertNoPostFailureSecrets(t, "stderr", errb.String(), postFailureSecretToken, "second line")
}

func captureStreams(e *Env) (*bytes.Buffer, *bytes.Buffer) {
	var out, errb bytes.Buffer
	e.Stdout = &out
	e.Stderr = &errb
	return &out, &errb
}

func assertTransportRefusal(t *testing.T, e *Env, out, errb *bytes.Buffer, err error, wantTarget, wantKind string, forbidden ...string) {
	t.Helper()
	refusal, ok := asRefusal(err)
	if !ok {
		t.Fatalf("err = %v, want a refusal", err)
	}
	if refusal.Code != "hub-unreachable" {
		t.Fatalf("code = %q, want hub-unreachable", refusal.Code)
	}
	wantHint := regexp.MustCompile(`^hint: POST ` + regexp.QuoteMeta(wantTarget) + ` elapsed_ms=\d+ kind=` + regexp.QuoteMeta(wantKind) + `$`)
	if !wantHint.MatchString(refusal.Hint) {
		t.Fatalf("hint = %q, want target %q kind %q", refusal.Hint, wantTarget, wantKind)
	}
	if code := failRefusal(e, err); code != REFUSED {
		t.Fatalf("failRefusal code = %d, want %d", code, REFUSED)
	}
	wantStderr := "hub-unreachable\n" + refusal.Hint + "\n"
	if errb.String() != wantStderr {
		t.Fatalf("stderr = %q, want %q", errb.String(), wantStderr)
	}
	for _, secret := range append(forbidden, postFailureSecretToken, "injected-line") {
		if secret == "" {
			continue
		}
		assertNoPostFailureSecrets(t, "stdout", out.String(), secret)
		assertNoPostFailureSecrets(t, "stderr", errb.String(), secret)
		assertNoPostFailureSecrets(t, "hint", refusal.Hint, secret)
	}
}
