package httpapi

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func request(method, target, body string) *http.Request {
	var req *http.Request
	if body == "" {
		req = httptest.NewRequest(method, target, nil)
	} else {
		req = httptest.NewRequest(method, target, strings.NewReader(body))
	}
	return req
}

func decodeBody(t *testing.T, rec *httptest.ResponseRecorder) map[string]any {
	t.Helper()
	var out map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatalf("decode body %q: %v", rec.Body.String(), err)
	}
	return out
}

func TestNoStoreMiddleware(t *testing.T) {
	handler := noStoreMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeOK(w, map[string]any{"x": 1})
	}))
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, request("GET", "/api/anything", ""))
	if got := rec.Header().Get("Cache-Control"); got != "no-store" {
		t.Fatalf("Cache-Control = %q", got)
	}
	if got := rec.Header().Get("Content-Type"); got != "application/json; charset=utf-8" {
		t.Fatalf("Content-Type = %q", got)
	}
}

func TestRequireSameOrigin(t *testing.T) {
	for _, allowed := range []string{"", "same-origin", "none"} {
		rec := httptest.NewRecorder()
		req := request("POST", "/api/x", "")
		if allowed != "" {
			req.Header.Set("Sec-Fetch-Site", allowed)
		}
		if !requireSameOrigin(rec, req) {
			t.Fatalf("%q must be allowed", allowed)
		}
		if rec.Body.Len() != 0 {
			t.Fatalf("%q wrote a body", allowed)
		}
	}
	for _, blocked := range []string{"cross-site", "same-site"} {
		rec := httptest.NewRecorder()
		req := request("POST", "/api/x", "")
		req.Header.Set("Sec-Fetch-Site", blocked)
		if requireSameOrigin(rec, req) {
			t.Fatalf("%q must be blocked", blocked)
		}
		if rec.Code != http.StatusOK {
			t.Fatalf("%q status = %d", blocked, rec.Code)
		}
		body := decodeBody(t, rec)
		if body["ok"] != false || body["error"] != "cross-site request blocked" {
			t.Fatalf("%q body = %v", blocked, body)
		}
	}
}

func TestReadBodyCapped(t *testing.T) {
	const cap = 8

	if _, msg := readBodyCapped(request("POST", "/", "123456789"), cap); msg != "request too large" {
		t.Fatalf("fast-path msg = %q", msg)
	}

	unknown := request("POST", "/", "123456789")
	unknown.ContentLength = -1
	if _, msg := readBodyCapped(unknown, cap); msg != "request too large" {
		t.Fatalf("chunked msg = %q", msg)
	}

	exact := request("POST", "/", "12345678")
	if body, msg := readBodyCapped(exact, cap); msg != "" || string(body) != "12345678" {
		t.Fatalf("exact = %q,%q", body, msg)
	}

	empty := httptest.NewRequest("POST", "/", nil)
	empty.Body = nil
	if body, msg := readBodyCapped(empty, cap); msg != "" || len(body) != 0 {
		t.Fatalf("nil body = %q,%q", body, msg)
	}
}

func TestReadJSONCapped(t *testing.T) {
	raw, msg := readJSONCapped(request("POST", "/", ""), smallJSONCap)
	if msg != "" || string(raw) != "{}" {
		t.Fatalf("empty = %q,%q", raw, msg)
	}
	if _, msg := readJSONCapped(request("POST", "/", "{"), smallJSONCap); msg != "invalid JSON" {
		t.Fatalf("broken msg = %q", msg)
	}
	if _, msg := readJSONCapped(request("POST", "/", `{"a":1}{"b":2}`), smallJSONCap); msg != "invalid JSON" {
		t.Fatalf("trailing msg = %q", msg)
	}
	raw, msg = readJSONCapped(request("POST", "/", ` {"a":1} `), smallJSONCap)
	if msg != "" || string(raw) != `{"a":1}` {
		t.Fatalf("valid = %q,%q", raw, msg)
	}
}

func TestReadJSONObject(t *testing.T) {
	rec := httptest.NewRecorder()
	req := request("POST", "/", `{"a":1}`)
	req.Header.Set("Sec-Fetch-Site", "cross-site")
	if _, ok := readJSONObject(rec, req, smallJSONCap); ok {
		t.Fatal("csrf must be checked first")
	}

	for _, body := range []string{"[]", `"x"`, "1", "true", "null"} {
		rec := httptest.NewRecorder()
		if _, ok := readJSONObject(rec, request("POST", "/", body), smallJSONCap); ok {
			t.Fatalf("%q must be rejected", body)
		}
		decoded := decodeBody(t, rec)
		if decoded["ok"] != false || decoded["error"] != "invalid payload" {
			t.Fatalf("%q body = %v", body, decoded)
		}
	}

	rec = httptest.NewRecorder()
	obj, ok := readJSONObject(rec, request("POST", "/", `{"a":1}`), smallJSONCap)
	if !ok || string(obj["a"]) != "1" {
		t.Fatalf("valid object = %v,%v", obj, ok)
	}

	rec = httptest.NewRecorder()
	if _, ok := readJSONObject(rec, request("POST", "/", ""), smallJSONCap); !ok {
		t.Fatal("empty body must parse as an empty object")
	}
}

func TestWriteCollectorErrRedacts(t *testing.T) {
	cases := []struct {
		input string
		want  string
	}{
		{"service_credential=abcd😀😀", "service_credential=[REDACTED]"},
		{"token\u00a0=\u00a0canary-value", "token=[REDACTED]"},
		{"foo_key=short", "foo_key=short"},
	}
	for _, tc := range cases {
		rec := httptest.NewRecorder()
		writeCollectorErr(rec, errors.New(tc.input))
		if rec.Code != http.StatusOK {
			t.Fatalf("%q status = %d", tc.input, rec.Code)
		}
		body := decodeBody(t, rec)
		if body["ok"] != false || body["error"] != tc.want {
			t.Fatalf("%q body = %v", tc.input, body)
		}
	}
}

func TestWriteRules500Redacts(t *testing.T) {
	rec := httptest.NewRecorder()
	writeRules500(rec, errors.New("boom token=canary-value"))
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d", rec.Code)
	}
	body := decodeBody(t, rec)
	if body["ok"] != false || body["error"] != "boom token=[REDACTED]" {
		t.Fatalf("body = %v", body)
	}
}

func TestStrictDecoders(t *testing.T) {
	if v, ok := decodeStrictString(json.RawMessage(`"x"`)); !ok || v != "x" {
		t.Fatalf("string = %q,%v", v, ok)
	}
	for _, raw := range []string{"1", "true", "null", `["x"]`} {
		if _, ok := decodeStrictString(json.RawMessage(raw)); ok {
			t.Fatalf("string accepted %s", raw)
		}
	}
	if v, ok := decodeStrictBool(json.RawMessage("true")); !ok || !v {
		t.Fatal("true must decode")
	}
	for _, raw := range []string{`"true"`, "1", "null"} {
		if _, ok := decodeStrictBool(json.RawMessage(raw)); ok {
			t.Fatalf("bool accepted %s", raw)
		}
	}
	if v, ok := decodeStrictSafeInt(json.RawMessage("7")); !ok || v != 7 {
		t.Fatalf("int = %d,%v", v, ok)
	}
	if v, ok := decodeStrictSafeInt(json.RawMessage("1e2")); !ok || v != 100 {
		t.Fatalf("exponent int = %d,%v", v, ok)
	}
	for _, raw := range []string{"7.5", `"7"`, "true", "null", "9007199254740992"} {
		if _, ok := decodeStrictSafeInt(json.RawMessage(raw)); ok {
			t.Fatalf("int accepted %s", raw)
		}
	}
}
