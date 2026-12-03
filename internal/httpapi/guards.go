package httpapi

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"strconv"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	smallJSONCap    = 64 * 1024
	cockpitWriteCap = 192 * 1024
	rulesContentCap = 256 * 1024
	rulesBodyCap    = 256*1024 + 4096
)

// noStoreMiddleware applies the shared headers to every response.
func noStoreMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		next.ServeHTTP(w, r)
	})
}

// requireSameOrigin mirrors src/server/api.ts: absent, "same-origin" and
// "none" pass; everything else is blocked with HTTP 200.
func requireSameOrigin(w http.ResponseWriter, r *http.Request) bool {
	fetchSite := r.Header.Get("Sec-Fetch-Site")
	if fetchSite != "" && fetchSite != "same-origin" && fetchSite != "none" {
		writeErr(w, http.StatusOK, "cross-site request blocked")
		return false
	}
	return true
}

// readBodyCapped enforces the byte cap (fast path on Content-Length, then a
// bounded read) and maps every failure to the house error strings.
func readBodyCapped(r *http.Request, maxBytes int64) ([]byte, string) {
	if r.ContentLength > maxBytes {
		return nil, "request too large"
	}
	if r.Body == nil {
		return []byte{}, ""
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, maxBytes+1))
	if err != nil {
		return nil, "could not read request body"
	}
	if int64(len(body)) > maxBytes {
		return nil, "request too large"
	}
	return body, ""
}

// readJSONCapped reads a capped body and requires exactly one valid JSON
// value; an empty body parses as "{}".
func readJSONCapped(r *http.Request, maxBytes int64) (json.RawMessage, string) {
	body, msg := readBodyCapped(r, maxBytes)
	if msg != "" {
		return nil, msg
	}
	if len(body) == 0 {
		return json.RawMessage("{}"), ""
	}
	dec := json.NewDecoder(bytes.NewReader(body))
	var raw json.RawMessage
	if err := dec.Decode(&raw); err != nil {
		return nil, "invalid JSON"
	}
	var extra any
	if err := dec.Decode(&extra); !errors.Is(err, io.EOF) {
		return nil, "invalid JSON"
	}
	return raw, ""
}

// parsePlainObject accepts only a JSON object (null, arrays and primitives are
// rejected), mirroring the typeof/Array.isArray preamble.
func parsePlainObject(raw json.RawMessage) (map[string]json.RawMessage, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, false
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &obj); err != nil {
		return nil, false
	}
	return obj, true
}

// readJSONObject is the shared preamble: origin check, capped read, then
// "body is a plain object".
func readJSONObject(w http.ResponseWriter, r *http.Request, maxBytes int64) (map[string]json.RawMessage, bool) {
	if !requireSameOrigin(w, r) {
		return nil, false
	}
	raw, msg := readJSONCapped(r, maxBytes)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return nil, false
	}
	obj, ok := parsePlainObject(raw)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return nil, false
	}
	return obj, true
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	payload, err := json.Marshal(v)
	if err != nil {
		payload = []byte(`{"ok":false,"error":"serialization failed"}`)
		status = http.StatusOK
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(payload)
}

func writeOK[T any](w http.ResponseWriter, data T) {
	writeJSON(w, http.StatusOK, core.OkEnvelope(data))
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, core.ErrEnvelope(msg))
}

// writeCollectorErr preserves the error contract: unexpected failures are a
// visible 200 {ok:false} warning, never a 5xx.
func writeCollectorErr(w http.ResponseWriter, err error) {
	writeErr(w, http.StatusOK, core.RedactSecrets(err.Error()))
}

func writeRules500(w http.ResponseWriter, err error) {
	writeErr(w, http.StatusInternalServerError, core.RedactSecrets(err.Error()))
}

func decodeStrictString(raw json.RawMessage) (string, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '"' {
		return "", false
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err != nil {
		return "", false
	}
	return s, true
}

func decodeStrictBool(raw json.RawMessage) (bool, bool) {
	switch string(bytes.TrimSpace(raw)) {
	case "true":
		return true, true
	case "false":
		return false, true
	}
	return false, false
}

// decodeStrictSafeInt accepts integral JSON numbers within the JS safe integer
// range; booleans, strings, nulls and fractional numbers never coerce.
func decodeStrictSafeInt(raw json.RawMessage) (int, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || !(trimmed[0] == '-' || (trimmed[0] >= '0' && trimmed[0] <= '9')) {
		return 0, false
	}
	var number json.Number
	if err := json.Unmarshal(trimmed, &number); err != nil {
		return 0, false
	}
	f, err := strconv.ParseFloat(string(number), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || math.Trunc(f) != f {
		return 0, false
	}
	if math.Abs(f) > 9007199254740991 {
		return 0, false
	}
	return int(f), true
}
