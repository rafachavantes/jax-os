package httpapi

import (
	"bytes"
	"compress/gzip"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func gunzipBytes(t *testing.T, raw []byte) string {
	t.Helper()
	gr, err := gzip.NewReader(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("gzip.NewReader: %v", err)
	}
	defer func() { _ = gr.Close() }()
	out, err := io.ReadAll(gr)
	if err != nil {
		t.Fatalf("gunzip read: %v", err)
	}
	return string(out)
}

func countVaryToken(headers []string, token string) int {
	count := 0
	for _, h := range headers {
		for _, part := range strings.Split(h, ",") {
			if strings.EqualFold(strings.TrimSpace(part), token) {
				count++
			}
		}
	}
	return count
}

func TestAcceptsGzipNegotiation(t *testing.T) {
	cases := []struct {
		name    string
		headers []string
		want    bool
	}{
		{name: "absent", headers: nil, want: false},
		{name: "plain gzip", headers: []string{"gzip"}, want: true},
		{name: "multi coding", headers: []string{"deflate, gzip, br"}, want: true},
		{name: "case insensitive with q", headers: []string{"GZIP;q=0.5"}, want: true},
		{name: "explicit zero", headers: []string{"gzip;q=0"}, want: false},
		{name: "explicit zero float", headers: []string{"gzip;q=0.0"}, want: false},
		{name: "explicit zero overrides wildcard", headers: []string{"gzip;q=0, *;q=1"}, want: false},
		{name: "wildcard q=1", headers: []string{"*;q=1"}, want: true},
		{name: "wildcard bare", headers: []string{"*"}, want: true},
		{name: "wildcard q=0", headers: []string{"*;q=0"}, want: false},
		{name: "malformed q rejected", headers: []string{"gzip;q=notanumber"}, want: false},
		{name: "q above 1 rejected (int)", headers: []string{"gzip;q=2"}, want: false},
		{name: "q above 1 rejected (float)", headers: []string{"gzip;q=1.5"}, want: false},
		{name: "multiple header lines", headers: []string{"deflate", "gzip"}, want: true},
	}
	for _, tc := range cases {
		if got := acceptsGzip(tc.headers); got != tc.want {
			t.Errorf("%s (%v): got %v, want %v", tc.name, tc.headers, got, tc.want)
		}
	}
}

func TestGzipMiddlewareCompressesEligibleTypesAndStripsUncompressedLength(t *testing.T) {
	payload := strings.Repeat(`{"hello":"world","n":12345}`, 64)
	cases := []struct {
		name        string
		contentType string
	}{
		{name: "json", contentType: "application/json; charset=utf-8"},
		{name: "html", contentType: "text/html; charset=utf-8"},
		{name: "js", contentType: "text/javascript; charset=utf-8"},
		{name: "app-js", contentType: "application/javascript"},
		{name: "css", contentType: "text/css; charset=utf-8"},
		{name: "svg", contentType: "image/svg+xml"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := gzipMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", tc.contentType)
				w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
				w.Header().Set("Accept-Ranges", "bytes")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(payload))
			}))

			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodGet, "/test", nil)
			req.Header.Set("Accept-Encoding", "gzip")
			h.ServeHTTP(rec, req)

			if got := rec.Header().Get("Content-Encoding"); got != "gzip" {
				t.Fatalf("Content-Encoding = %q, want gzip", got)
			}
			if got := countVaryToken(rec.Header().Values("Vary"), "Accept-Encoding"); got != 1 {
				t.Fatalf("Vary = %v, want single Accept-Encoding", rec.Header().Values("Vary"))
			}
			if got := rec.Header().Get("Content-Length"); got != "" {
				t.Fatalf("Content-Length = %q, want deleted", got)
			}
			if got := rec.Header().Get("Accept-Ranges"); got != "" {
				t.Fatalf("Accept-Ranges = %q, want deleted", got)
			}
			if rec.Body.Len() >= len(payload) {
				t.Fatalf("compressed len %d >= uncompressed len %d", rec.Body.Len(), len(payload))
			}
			if got := gunzipBytes(t, rec.Body.Bytes()); got != payload {
				t.Fatalf("gunzipped mismatch (len %d vs %d)", len(got), len(payload))
			}

			// Verify over real HTTP transport that any transport-supplied Content-Length
			// equals the compressed byte length, never the uncompressed length.
			srv := httptest.NewServer(h)
			defer srv.Close()
			client := &http.Client{Transport: &http.Transport{DisableCompression: true}}
			httpReq, err := http.NewRequest(http.MethodGet, srv.URL+"/test", nil)
			if err != nil {
				t.Fatal(err)
			}
			httpReq.Header.Set("Accept-Encoding", "gzip")
			resp, err := client.Do(httpReq)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = resp.Body.Close() }()
			raw, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatal(err)
			}
			if resp.Header.Get("Content-Encoding") != "gzip" {
				t.Fatalf("transport Content-Encoding = %q", resp.Header.Get("Content-Encoding"))
			}
			if cl := resp.Header.Get("Content-Length"); cl != "" {
				n, err := strconv.Atoi(cl)
				if err != nil || n != len(raw) || n == len(payload) {
					t.Fatalf("transport Content-Length = %q (raw=%d, uncompressed=%d)", cl, len(raw), len(payload))
				}
			}
			if got := gunzipBytes(t, raw); got != payload {
				t.Fatalf("transport gunzipped mismatch")
			}
		})
	}
}

func TestGzipMiddlewareIdentityAndNotModifiedVary(t *testing.T) {
	env := newSPAEnv(t)

	// 1. Identity request (no Accept-Encoding) for a compressible response gets uncompressed bytes + Vary.
	rec := env.do(t, http.MethodGet, "/assets/app-abc.js", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if got := rec.Header().Get("Content-Encoding"); got != "" {
		t.Fatalf("identity Content-Encoding = %q, want empty", got)
	}
	if got := countVaryToken(rec.Header().Values("Vary"), "Accept-Encoding"); got != 1 {
		t.Fatalf("identity Vary = %v, want single Accept-Encoding", rec.Header().Values("Vary"))
	}
	if got := rec.Body.String(); got != "console.log('app')" {
		t.Fatalf("identity body = %q", got)
	}

	// 2. 304 Not Modified on an eligible SPA asset emits Vary: Accept-Encoding without Content-Encoding or duplicate Vary.
	lastMod := rec.Header().Get("Last-Modified")
	if lastMod == "" {
		t.Fatalf("expected Last-Modified on SPA asset")
	}
	rec304 := env.do(t, http.MethodGet, "/assets/app-abc.js", "", map[string]string{
		"Accept-Encoding":   "gzip",
		"If-Modified-Since": lastMod,
	})
	if rec304.Code != http.StatusNotModified {
		t.Fatalf("304 status = %d", rec304.Code)
	}
	if got := rec304.Header().Get("Content-Encoding"); got != "" {
		t.Fatalf("304 Content-Encoding = %q, want empty", got)
	}
	if got := countVaryToken(rec304.Header().Values("Vary"), "Accept-Encoding"); got != 1 {
		t.Fatalf("304 Vary = %v, want single Accept-Encoding", rec304.Header().Values("Vary"))
	}
	if rec304.Body.Len() != 0 {
		t.Fatalf("304 body len = %d, want 0", rec304.Body.Len())
	}

	// 3. Handler pre-setting Vary: Accept-Encoding does not get a duplicate entry.
	h := gzipMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Vary", "Origin, Accept-Encoding")
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	dupRec := httptest.NewRecorder()
	dupReq := httptest.NewRequest(http.MethodGet, "/dup", nil)
	dupReq.Header.Set("Accept-Encoding", "gzip")
	h.ServeHTTP(dupRec, dupReq)
	if got := countVaryToken(dupRec.Header().Values("Vary"), "Accept-Encoding"); got != 1 {
		t.Fatalf("duplicate Vary = %v", dupRec.Header().Values("Vary"))
	}
}

func TestGzipMiddlewareBypassesAndEmptyBody(t *testing.T) {
	env := newSPAEnv(t)

	// HEAD bypass
	headRec := env.do(t, http.MethodHead, "/assets/app-abc.js", "", map[string]string{"Accept-Encoding": "gzip"})
	if headRec.Code != http.StatusOK || headRec.Header().Get("Content-Encoding") != "" || headRec.Body.Len() != 0 {
		t.Fatalf("HEAD = code:%d ce:%q len:%d", headRec.Code, headRec.Header().Get("Content-Encoding"), headRec.Body.Len())
	}

	// Range bypass (206 Partial Content)
	rangeRec := env.do(t, http.MethodGet, "/assets/app-abc.js", "", map[string]string{
		"Accept-Encoding": "gzip",
		"Range":           "bytes=0-4",
	})
	if rangeRec.Code != http.StatusPartialContent || rangeRec.Header().Get("Content-Encoding") != "" || rangeRec.Body.String() != "conso" {
		t.Fatalf("Range = code:%d ce:%q body:%q", rangeRec.Code, rangeRec.Header().Get("Content-Encoding"), rangeRec.Body.String())
	}

	// Binary/image MIME bypass (.woff2, .ico, image/png)
	for _, asset := range []string{"/assets/font.woff2", "/assets/favicon.ico"} {
		binRec := env.do(t, http.MethodGet, asset, "", map[string]string{"Accept-Encoding": "gzip"})
		if binRec.Code != http.StatusOK || binRec.Header().Get("Content-Encoding") != "" {
			t.Fatalf("%s = code:%d ce:%q", asset, binRec.Code, binRec.Header().Get("Content-Encoding"))
		}
		if got := countVaryToken(binRec.Header().Values("Vary"), "Accept-Encoding"); got != 0 {
			t.Fatalf("%s binary Vary = %v, want none", asset, binRec.Header().Values("Vary"))
		}
	}
	hPNG := gzipMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "image/png")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("pngbytes"))
	}))
	recPNG := httptest.NewRecorder()
	reqPNG := httptest.NewRequest(http.MethodGet, "/img.png", nil)
	reqPNG.Header.Set("Accept-Encoding", "gzip")
	hPNG.ServeHTTP(recPNG, reqPNG)
	if recPNG.Header().Get("Content-Encoding") != "" || countVaryToken(recPNG.Header().Values("Vary"), "Accept-Encoding") != 0 {
		t.Fatalf("image/png = ce:%q vary:%v", recPNG.Header().Get("Content-Encoding"), recPNG.Header().Values("Vary"))
	}

	// Pre-encoded response bypass
	hPre := gzipMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Content-Encoding", "br")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("raw-br"))
	}))
	recPre := httptest.NewRecorder()
	reqPre := httptest.NewRequest(http.MethodGet, "/pre", nil)
	reqPre.Header.Set("Accept-Encoding", "gzip")
	hPre.ServeHTTP(recPre, reqPre)
	if recPre.Header().Get("Content-Encoding") != "br" || recPre.Body.String() != "raw-br" {
		t.Fatalf("pre-encoded = ce:%q body:%q", recPre.Header().Get("Content-Encoding"), recPre.Body.String())
	}

	// 204 No Content bypass
	h204 := gzipMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusNoContent)
	}))
	rec204 := httptest.NewRecorder()
	req204 := httptest.NewRequest(http.MethodGet, "/empty", nil)
	req204.Header.Set("Accept-Encoding", "gzip")
	h204.ServeHTTP(rec204, req204)
	if rec204.Code != http.StatusNoContent || rec204.Header().Get("Content-Encoding") != "" || rec204.Body.Len() != 0 {
		t.Fatalf("204 = code:%d ce:%q len:%d", rec204.Code, rec204.Header().Get("Content-Encoding"), rec204.Body.Len())
	}

	// /api/files/{raw,download,zip} path bypasses (verified by both empty Content-Encoding and absent Vary)
	root := filepath.Join(env.userHome, "repos")
	sampleDir := filepath.Join(root, "sample")
	if err := os.MkdirAll(sampleDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sampleDir, "note.txt"), []byte(strings.Repeat("hello world\n", 50)), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, target := range []string{
		"/api/files/raw?root=repos&rel=sample/note.txt",
		"/api/files/download?root=repos&rel=sample/note.txt",
		"/api/files/zip?root=repos&rel=sample",
	} {
		rec := env.do(t, http.MethodGet, target, "", map[string]string{"Accept-Encoding": "gzip"})
		if rec.Code != http.StatusOK {
			t.Fatalf("%s status = %d", target, rec.Code)
		}
		if got := rec.Header().Get("Content-Encoding"); got != "" {
			t.Fatalf("%s Content-Encoding = %q, want empty", target, got)
		}
		if got := countVaryToken(rec.Header().Values("Vary"), "Accept-Encoding"); got != 0 {
			t.Fatalf("%s Vary = %v, want absent (full bypass)", target, rec.Header().Values("Vary"))
		}
	}
	// Prove path-level bypass on all three /api/files/{raw,download,zip} endpoints even for compressible text/plain.
	hBypass := gzipMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(strings.Repeat("bypass\n", 20)))
	}))
	for _, p := range []string{"/api/files/raw", "/api/files/download", "/api/files/zip"} {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, p, nil)
		req.Header.Set("Accept-Encoding", "gzip")
		hBypass.ServeHTTP(rec, req)
		if rec.Header().Get("Content-Encoding") != "" || countVaryToken(rec.Header().Values("Vary"), "Accept-Encoding") != 0 {
			t.Fatalf("path bypass %s = ce:%q vary:%v", p, rec.Header().Get("Content-Encoding"), rec.Header().Values("Vary"))
		}
	}

	// 0-byte 200 JSON body still writes a valid empty gzip stream on close.
	hEmpty := gzipMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
	}))
	recEmpty := httptest.NewRecorder()
	reqEmpty := httptest.NewRequest(http.MethodGet, "/zero", nil)
	reqEmpty.Header.Set("Accept-Encoding", "gzip")
	hEmpty.ServeHTTP(recEmpty, reqEmpty)
	if recEmpty.Header().Get("Content-Encoding") != "gzip" {
		t.Fatalf("empty 200 Content-Encoding = %q", recEmpty.Header().Get("Content-Encoding"))
	}
	if got := gunzipBytes(t, recEmpty.Body.Bytes()); got != "" {
		t.Fatalf("empty 200 gunzip = %q, want empty string", got)
	}
}

type statusSequenceRecorder struct {
	hdr   http.Header
	codes []int
	buf   bytes.Buffer
}

func (r *statusSequenceRecorder) Header() http.Header         { return r.hdr }
func (r *statusSequenceRecorder) WriteHeader(code int)        { r.codes = append(r.codes, code) }
func (r *statusSequenceRecorder) Write(p []byte) (int, error) { return r.buf.Write(p) }

func TestGzipMiddlewareInformational1xxThen200(t *testing.T) {
	payload := strings.Repeat(`{"early":"hints"}`, 16)
	h := gzipMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Add("Link", "</app.js>; rel=preload; as=script")
		w.WriteHeader(http.StatusEarlyHints)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(payload))
	}))

	rec := &statusSequenceRecorder{hdr: make(http.Header)}
	req := httptest.NewRequest(http.MethodGet, "/early", nil)
	req.Header.Set("Accept-Encoding", "gzip")
	h.ServeHTTP(rec, req)

	if len(rec.codes) != 2 || rec.codes[0] != http.StatusEarlyHints || rec.codes[1] != http.StatusOK {
		t.Fatalf("codes = %v, want [103 200]", rec.codes)
	}
	if got := rec.hdr.Get("Content-Encoding"); got != "gzip" {
		t.Fatalf("Content-Encoding = %q, want gzip", got)
	}
	if got := gunzipBytes(t, rec.buf.Bytes()); got != payload {
		t.Fatalf("gunzipped body mismatch")
	}
}

func TestGzipMiddlewareFlushBeforeFirstWrite(t *testing.T) {
	payload := strings.Repeat(`{"stream":"chunk"}`, 32)
	h := gzipMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		_, _ = w.Write([]byte(payload))
	}))

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/flush-first", nil)
	req.Header.Set("Accept-Encoding", "gzip")
	h.ServeHTTP(rec, req)

	res := rec.Result()
	defer func() { _ = res.Body.Close() }()
	if !rec.Flushed {
		t.Fatalf("expected underlying ResponseRecorder to be flushed")
	}
	if res.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", res.StatusCode)
	}
	if got := res.Header.Get("Content-Encoding"); got != "gzip" {
		t.Fatalf("snapshotted Content-Encoding = %q, want gzip", got)
	}
	if got := countVaryToken(res.Header.Values("Vary"), "Accept-Encoding"); got != 1 {
		t.Fatalf("snapshotted Vary = %v, want single Accept-Encoding", res.Header.Values("Vary"))
	}
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		t.Fatal(err)
	}
	if got := gunzipBytes(t, raw); got != payload {
		t.Fatalf("gunzipped body mismatch (len %d vs %d)", len(got), len(payload))
	}
}

func TestGzipMiddlewareWiredIntoServerHandler(t *testing.T) {
	env := newSPAEnv(t)
	rec := env.do(t, http.MethodGet, "/api/health", "", map[string]string{"Accept-Encoding": "gzip"})
	if rec.Code != http.StatusOK {
		t.Fatalf("/api/health status = %d", rec.Code)
	}
	if got := rec.Header().Get("Content-Encoding"); got != "gzip" {
		t.Fatalf("/api/health Content-Encoding = %q, want gzip", got)
	}
	if got := countVaryToken(rec.Header().Values("Vary"), "Accept-Encoding"); got != 1 {
		t.Fatalf("/api/health Vary = %v", rec.Header().Values("Vary"))
	}
	decoded := gunzipBytes(t, rec.Body.Bytes())
	if !strings.Contains(decoded, `"ok":true`) {
		t.Fatalf("gunzipped /api/health = %q", decoded)
	}
}
