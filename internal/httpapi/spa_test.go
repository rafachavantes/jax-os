package httpapi

import (
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"
)

const spaIndexHTML = "<!doctype html><html><body><div id=\"root\"></div></body></html>"

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func newSPAWebDir(t *testing.T) (string, *os.Root) {
	t.Helper()
	dir := t.TempDir()
	writeFile(t, filepath.Join(dir, "index.html"), spaIndexHTML)
	writeFile(t, filepath.Join(dir, "assets", "app-abc.js"), "console.log('app')")
	writeFile(t, filepath.Join(dir, "assets", "font.woff2"), "woff2")
	writeFile(t, filepath.Join(dir, "assets", "font.ttf"), "ttf")
	writeFile(t, filepath.Join(dir, "assets", "favicon.ico"), "ico")
	writeFile(t, filepath.Join(dir, "brand", "logo-dark.svg"), "<svg></svg>")
	writeFile(t, filepath.Join(dir, "brand", "font.woff2"), "woff2")
	writeFile(t, filepath.Join(dir, "brand", "font.ttf"), "ttf")
	writeFile(t, filepath.Join(dir, "brand", "favicon.ico"), "ico")
	writeFile(t, filepath.Join(dir, "monaco-vs", "vs", "loader.js"), "loader")
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = root.Close() })
	return dir, root
}

func newSPAEnv(t *testing.T) *testEnv {
	t.Helper()
	_, root := newSPAWebDir(t)
	return newTestEnv(t, func(opts *Options) {
		opts.WebFS = root.FS()
	})
}

func assertIndexResponse(t *testing.T, rec *httptest.ResponseRecorder) {
	t.Helper()
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (body %q)", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get("Content-Type"); got != "text/html; charset=utf-8" {
		t.Fatalf("content-type = %q", got)
	}
	if got := rec.Header().Get("Cache-Control"); got != "no-cache" {
		t.Fatalf("cache-control = %q", got)
	}
	if got := rec.Header().Get("X-Content-Type-Options"); got != "nosniff" {
		t.Fatalf("x-content-type-options = %q", got)
	}
	if !strings.Contains(rec.Body.String(), `id="root"`) {
		t.Fatalf("body is not index.html: %q", rec.Body.String())
	}
}

func TestSPAServesIndexForRootAndClientRoutes(t *testing.T) {
	env := newSPAEnv(t)
	for _, target := range []string{
		"/", "/index.html", "/kanban", "/files", "/tmux", "/executions",
		"/tokens", "/health", "/audit", "/settings",
	} {
		rec := env.do(t, http.MethodGet, target, "", nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s status = %d", target, rec.Code)
		}
		assertIndexResponse(t, rec)
	}
}

func TestSPAHeadRequests(t *testing.T) {
	env := newSPAEnv(t)
	for _, target := range []string{"/", "/assets/app-abc.js"} {
		rec := env.do(t, http.MethodHead, target, "", nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s status = %d", target, rec.Code)
		}
		if rec.Body.Len() != 0 {
			t.Fatalf("%s HEAD body = %q", target, rec.Body.String())
		}
	}
	rec := env.do(t, http.MethodHead, "/", "", nil)
	if got := rec.Header().Get("Content-Type"); got != "text/html; charset=utf-8" {
		t.Fatalf("HEAD / content-type = %q", got)
	}
	if got := rec.Header().Get("Cache-Control"); got != "no-cache" {
		t.Fatalf("HEAD / cache-control = %q", got)
	}
	if got := rec.Header().Get("X-Content-Type-Options"); got != "nosniff" {
		t.Fatalf("HEAD / x-content-type-options = %q", got)
	}
}

func TestSPAServesHashedAssetsImmutable(t *testing.T) {
	env := newSPAEnv(t)
	rec := env.do(t, http.MethodGet, "/assets/app-abc.js", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if got := rec.Header().Get("Cache-Control"); got != "public, max-age=31536000, immutable" {
		t.Fatalf("cache-control = %q", got)
	}
	if got := rec.Header().Get("Content-Type"); !strings.Contains(got, "javascript") {
		t.Fatalf("content-type = %q", got)
	}
	if got := rec.Header().Get("X-Content-Type-Options"); got != "nosniff" {
		t.Fatalf("x-content-type-options = %q", got)
	}
}

func TestSPAServesStaticFilesWithMIMEAndHourCache(t *testing.T) {
	env := newSPAEnv(t)
	cases := []struct{ path, wantMIME string }{
		{"/brand/logo-dark.svg", "image/svg+xml"},
		{"/brand/font.woff2", "font/woff2"},
		{"/brand/font.ttf", "font/ttf"},
		{"/brand/favicon.ico", "image/x-icon"},
	}
	for _, tc := range cases {
		rec := env.do(t, http.MethodGet, tc.path, "", nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s status = %d", tc.path, rec.Code)
		}
		if got := rec.Header().Get("Cache-Control"); got != "public, max-age=3600" {
			t.Fatalf("%s cache-control = %q", tc.path, got)
		}
		if got := rec.Header().Get("Content-Type"); got != tc.wantMIME {
			t.Fatalf("%s content-type = %q, want %q", tc.path, got, tc.wantMIME)
		}
	}
}

func TestSPAMissingStaticAssetsAreNotFoundNeverIndex(t *testing.T) {
	env := newSPAEnv(t)
	for _, target := range []string{"/assets/missing.js", "/brand/missing.svg", "/monaco-vs/missing.js", "/missing.css"} {
		assertPlainNotFound(t, env.do(t, http.MethodGet, target, "", nil), target)
	}
}

func assertPlainNotFound(t *testing.T, rec *httptest.ResponseRecorder, label string) {
	t.Helper()
	if rec.Code != http.StatusNotFound {
		t.Fatalf("%s status = %d, want 404 (body %q)", label, rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), `id="root"`) {
		t.Fatalf("%s fell back to index.html", label)
	}
	if got := rec.Header().Get("X-Content-Type-Options"); got != "nosniff" {
		t.Fatalf("%s x-content-type-options = %q", label, got)
	}
}

func TestUnknownAPIReturnsJSONNotFound(t *testing.T) {
	env := newSPAEnv(t)
	for _, target := range []string{"/api/nonexistent", "/api"} {
		rec := env.do(t, http.MethodGet, target, "", nil)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s status = %d", target, rec.Code)
		}
		if got := rec.Header().Get("Content-Type"); got != "application/json; charset=utf-8" {
			t.Fatalf("%s content-type = %q", target, got)
		}
		if got := rec.Header().Get("Cache-Control"); got != "no-store" {
			t.Fatalf("%s cache-control = %q", target, got)
		}
		if rec.Body.String() != `{"ok":false,"error":"not found"}` {
			t.Fatalf("%s body = %q", target, rec.Body.String())
		}
	}
}

func TestWrongMethodOnAPIReturnsJSONMethodNotAllowed(t *testing.T) {
	env := newSPAEnv(t)
	rec := env.do(t, http.MethodPost, "/api/health", "{}", nil)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("status = %d", rec.Code)
	}
	if allow := rec.Header().Get("Allow"); !strings.Contains(allow, "GET") {
		t.Fatalf("allow = %q", allow)
	}
	if rec.Body.String() != `{"ok":false,"error":"method not allowed"}` {
		t.Fatalf("body = %q", rec.Body.String())
	}
}

func TestNonGetOnSPARouteIsMethodNotAllowed(t *testing.T) {
	env := newSPAEnv(t)
	rec := env.do(t, http.MethodPost, "/kanban", "{}", nil)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("status = %d", rec.Code)
	}
	if accept := rec.Header().Get("Allow"); accept != "GET, HEAD" {
		t.Fatalf("allow = %q", accept)
	}
}

func TestTraversalPathsAreRejectedWithoutRedirectOrIndex(t *testing.T) {
	env := newSPAEnv(t)
	for _, target := range []string{"/../secret", "/assets/../secret", "/%2e%2e/secret", "/api/../secret", "/%00"} {
		rec := env.do(t, http.MethodGet, target, "", nil)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s status = %d (body %q)", target, rec.Code, rec.Body.String())
		}
		if rec.Code >= 300 && rec.Code < 400 {
			t.Fatalf("%s redirected", target)
		}
		if strings.Contains(rec.Body.String(), `id="root"`) {
			t.Fatalf("%s fell back to index.html", target)
		}
		if got := rec.Header().Get("X-Content-Type-Options"); got != "nosniff" {
			t.Fatalf("%s x-content-type-options = %q", target, got)
		}
	}
}

func TestSymlinkEscapesAreNotFound(t *testing.T) {
	dir, root := newSPAWebDir(t)
	outside := t.TempDir()
	writeFile(t, filepath.Join(outside, "secret.txt"), "TOP SECRET")
	if err := os.Symlink(filepath.Join(outside, "secret.txt"), filepath.Join(dir, "assets", "leak.txt")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dir, "brand", "escape")); err != nil {
		t.Fatal(err)
	}
	env := newTestEnv(t, func(opts *Options) { opts.WebFS = root.FS() })

	for _, target := range []string{"/assets/leak.txt", "/brand/escape/secret.txt"} {
		rec := env.do(t, http.MethodGet, target, "", nil)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s status = %d (body %q)", target, rec.Code, rec.Body.String())
		}
		if strings.Contains(rec.Body.String(), "TOP SECRET") {
			t.Fatalf("%s disclosed the symlink target", target)
		}
	}
}

func TestEscapingIndexSymlinkIsRejected(t *testing.T) {
	dir := t.TempDir()
	outside := t.TempDir()
	writeFile(t, filepath.Join(outside, "secret.html"), "TOP SECRET INDEX")
	if err := os.Symlink(filepath.Join(outside, "secret.html"), filepath.Join(dir, "index.html")); err != nil {
		t.Fatal(err)
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()

	handler := newSPAHandler(root.FS())
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, request(http.MethodGet, "/", ""))
	if rec.Code != http.StatusNotFound && rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d", rec.Code)
	}
	if strings.Contains(rec.Body.String(), "TOP SECRET") {
		t.Fatalf("disclosed the symlink target: %q", rec.Body.String())
	}
}

func TestOrdinaryFilesInsideWebDirServe(t *testing.T) {
	env := newSPAEnv(t)
	for _, target := range []string{"/assets/app-abc.js", "/brand/logo-dark.svg", "/monaco-vs/vs/loader.js"} {
		rec := env.do(t, http.MethodGet, target, "", nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s status = %d", target, rec.Code)
		}
	}
}

func TestWebFSNilPreservesAPIOnlyBehavior(t *testing.T) {
	env := newTestEnv(t, nil)
	if rec := env.do(t, http.MethodGet, "/", "", nil); rec.Code != http.StatusNotFound {
		t.Fatalf("GET / status = %d, want 404", rec.Code)
	}
	if rec := env.do(t, http.MethodGet, "/api/health", "", nil); rec.Code != http.StatusOK {
		t.Fatalf("GET /api/health status = %d, want 200", rec.Code)
	}
}

func TestEncodedAPISeparatorReturnsJSONNotFoundNeverHTML(t *testing.T) {
	env := newSPAEnv(t)
	for _, target := range []string{"/api%2fhealth", "/%61pi%2fhealth", "/api%2Fnonexistent", "/api%2f"} {
		rec := env.do(t, http.MethodGet, target, "", nil)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s status = %d, want 404 (body %q)", target, rec.Code, rec.Body.String())
		}
		if got := rec.Header().Get("Content-Type"); got != "application/json; charset=utf-8" {
			t.Fatalf("%s content-type = %q", target, got)
		}
		if got := rec.Header().Get("Cache-Control"); got != "no-store" {
			t.Fatalf("%s cache-control = %q", target, got)
		}
		if got := rec.Header().Get("X-Content-Type-Options"); got != "nosniff" {
			t.Fatalf("%s x-content-type-options = %q", target, got)
		}
		if rec.Body.String() != `{"ok":false,"error":"not found"}` {
			t.Fatalf("%s body = %q", target, rec.Body.String())
		}
	}
	// Normal /api/health and percent-encoded non-slash /%61pi/health both dispatch cleanly.
	for _, target := range []string{"/api/health", "/%61pi/health"} {
		rec := env.do(t, http.MethodGet, target, "", nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("GET %s status = %d, want 200 (body %q)", target, rec.Code, rec.Body.String())
		}
		if got := rec.Header().Get("Content-Type"); !strings.HasPrefix(got, "application/json") {
			t.Fatalf("GET %s content-type = %q", target, got)
		}
	}
	// Defense-in-depth: direct invocation of newSPAHandler never falls back to index.html on /api paths.
	_, root := newSPAWebDir(t)
	handler := newSPAHandler(root.FS())
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, request(http.MethodGet, "/api/health", ""))
	if rec.Code != http.StatusNotFound || rec.Header().Get("Cache-Control") != "no-store" || rec.Body.String() != `{"ok":false,"error":"not found"}` {
		t.Fatalf("direct SPA /api/health = %d %q %q", rec.Code, rec.Header().Get("Cache-Control"), rec.Body.String())
	}
}

type statErrFile struct {
	statErr error
}

func (f statErrFile) Stat() (fs.FileInfo, error) { return nil, f.statErr }
func (f statErrFile) Read(_ []byte) (int, error) { return 0, f.statErr }
func (f statErrFile) Close() error               { return nil }

type statErrFS struct {
	base    fs.FS
	badName string
	statErr error
}

func (f statErrFS) Open(name string) (fs.File, error) {
	if name == f.badName {
		return statErrFile{statErr: f.statErr}, nil
	}
	return f.base.Open(name)
}

func TestSPAStatErrorReturnsNotFoundNeverIndex(t *testing.T) {
	webFS := statErrFS{
		base: fstest.MapFS{
			"index.html": &fstest.MapFile{Data: []byte(spaIndexHTML)},
		},
		badName: "secret-entry",
		statErr: fs.ErrPermission,
	}
	env := newTestEnv(t, func(opts *Options) { opts.WebFS = webFS })
	rec := env.do(t, http.MethodGet, "/secret-entry", "", nil)
	assertPlainNotFound(t, rec, "/secret-entry")
}
