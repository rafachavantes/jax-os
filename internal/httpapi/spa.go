package httpapi

import (
	"bytes"
	"errors"
	"io"
	"io/fs"
	"mime"
	"net/http"
	"net/url"
	"path"
	"strings"
)

const spaIndexFile = "index.html"

// probeWriter records what a ServeMux decision handler would write, so apiDispatch can
// translate a not-found/method-mismatch/redirect decision into the API JSON contract.
type probeWriter struct {
	header http.Header
	status int
	body   bytes.Buffer
}

func newProbeWriter() *probeWriter {
	return &probeWriter{header: http.Header{}}
}

func (p *probeWriter) Header() http.Header { return p.header }

func (p *probeWriter) WriteHeader(status int) {
	if p.status == 0 {
		p.status = status
	}
}

func (p *probeWriter) Write(b []byte) (int, error) {
	if p.status == 0 {
		p.status = http.StatusOK
	}
	return p.body.Write(b)
}

func (p *probeWriter) Status() int {
	if p.status == 0 {
		return http.StatusOK
	}
	return p.status
}

func handleAPINotFound(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(http.StatusNotFound)
	_, _ = io.WriteString(w, `{"ok":false,"error":"not found"}`)
}

// apiDispatch forwards registered API routes untouched (streaming and PathValue preserved)
// and only probes ServeMux for an empty pattern, where the mux itself would answer with a
// redirect, a method mismatch or a generic 404.
func apiDispatch(apiMux *http.ServeMux) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		handler, pattern := apiMux.Handler(r)
		if pattern != "" {
			apiMux.ServeHTTP(w, r)
			return
		}
		probe := newProbeWriter()
		handler.ServeHTTP(probe, r)
		switch status := probe.Status(); {
		case status == http.StatusMethodNotAllowed:
			if allow := probe.header.Get("Allow"); allow != "" {
				w.Header().Set("Allow", allow)
			}
			w.Header().Set("Content-Type", "application/json; charset=utf-8")
			w.WriteHeader(http.StatusMethodNotAllowed)
			_, _ = io.WriteString(w, `{"ok":false,"error":"method not allowed"}`)
		case status >= 300 && status < 400:
			if location := probe.header.Get("Location"); location != "" {
				w.Header().Set("Location", location)
			}
			w.WriteHeader(status)
		default:
			handleAPINotFound(w, r)
		}
	})
}

// hasDangerousPath rejects NUL bytes and dot-dot segments in raw or percent-encoded form
// before Go's ServeMux can canonicalize them into a 301 redirect.
func hasDangerousPath(raw string) bool {
	if raw == "" {
		return false
	}
	if strings.ContainsRune(raw, '\x00') {
		return true
	}
	decoded := raw
	if unescaped, err := url.PathUnescape(raw); err == nil {
		decoded = unescaped
	}
	if strings.ContainsRune(decoded, '\x00') {
		return true
	}
	for _, segment := range strings.Split(decoded, "/") {
		if segment == ".." {
			return true
		}
	}
	return false
}

func isAPIPath(p string) bool {
	return p == "/api" || strings.HasPrefix(p, "/api/")
}

// isAmbiguousAPIPath detects requests whose decoded path lands in the /api namespace
// via an encoded slash (%2f/%2F) inside the first escaped path segment (such as
// /api%2fhealth, /%61pi%2fhealth, or /api%2F), which would otherwise bypass ServeMux's
// /api/ prefix and reach the SPA handler. Percent-encoded characters inside the first
// segment without an encoded slash (such as /%61pi/health) are dispatched cleanly by
// ServeMux and are not rejected.
func isAmbiguousAPIPath(u *url.URL) bool {
	if !isAPIPath(u.Path) {
		return false
	}
	firstSeg, _, _ := strings.Cut(strings.TrimPrefix(u.EscapedPath(), "/"), "/")
	return strings.Contains(strings.ToLower(firstSeg), "%2f")
}

// pathHygieneMiddleware sits outside rootMux so traversal and ambiguous encoded /api
// separators never reach ServeMux's canonicalization redirect or the SPA fallback.
func pathHygieneMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if isAmbiguousAPIPath(r.URL) {
			w.Header().Set("X-Content-Type-Options", "nosniff")
			w.Header().Set("Cache-Control", "no-store")
			handleAPINotFound(w, r)
			return
		}
		if !hasDangerousPath(r.URL.Path) && !hasDangerousPath(r.URL.RawPath) {
			next.ServeHTTP(w, r)
			return
		}
		w.Header().Set("X-Content-Type-Options", "nosniff")
		if isAPIPath(r.URL.Path) {
			w.Header().Set("Cache-Control", "no-store")
			handleAPINotFound(w, r)
			return
		}
		http.NotFound(w, r)
	})
}

var staticMIME = map[string]string{
	".woff2": "font/woff2",
	".ttf":   "font/ttf",
	".ico":   "image/x-icon",
	".svg":   "image/svg+xml",
	".js":    "text/javascript; charset=utf-8",
	".mjs":   "text/javascript; charset=utf-8",
	".css":   "text/css; charset=utf-8",
	".html":  "text/html; charset=utf-8",
	".json":  "application/json",
	".wasm":  "application/wasm",
}

func contentTypeFor(rel string) string {
	ext := strings.ToLower(path.Ext(rel))
	if contentType, ok := staticMIME[ext]; ok {
		return contentType
	}
	if contentType := mime.TypeByExtension(ext); contentType != "" {
		return contentType
	}
	return "application/octet-stream"
}

func isStaticAssetPath(rel string) bool {
	return strings.HasPrefix(rel, "assets/") ||
		strings.HasPrefix(rel, "brand/") ||
		strings.HasPrefix(rel, "monaco-vs/") ||
		strings.Contains(path.Base(rel), ".")
}

func serveIndex(w http.ResponseWriter, r *http.Request, webFS fs.FS) {
	file, err := webFS.Open(spaIndexFile)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) || errors.Is(err, fs.ErrPermission) {
			http.NotFound(w, r)
			return
		}
		http.Error(w, "internal server error", http.StatusInternalServerError)
		return
	}
	defer func() { _ = file.Close() }()
	info, err := file.Stat()
	if err != nil || info.IsDir() {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	serveFileContent(w, r, file, info)
}

func serveFileContent(w http.ResponseWriter, r *http.Request, file fs.File, info fs.FileInfo) {
	if seeker, ok := file.(io.ReadSeeker); ok {
		http.ServeContent(w, r, info.Name(), info.ModTime(), seeker)
		return
	}
	data, err := io.ReadAll(file)
	if err != nil {
		http.Error(w, "internal server error", http.StatusInternalServerError)
		return
	}
	http.ServeContent(w, r, info.Name(), info.ModTime(), bytes.NewReader(data))
}

// newSPAHandler serves web/dist (or any fs.FS) with SPA fallback. When backed by
// os.Root.FS(), symlink containment is enforced by the OS at every file open.
func newSPAHandler(webFS fs.FS) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		// Defense-in-depth: never serve index.html for any /api path or encoded /api separator.
		if isAPIPath(r.URL.Path) || isAmbiguousAPIPath(r.URL) {
			w.Header().Set("Cache-Control", "no-store")
			handleAPINotFound(w, r)
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		// Defense-in-depth: the outer pathHygieneMiddleware should already reject these.
		if hasDangerousPath(r.URL.Path) || hasDangerousPath(r.URL.RawPath) {
			http.NotFound(w, r)
			return
		}
		rel := strings.TrimPrefix(path.Clean("/"+r.URL.Path), "/")
		if rel == "" || rel == spaIndexFile {
			serveIndex(w, r, webFS)
			return
		}
		if !fs.ValidPath(rel) {
			http.NotFound(w, r)
			return
		}
		file, err := webFS.Open(rel)
		if err == nil {
			info, statErr := file.Stat()
			if statErr != nil {
				_ = file.Close()
				http.NotFound(w, r)
				return
			}
			if !info.IsDir() {
				w.Header().Set("Content-Type", contentTypeFor(rel))
				if strings.HasPrefix(rel, "assets/") {
					w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
				} else {
					w.Header().Set("Cache-Control", "public, max-age=3600")
				}
				serveFileContent(w, r, file, info)
				_ = file.Close()
				return
			}
			_ = file.Close()
		} else if !errors.Is(err, fs.ErrNotExist) {
			// Permission, symlink escape or any other open error: never fall back to
			// index.html and never disclose what lives outside the root.
			http.NotFound(w, r)
			return
		}
		if isStaticAssetPath(rel) {
			http.NotFound(w, r)
			return
		}
		serveIndex(w, r, webFS)
	})
}
