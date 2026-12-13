package httpapi

import (
	"compress/gzip"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
)

var gzipWriterPool = sync.Pool{
	New: func() any {
		w, err := gzip.NewWriterLevel(io.Discard, gzip.BestSpeed)
		if err != nil {
			panic(err)
		}
		return w
	},
}

func isGzipBypassPath(p string) bool {
	return p == "/api/files/raw" || p == "/api/files/download" || p == "/api/files/zip"
}

func isCompressibleContentType(ct string) bool {
	mediaType, _, _ := strings.Cut(ct, ";")
	mediaType = strings.ToLower(strings.TrimSpace(mediaType))
	if strings.HasPrefix(mediaType, "text/") {
		return true
	}
	switch mediaType {
	case "application/json", "application/javascript", "image/svg+xml":
		return true
	default:
		return false
	}
}

func parseQuality(params string) float64 {
	q := 1.0
	for _, param := range strings.Split(params, ";") {
		param = strings.TrimSpace(param)
		if param == "" {
			continue
		}
		k, v, ok := strings.Cut(param, "=")
		if !strings.EqualFold(strings.TrimSpace(k), "q") {
			continue
		}
		if !ok {
			return 0
		}
		parsed, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
		if err != nil || math.IsNaN(parsed) || math.IsInf(parsed, 0) || parsed <= 0 || parsed > 1 {
			return 0
		}
		q = parsed
	}
	return q
}

func acceptsGzip(headerValues []string) bool {
	hasExplicitGzip := false
	gzipQ := 0.0
	hasWildcard := false
	wildcardQ := 0.0

	for _, raw := range headerValues {
		for _, item := range strings.Split(raw, ",") {
			item = strings.TrimSpace(item)
			if item == "" {
				continue
			}
			coding, params, hasParams := strings.Cut(item, ";")
			coding = strings.ToLower(strings.TrimSpace(coding))
			q := 1.0
			if hasParams {
				q = parseQuality(params)
			}
			switch coding {
			case "gzip":
				if !hasExplicitGzip || q > gzipQ {
					gzipQ = q
				}
				hasExplicitGzip = true
			case "*":
				if !hasWildcard || q > wildcardQ {
					wildcardQ = q
				}
				hasWildcard = true
			}
		}
	}
	if hasExplicitGzip {
		return gzipQ > 0
	}
	if hasWildcard {
		return wildcardQ > 0
	}
	return false
}

func ensureVaryAcceptEncoding(h http.Header) {
	for _, existing := range h.Values("Vary") {
		for _, token := range strings.Split(existing, ",") {
			if strings.EqualFold(strings.TrimSpace(token), "Accept-Encoding") {
				return
			}
		}
	}
	h.Add("Vary", "Accept-Encoding")
}

type gzipResponseWriter struct {
	http.ResponseWriter
	wantsGzip   bool
	wroteHeader bool
	compressing bool
	gz          *gzip.Writer
}

func (gw *gzipResponseWriter) Unwrap() http.ResponseWriter {
	return gw.ResponseWriter
}

func (gw *gzipResponseWriter) WriteHeader(code int) {
	if gw.wroteHeader {
		return
	}
	if code >= 100 && code <= 199 && code != http.StatusSwitchingProtocols {
		gw.ResponseWriter.WriteHeader(code)
		return
	}
	gw.wroteHeader = true

	h := gw.Header()
	hasEncoding := h.Get("Content-Encoding") != ""
	ct := h.Get("Content-Type")
	compressible := isCompressibleContentType(ct)

	if !hasEncoding && (compressible || (code == http.StatusNotModified && ct == "")) {
		ensureVaryAcceptEncoding(h)
	}

	skipStatus := code < 200 ||
		code == http.StatusNoContent ||
		code == http.StatusPartialContent ||
		code == http.StatusNotModified

	if gw.wantsGzip && !hasEncoding && !skipStatus && compressible {
		h.Del("Content-Length")
		h.Del("Accept-Ranges")
		h.Set("Content-Encoding", "gzip")
		gz := gzipWriterPool.Get().(*gzip.Writer)
		gz.Reset(gw.ResponseWriter)
		gw.gz = gz
		gw.compressing = true
	}

	gw.ResponseWriter.WriteHeader(code)
}

func (gw *gzipResponseWriter) Write(b []byte) (int, error) {
	if !gw.wroteHeader {
		if gw.Header().Get("Content-Type") == "" {
			gw.Header().Set("Content-Type", http.DetectContentType(b))
		}
		gw.WriteHeader(http.StatusOK)
	}
	if gw.compressing {
		return gw.gz.Write(b)
	}
	return gw.ResponseWriter.Write(b)
}

func (gw *gzipResponseWriter) Flush() {
	if !gw.wroteHeader {
		gw.WriteHeader(http.StatusOK)
	}
	if gw.compressing && gw.gz != nil {
		_ = gw.gz.Flush()
	}
	if f, ok := gw.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (gw *gzipResponseWriter) close() {
	if gw.gz != nil {
		_ = gw.gz.Close()
		gw.gz.Reset(io.Discard)
		gzipWriterPool.Put(gw.gz)
		gw.gz = nil
	}
}

func gzipMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead || r.Header.Get("Range") != "" || isGzipBypassPath(r.URL.Path) {
			next.ServeHTTP(w, r)
			return
		}
		gw := &gzipResponseWriter{
			ResponseWriter: w,
			wantsGzip:      acceptsGzip(r.Header.Values("Accept-Encoding")),
		}
		defer gw.close()
		next.ServeHTTP(gw, r)
	})
}
