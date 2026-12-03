package httpapi

import (
	"archive/zip"
	"bytes"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func newFilesEnv(t *testing.T) (*testEnv, string) {
	t.Helper()
	env := newTestEnv(t, nil)
	repos := filepath.Join(env.userHome, "repos")
	if err := os.MkdirAll(repos, 0o755); err != nil {
		t.Fatal(err)
	}
	return env, repos
}

func writeRepoFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func fileURL(root, rel string) string {
	return "/api/files/tree?root=" + url.QueryEscape(root) + "&rel=" + url.QueryEscape(rel)
}

func TestFilesTreeRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	if err := os.MkdirAll(filepath.Join(repos, "src"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(repos, "node_modules"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(repos, ".jax-trash"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeRepoFile(t, filepath.Join(repos, "a.txt"), "abc")

	rec := env.do(t, "GET", fileURL("repos", ""), "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	body := decodeBody(t, rec)
	data := body["data"].(map[string]any)
	dirs := data["dirs"].([]any)
	files := data["files"].([]any)
	if len(dirs) != 1 || dirs[0].(map[string]any)["name"] != "src" {
		t.Fatalf("dirs = %v", dirs)
	}
	if _, hasSize := dirs[0].(map[string]any)["size"]; hasSize {
		t.Fatal("directory must omit size")
	}
	if _, hasStatus := dirs[0].(map[string]any)["gitStatus"]; !hasStatus {
		t.Fatal("gitStatus must be present (null)")
	}
	if len(files) != 1 {
		t.Fatalf("files = %v", files)
	}
	entry := files[0].(map[string]any)
	if entry["name"] != "a.txt" || entry["isDir"] != false || entry["size"].(float64) != 3 || entry["gitStatus"] != nil {
		t.Fatalf("entry = %v", entry)
	}
	if !strings.HasSuffix(entry["mtime"].(string), "Z") {
		t.Fatalf("mtime = %v", entry["mtime"])
	}

	empty := decodeBody(t, env.do(t, "GET", fileURL("repos", "src"), "", nil))
	emptyData := empty["data"].(map[string]any)
	if emptyData["dirs"] == nil || emptyData["files"] == nil {
		t.Fatalf("empty lists must decode as []: %v", emptyData)
	}

	bad := decodeBody(t, env.do(t, "GET", "/api/files/tree?root=other", "", nil))
	if bad["ok"] != false || bad["error"] != "bad root" {
		t.Fatalf("bad root = %v", bad)
	}
	vault := decodeBody(t, env.do(t, "GET", fileURL("vault", ""), "", nil))
	if vault["ok"] != false || vault["error"] != "disabled" {
		t.Fatalf("vault = %v", vault)
	}
}

func TestFilesReadRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "project", "README.md"), "hello")
	if err := os.MkdirAll(filepath.Join(repos, "project", "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	body := decodeBody(t, env.do(t, "GET", "/api/files/read?root=repos&rel=project/README.md", "", nil))
	data := body["data"].(map[string]any)
	if body["ok"] != true || data["binary"] != false || data["content"] != "hello" || data["size"].(float64) != 5 {
		t.Fatalf("read = %v", body)
	}
	if hash, _ := data["hash"].(string); len(hash) != 64 {
		t.Fatalf("hash = %v", data["hash"])
	}

	normalized := decodeBody(t, env.do(t, "GET", "/api/files/read?root=repos&rel="+url.QueryEscape("project/sub/../README.md"), "", nil))
	if normalized["ok"] != true || normalized["data"].(map[string]any)["content"] != "hello" {
		t.Fatalf("contained normalization = %v", normalized)
	}

	missing := decodeBody(t, env.do(t, "GET", "/api/files/read?root=repos&rel=missing.txt", "", nil))
	if missing["ok"] != false || missing["error"] != "read failed" {
		t.Fatalf("missing = %v", missing)
	}
	invalid := decodeBody(t, env.do(t, "GET", "/api/files/read?root=repos", "", nil))
	if invalid["error"] != "invalid payload" {
		t.Fatalf("invalid = %v", invalid)
	}
}

func TestFilesRawRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	png := []byte("\x89PNG\r\n\x1a\n")
	if err := os.WriteFile(filepath.Join(repos, "pic.png"), png, 0o644); err != nil {
		t.Fatal(err)
	}
	writeRepoFile(t, filepath.Join(repos, "doc.pdf"), "0123456789")
	writeRepoFile(t, filepath.Join(repos, "page.html"), "<html></html>")

	rec := env.do(t, "GET", "/api/files/raw?root=repos&rel=pic.png", "", nil)
	if rec.Code != 200 || !bytes.Equal(rec.Body.Bytes(), png) {
		t.Fatalf("image body = %q", rec.Body.String())
	}
	if rec.Header().Get("Content-Type") != "image/png" ||
		rec.Header().Get("Content-Security-Policy") != "default-src 'none'; sandbox" ||
		rec.Header().Get("X-Content-Type-Options") != "nosniff" ||
		rec.Header().Get("Content-Disposition") != "inline" {
		t.Fatalf("image headers = %v", rec.Header())
	}

	rec = env.do(t, "GET", "/api/files/raw?root=repos&rel=doc.pdf", "", nil)
	if rec.Code != 200 || rec.Body.String() != "0123456789" {
		t.Fatalf("pdf = %d %q", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("Content-Type") != "application/pdf" || rec.Header().Get("Accept-Ranges") != "bytes" ||
		rec.Header().Get("Content-Length") != "10" || rec.Header().Get("Content-Security-Policy") == "" {
		t.Fatalf("pdf headers = %v", rec.Header())
	}

	rec = env.do(t, "GET", "/api/files/raw?root=repos&rel=doc.pdf", "", map[string]string{"Range": "bytes=2-4"})
	if rec.Code != 206 || rec.Body.String() != "234" || rec.Header().Get("Content-Range") != "bytes 2-4/10" ||
		rec.Header().Get("Content-Length") != "3" {
		t.Fatalf("range = %d %q %v", rec.Code, rec.Body.String(), rec.Header())
	}

	rec = env.do(t, "GET", "/api/files/raw?root=repos&rel=doc.pdf", "", map[string]string{"Range": ""})
	if rec.Code != 416 || rec.Body.Len() != 0 || rec.Header().Get("Content-Type") != "" ||
		rec.Header().Get("Content-Range") != "bytes */10" {
		t.Fatalf("empty range = %d %q %v", rec.Code, rec.Body.String(), rec.Header())
	}

	req := request("GET", "/api/files/raw?root=repos&rel=doc.pdf", "")
	req.Header.Add("Range", "bytes=0-1")
	req.Header.Add("Range", "bytes=2-3")
	multiRec := httptest.NewRecorder()
	env.srv.Handler().ServeHTTP(multiRec, req)
	if multiRec.Code != 416 || multiRec.Header().Get("Content-Type") != "" {
		t.Fatalf("multi range = %d %v", multiRec.Code, multiRec.Header())
	}

	bigPath := filepath.Join(repos, "big.pdf")
	file, err := os.Create(bigPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := file.Truncate(20*1024*1024 + 1); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	rec = env.do(t, "GET", "/api/files/raw?root=repos&rel=big.pdf", "", nil)
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversize status = %d", rec.Code)
	}
	if body := decodeBody(t, rec); body["error"] != "too large" {
		t.Fatalf("oversize body = %v", body)
	}

	rec = env.do(t, "GET", "/api/files/raw?root=repos&rel=page.html", "", nil)
	if body := decodeBody(t, rec); body["error"] != "unsupported type" {
		t.Fatalf("html = %v", body)
	}
}

func TestFilesDownloadRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "notes.txt"), "download me")
	rec := env.do(t, "GET", "/api/files/download?root=repos&rel=notes.txt", "", nil)
	if rec.Code != 200 || rec.Body.String() != "download me" {
		t.Fatalf("download = %d %q", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("Content-Type") != "application/octet-stream" ||
		rec.Header().Get("Content-Length") != "11" ||
		!strings.Contains(rec.Header().Get("Content-Disposition"), `filename="notes.txt"`) ||
		rec.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("headers = %v", rec.Header())
	}
	missing := decodeBody(t, env.do(t, "GET", "/api/files/download?root=repos&rel=nope.txt", "", nil))
	if missing["error"] != "read failed" {
		t.Fatalf("missing = %v", missing)
	}
}

func TestFilesZipRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "project", "a.txt"), "alpha")
	writeRepoFile(t, filepath.Join(repos, "project", "sub", "b.txt"), "beta")
	writeRepoFile(t, filepath.Join(repos, "project", "secrets", "x.txt"), "x")
	if err := os.Symlink(filepath.Join(repos, "project", "secrets"), filepath.Join(repos, "alias")); err != nil {
		t.Fatal(err)
	}

	rec := env.do(t, "GET", "/api/files/zip?root=repos&rel=project", "", nil)
	if rec.Code != 200 || rec.Header().Get("Content-Type") != "application/zip" ||
		rec.Header().Get("X-Zip-Entries") != "2" || rec.Header().Get("X-Secrets-Excluded") != "1" {
		t.Fatalf("zip = %d %v", rec.Code, rec.Header())
	}
	reader, err := zip.NewReader(bytes.NewReader(rec.Body.Bytes()), int64(rec.Body.Len()))
	if err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	for _, file := range reader.File {
		if file.Method != zip.Store {
			t.Fatalf("%s not stored", file.Name)
		}
		names[file.Name] = true
	}
	if !names["a.txt"] || !names["sub/b.txt"] {
		t.Fatalf("entries = %v", names)
	}

	for _, rel := range []string{"project/secrets", "alias"} {
		body := decodeBody(t, env.do(t, "GET", "/api/files/zip?root=repos&rel="+url.QueryEscape(rel), "", nil))
		if body["ok"] != false || body["error"] != "zip unavailable" {
			t.Fatalf("%s = %v", rel, body)
		}
	}
	normalized := decodeBody(t, env.do(t, "GET", "/api/files/zip?root=repos&rel="+url.QueryEscape("project/sub/../a.txt"), "", nil))
	if normalized["error"] != "invalid payload" {
		t.Fatalf("normalized = %v", normalized)
	}

	bigDir := filepath.Join(repos, "big")
	if err := os.MkdirAll(bigDir, 0o755); err != nil {
		t.Fatal(err)
	}
	file, err := os.Create(filepath.Join(bigDir, "sparse.bin"))
	if err != nil {
		t.Fatal(err)
	}
	if err := file.Truncate(200*1024*1024 + 1); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	tooLarge := decodeBody(t, env.do(t, "GET", "/api/files/zip?root=repos&rel=big", "", nil))
	if tooLarge["error"] != "zip-too-large" {
		t.Fatalf("too large = %v", tooLarge)
	}
}

func TestFilesSearchRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "project", "login.ts"), "")
	writeRepoFile(t, filepath.Join(repos, "other", "b.ts"), "")

	body := decodeBody(t, env.do(t, "GET", "/api/files/search?q=login", "", nil))
	if body["ok"] != true || body["truncated"] != false {
		t.Fatalf("search = %v", body)
	}
	hits := body["data"].([]any)
	if len(hits) != 1 {
		t.Fatalf("hits = %v", hits)
	}
	hit := hits[0].(map[string]any)
	if hit["root"] != "repos" || hit["rel"] != "project/login.ts" || hit["name"] != "login.ts" {
		t.Fatalf("hit = %v", hit)
	}

	empty := decodeBody(t, env.do(t, "GET", "/api/files/search?q=zzzz", "", nil))
	if empty["data"] == nil || len(empty["data"].([]any)) != 0 {
		t.Fatalf("empty = %v", empty)
	}

	long := strings.Repeat("a", 257)
	if got := decodeBody(t, env.do(t, "GET", "/api/files/search?q="+long, "", nil)); got["error"] != "invalid payload" {
		t.Fatalf("long q = %v", got)
	}
	if got := decodeBody(t, env.do(t, "GET", "/api/files/search?scope=repo:missing", "", nil)); got["error"] != "invalid payload" {
		t.Fatalf("bad scope = %v", got)
	}
	if got := decodeBody(t, env.do(t, "GET", "/api/files/search?scope=vault", "", nil)); got["error"] != "disabled" {
		t.Fatalf("vault = %v", got)
	}
}

func TestFilesContentSearchRoute(t *testing.T) {
	if _, err := exec.LookPath("rg"); err != nil {
		t.Skip("rg unavailable")
	}
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "a.txt"), "needle here\n")
	body := decodeBody(t, env.do(t, "GET", "/api/files/content-search?q=needle", "", nil))
	if body["ok"] != true {
		t.Fatalf("content = %v", body)
	}
	hits := body["data"].([]any)
	if len(hits) != 1 {
		t.Fatalf("hits = %v", hits)
	}
	hit := hits[0].(map[string]any)
	if hit["rel"] != "a.txt" || hit["line"].(float64) != 1 || hit["snippet"] != "needle here" {
		t.Fatalf("hit = %v", hit)
	}
}

func TestFilesIndexRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "a.txt"), "")
	writeRepoFile(t, filepath.Join(repos, "sub", "b.txt"), "")

	body := decodeBody(t, env.do(t, "GET", "/api/files/index?scope=all", "", nil))
	if body["ok"] != true || body["truncated"] != false {
		t.Fatalf("index = %v", body)
	}
	if body["truncatedRoots"] == nil || len(body["truncatedRoots"].([]any)) != 0 {
		t.Fatalf("truncatedRoots = %v", body["truncatedRoots"])
	}
	if len(body["data"].([]any)) != 2 || !strings.HasSuffix(body["builtAt"].(string), "Z") {
		t.Fatalf("index body = %v", body)
	}
}

func TestFilesDynamicSettings(t *testing.T) {
	env, _ := newFilesEnv(t)
	reposA := filepath.Join(env.userHome, "reposA")
	reposB := filepath.Join(env.userHome, "reposB")
	vault := filepath.Join(env.userHome, "vault")
	writeRepoFile(t, filepath.Join(reposA, "a.txt"), "a")
	writeRepoFile(t, filepath.Join(reposB, "b.txt"), "b")
	writeRepoFile(t, filepath.Join(vault, "c.txt"), "c")

	writeSettingsFile(t, env.jaxosHome, `{"reposRoot": "`+reposA+`"}`)
	body := decodeBody(t, env.do(t, "GET", fileURL("repos", ""), "", nil))
	files := body["data"].(map[string]any)["files"].([]any)
	if len(files) != 1 || files[0].(map[string]any)["name"] != "a.txt" {
		t.Fatalf("reposA = %v", files)
	}

	writeSettingsFile(t, env.jaxosHome, `{"reposRoot": "`+reposB+`", "vaultPath": "`+vault+`", "integrations": {"vault": true}}`)
	body = decodeBody(t, env.do(t, "GET", fileURL("repos", ""), "", nil))
	files = body["data"].(map[string]any)["files"].([]any)
	if len(files) != 1 || files[0].(map[string]any)["name"] != "b.txt" {
		t.Fatalf("reposB = %v", files)
	}
	vaultBody := decodeBody(t, env.do(t, "GET", fileURL("vault", ""), "", nil))
	vaultFiles := vaultBody["data"].(map[string]any)["files"].([]any)
	if len(vaultFiles) != 1 || vaultFiles[0].(map[string]any)["name"] != "c.txt" {
		t.Fatalf("vault = %v", vaultBody)
	}

	writeSettingsFile(t, env.jaxosHome, `{"reposRoot": "`+reposB+`", "vaultPath": "`+vault+`", "integrations": {"vault": false}}`)
	disabled := decodeBody(t, env.do(t, "GET", fileURL("vault", ""), "", nil))
	if disabled["error"] != "disabled" {
		t.Fatalf("disabled = %v", disabled)
	}

	writeSettingsFile(t, env.jaxosHome, "{")
	fallback := decodeBody(t, env.do(t, "GET", fileURL("repos", ""), "", nil))
	if fallback["ok"] != true {
		t.Fatalf("fallback = %v", fallback)
	}
}
