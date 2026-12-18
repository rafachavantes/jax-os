package httpapi

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

type filesSearchRoute struct {
	name    string
	path    string
	content bool
}

func writeSearchSettings(t *testing.T, env *testEnv, repos, vault string, vaultEnabled bool) {
	t.Helper()
	writeSettingsFile(t, env.jaxosHome, fmt.Sprintf(
		`{"reposRoot": %q, "vaultPath": %q, "integrations": {"vault": %t}}`,
		repos, vault, vaultEnabled,
	))
}

func searchRequestURL(path string, params map[string]string) string {
	values := url.Values{}
	for key, value := range params {
		values.Set(key, value)
	}
	return path + "?" + values.Encode()
}

func assertSearchError(t *testing.T, rec *httptest.ResponseRecorder, want string) {
	t.Helper()
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	body := decodeBody(t, rec)
	if len(body) != 2 || body["ok"] != false || body["error"] != want {
		t.Fatalf("body = %v, want ok=false error=%q", body, want)
	}
}

func assertSearchHits(t *testing.T, rec *httptest.ResponseRecorder, want []any) {
	t.Helper()
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	body := decodeBody(t, rec)
	if len(body) != 3 || body["ok"] != true || body["truncated"] != false {
		t.Fatalf("body = %v, want ok=true truncated=false", body)
	}
	data, ok := body["data"].([]any)
	if !ok {
		t.Fatalf("data = %v, want array", body["data"])
	}
	if !reflect.DeepEqual(data, want) {
		t.Fatalf("data = %v, want %v", data, want)
	}
}

func expectedSearchHit(content bool, root, rel, name, snippet string) map[string]any {
	if content {
		return map[string]any{"root": root, "rel": rel, "line": float64(1), "snippet": snippet}
	}
	return map[string]any{"root": root, "rel": rel, "name": name}
}

func TestFilesSearchRequests(t *testing.T) {
	routes := []filesSearchRoute{
		{name: "search", path: "/api/files/search"},
		{name: "content-search", path: "/api/files/content-search", content: true},
	}
	for _, route := range routes {
		t.Run(route.name, func(t *testing.T) {
			env, repos := newFilesEnv(t)
			vault := filepath.Join(env.userHome, "vault")
			outside := filepath.Join(env.userHome, "outside", "needle-outside.txt")
			writeRepoFile(t, filepath.Join(repos, "needle-repo.txt"), "needle in repo fixture\n")
			writeRepoFile(t, filepath.Join(vault, "needle-vault.txt"), "needle in vault fixture\n")
			writeRepoFile(t, outside, "needle outside both roots\n")
			if err := os.Symlink(outside, filepath.Join(repos, "needle-link.txt")); err != nil {
				t.Fatal(err)
			}

			do := func(scope, q string) *httptest.ResponseRecorder {
				return env.do(t, "GET", searchRequestURL(route.path, map[string]string{"scope": scope, "q": q}), "", nil)
			}

			long256 := strings.Repeat("é", 128)
			assertSearchError(t, do("vault", long256), "disabled")
			assertSearchError(t, do("vault", long256+"x"), "invalid payload")
			assertSearchError(t, do("repo:missing", "needle"), "invalid payload")

			if route.content {
				if _, err := exec.LookPath("rg"); err != nil {
					t.Skip("rg unavailable")
				}
			}

			writeSearchSettings(t, env, repos, vault, true)
			assertSearchHits(t, do("vault", "needle"), []any{
				expectedSearchHit(route.content, "vault", "needle-vault.txt", "needle-vault.txt", "needle in vault fixture"),
			})

			writeSearchSettings(t, env, repos, vault, false)
			assertSearchError(t, do("vault", "needle"), "disabled")
			assertSearchHits(t, do("all", "needle"), []any{
				expectedSearchHit(route.content, "repos", "needle-repo.txt", "needle-repo.txt", "needle in repo fixture"),
			})
			assertSearchHits(t, do("all", "nomatch-zzz"), []any{})

			writeRepoFile(t, filepath.Join(repos, "project", "needle-inside.txt"), "needle in project fixture\n")
			assertSearchHits(t, do("repo:project", "needle"), []any{
				expectedSearchHit(route.content, "repos", "project/needle-inside.txt", "needle-inside.txt", "needle in project fixture"),
			})

			req := request("GET", searchRequestURL(route.path, map[string]string{"scope": "all", "q": "needle"}), "")
			ctx, cancel := context.WithCancel(req.Context())
			cancel()
			req = req.WithContext(ctx)
			rec := httptest.NewRecorder()
			env.srv.Handler().ServeHTTP(rec, req)
			assertSearchError(t, rec, "search cancelled")

			missingRepos := filepath.Join(env.userHome, "missing-repos")
			writeSearchSettings(t, env, missingRepos, vault, false)
			wantUnavailable := "file search unavailable"
			if route.content {
				wantUnavailable = "content search unavailable"
			}
			assertSearchError(t, do("all", "needle"), wantUnavailable)
		})
	}
}
