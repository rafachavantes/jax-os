//go:build embedweb

package main

import (
	"io"
	"net/http"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var assetsScriptSrc = regexp.MustCompile(`<script[^>]+src="(/assets/[^"]+\.js)"`)

func TestEmbeddedWebServesIndexAndAssets(t *testing.T) {
	root := t.TempDir()
	isolateCliEnv(t, root)
	userHome := filepath.Join(root, "home")
	t.Setenv("HOME", userHome)
	home := filepath.Join(root, "jaxos")

	addr, cancel, errCh := startServe(t, home, userHome)
	defer stopServe(t, cancel, errCh)
	base := "http://" + addr.String()

	indexResp, err := http.Get(base + "/")
	if err != nil {
		t.Fatal(err)
	}
	indexBody, err := io.ReadAll(indexResp.Body)
	_ = indexResp.Body.Close()
	if err != nil {
		t.Fatal(err)
	}
	if indexResp.StatusCode != http.StatusOK {
		t.Fatalf("GET / status = %d", indexResp.StatusCode)
	}
	indexHTML := string(indexBody)
	if !strings.Contains(strings.ToLower(indexHTML), "<!doctype html") {
		t.Fatalf("GET / did not serve index.html: %.200s", indexHTML)
	}
	match := assetsScriptSrc.FindStringSubmatch(indexHTML)
	if match == nil {
		t.Fatalf("index.html does not reference an /assets/*.js script: %.500s", indexHTML)
	}
	assetSrc := match[1]

	assetResp, err := http.Get(base + assetSrc)
	if err != nil {
		t.Fatal(err)
	}
	assetBody, err := io.ReadAll(assetResp.Body)
	_ = assetResp.Body.Close()
	if err != nil {
		t.Fatal(err)
	}
	if assetResp.StatusCode != http.StatusOK {
		t.Fatalf("GET %s status = %d", assetSrc, assetResp.StatusCode)
	}
	if contentType := assetResp.Header.Get("Content-Type"); !strings.Contains(contentType, "javascript") {
		t.Fatalf("GET %s Content-Type = %q", assetSrc, contentType)
	}
	if len(assetBody) == 0 {
		t.Fatalf("GET %s returned an empty body", assetSrc)
	}
	// A JS bundle may legitimately embed the literal string "<html" (Monaco language
	// definitions); only an HTML document served as the SPA fallback starts with it.
	trimmedBody := strings.ToLower(strings.TrimSpace(string(assetBody)))
	if strings.HasPrefix(trimmedBody, "<!doctype html") || strings.HasPrefix(trimmedBody, "<html") {
		t.Fatalf("GET %s served HTML instead of JavaScript", assetSrc)
	}
}
