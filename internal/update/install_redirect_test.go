package update

import (
	"bytes"
	"net/http"
	"path"
	"strconv"
	"strings"
	"testing"
	"time"
)

var redirectChainStatuses = []int{
	http.StatusMovedPermanently,
	http.StatusFound,
	http.StatusSeeOther,
	http.StatusTemporaryRedirect,
	http.StatusPermanentRedirect,
}

func registerRedirectChain(f *installFixture, method, start string, statuses []int, target string) {
	f.t.Helper()
	current := start
	dir := path.Dir(start)
	for i, status := range statuses {
		status := status
		location := target
		next := target
		if i < len(statuses)-1 {
			location = "hop" + strconv.Itoa(i+1)
			next = path.Join(dir, location)
		}
		f.route(method, current, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Location", location)
			w.WriteHeader(status)
		})
		current = next
	}
}

func assertRefusedInstall(t *testing.T, f *installFixture, wantErr string) {
	t.Helper()
	_, stderr, code := f.runScript(t, nil, 20*time.Second)
	if code != 1 || !strings.Contains(stderr, wantErr) {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	data, mode := f.installedBytes(t)
	if string(data) != "OLD" || mode != 0o600 {
		t.Fatalf("destination changed: %q mode %o", data, mode)
	}
}

func TestInstallRedirectChain(t *testing.T) {
	t.Run("five redirects per request", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		registerRedirectChain(f, "HEAD", "/latest", redirectChainStatuses, "/tag/v0.2.0")
		registerRedirectChain(f, "GET", "/download/v0.2.0/jaxos-linux-amd64", redirectChainStatuses, "/tag/v9.9.9")
		registerRedirectChain(f, "GET", "/download/v0.2.0/checksums.txt", []int{http.StatusFound}, "sums")
		binary := f.binary
		checksum := f.checksum
		f.route("GET", "/tag/v9.9.9", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write(binary)
		})
		f.route("GET", "/download/v0.2.0/sums", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(checksum + "  jaxos-linux-amd64\n"))
		})
		_, stderr, code := f.runScript(t, nil, 30*time.Second)
		if code != 0 {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		data, mode := f.installedBytes(t)
		if !bytes.Equal(data, binary) || mode != 0o755 {
			t.Fatalf("installed = %q mode %o", data, mode)
		}
		for _, p := range []string{"/latest", "/hop1", "/hop2", "/hop3", "/hop4"} {
			if hits := f.hitCount("HEAD", p); hits != 1 {
				t.Fatalf("HEAD %s hits = %d", p, hits)
			}
		}
		for _, p := range []string{
			"/download/v0.2.0/jaxos-linux-amd64",
			"/download/v0.2.0/hop1", "/download/v0.2.0/hop2", "/download/v0.2.0/hop3", "/download/v0.2.0/hop4",
			"/tag/v9.9.9",
		} {
			if hits := f.hitCount("GET", p); hits != 1 {
				t.Fatalf("GET %s hits = %d", p, hits)
			}
		}
		for _, p := range []string{"/download/v0.2.0/checksums.txt", "/download/v0.2.0/sums"} {
			if hits := f.hitCount("GET", p); hits != 1 {
				t.Fatalf("GET %s hits = %d", p, hits)
			}
		}
		if hits := f.hitCount("HEAD", "/tag/v0.2.0"); hits != 0 {
			t.Fatalf("HEAD tag page hits = %d", hits)
		}
		if hits := f.totalHits(); hits != 13 {
			t.Fatalf("total hits = %d", hits)
		}
	})

	sixRedirects := append(append([]int{}, redirectChainStatuses...), http.StatusFound)

	t.Run("sixth discovery redirect refused", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		registerRedirectChain(f, "HEAD", "/latest", sixRedirects, "/tag/v0.2.0")
		assertRefusedInstall(t, f, "redirect-blocked")
		if hits := f.hitCount("HEAD", "/tag/v0.2.0"); hits != 0 {
			t.Fatalf("HEAD tag page hits = %d", hits)
		}
		if hits := f.totalHits(); hits != 6 {
			t.Fatalf("total hits = %d", hits)
		}
	})

	t.Run("sixth asset redirect refused", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		registerRedirectChain(f, "GET", "/download/v0.2.0/jaxos-linux-amd64", sixRedirects, "/overflow")
		assertRefusedInstall(t, f, "redirect-blocked")
		if hits := f.hitCount("GET", "/overflow"); hits != 0 {
			t.Fatalf("overflow hits = %d", hits)
		}
		if hits := f.hitCount("GET", "/download/v0.2.0/checksums.txt"); hits != 0 {
			t.Fatalf("checksum hits = %d", hits)
		}
	})

	t.Run("terminal asset status refused", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		f.route("GET", "/download/v0.2.0/jaxos-linux-amd64", func(w http.ResponseWriter, _ *http.Request) {
			http.Error(w, "boom", http.StatusInternalServerError)
		})
		assertRefusedInstall(t, f, "http-status")
		if hits := f.hitCount("GET", "/download/v0.2.0/checksums.txt"); hits != 0 {
			t.Fatalf("checksum hits = %d", hits)
		}
	})

	t.Run("terminal discovery status refused", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		f.route("HEAD", "/latest", func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusOK)
		})
		assertRefusedInstall(t, f, "invalid-release-url")
		if hits := f.hitCount("GET", "/download/v0.2.0/jaxos-linux-amd64"); hits != 0 {
			t.Fatalf("binary hits = %d", hits)
		}
		if hits := f.hitCount("GET", "/download/v0.2.0/checksums.txt"); hits != 0 {
			t.Fatalf("checksum hits = %d", hits)
		}
	})

	t.Run("disallowed asset redirect refused", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		other := newInstallFixture(t, "v0.2.0")
		f.route("GET", "/download/v0.2.0/jaxos-linux-amd64", func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Location", other.server.URL+"/steal")
			w.WriteHeader(http.StatusFound)
		})
		assertRefusedInstall(t, f, "redirect-blocked")
		if hits := other.totalHits(); hits != 0 {
			t.Fatalf("other server hits = %d", hits)
		}
	})

	t.Run("malformed asset location refused", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		f.route("GET", "/download/v0.2.0/jaxos-linux-amd64", func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Location", "../other")
			w.WriteHeader(http.StatusFound)
		})
		assertRefusedInstall(t, f, "redirect-invalid")
	})

	t.Run("malformed release tag refused", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		f.route("HEAD", "/latest", func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Location", "/tag/not-a-version")
			w.WriteHeader(http.StatusFound)
		})
		assertRefusedInstall(t, f, "invalid-release-url")
		if hits := f.hitCount("HEAD", "/tag/not-a-version"); hits != 0 {
			t.Fatalf("tag page hits = %d", hits)
		}
		if hits := f.hitCount("GET", "/download/v0.2.0/jaxos-linux-amd64"); hits != 0 {
			t.Fatalf("binary hits = %d", hits)
		}
		if hits := f.hitCount("GET", "/download/v0.2.0/checksums.txt"); hits != 0 {
			t.Fatalf("checksum hits = %d", hits)
		}
		if hits := f.totalHits(); hits != 1 {
			t.Fatalf("total hits = %d", hits)
		}
	})
}
