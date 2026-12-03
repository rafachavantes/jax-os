package httpapi

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
)

func writeSettingsFile(t *testing.T, jaxosHome, raw string) {
	t.Helper()
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(jaxosHome, "settings.json"), []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestSettingsGetFresh(t *testing.T) {
	env := newTestEnv(t, nil)
	rec := env.do(t, "GET", "/api/settings", "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	body := decodeBody(t, rec)
	if body["ok"] != true {
		t.Fatalf("body = %v", body)
	}
	data := body["data"].(map[string]any)
	if data["locale"] != "en-US" || data["ownerName"] != "" {
		t.Fatalf("data = %v", data)
	}
	if body["webhookConfigured"] != false {
		t.Fatalf("webhookConfigured = %v", body["webhookConfigured"])
	}
	creds := body["credentialsConfigured"].(map[string]any)
	for _, key := range []string{"claude", "codex", "opencodeGo", "agy"} {
		if creds[key] != false {
			t.Fatalf("credentials %s = %v", key, creds[key])
		}
	}
	if body["envFileState"] != "missing" {
		t.Fatalf("envFileState = %v", body["envFileState"])
	}
}

func writeEnvFile(t *testing.T, jaxosHome string, lines ...string) {
	t.Helper()
	if err := os.MkdirAll(jaxosHome, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(jaxosHome, ".env"), []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestSettingsGetWebhookFromEnvFile(t *testing.T) {
	env := newTestEnv(t, nil)
	writeEnvFile(t, env.jaxosHome, "NOTIFICATION_WEBHOOK_URL=https://example.test/hook", "NOTIFICATION_WEBHOOK_SECRET=s3cret")
	body := decodeBody(t, env.do(t, "GET", "/api/settings", "", nil))
	if body["webhookConfigured"] != true || body["envFileState"] != "ok" {
		t.Fatalf("body = %v", body)
	}
}

func TestSettingsGetExplicitEmptySecretWins(t *testing.T) {
	env := newTestEnv(t, func(opts *Options) {
		opts.LookupEnv = func(key string) (string, bool) {
			if key == "NOTIFICATION_WEBHOOK_SECRET" {
				return "", true
			}
			return "", false
		}
	})
	writeEnvFile(t, env.jaxosHome, "NOTIFICATION_WEBHOOK_URL=https://example.test/hook", "NOTIFICATION_WEBHOOK_SECRET=s3cret")
	body := decodeBody(t, env.do(t, "GET", "/api/settings", "", nil))
	if body["webhookConfigured"] != false {
		t.Fatalf("webhookConfigured = %v", body["webhookConfigured"])
	}
}

func TestSettingsGetMalformedHasNoSiblings(t *testing.T) {
	env := newTestEnv(t, nil)
	writeSettingsFile(t, env.jaxosHome, "{")
	body := decodeBody(t, env.do(t, "GET", "/api/settings", "", nil))
	if body["ok"] != false || body["error"] != "settings-malformed" || len(body) != 2 {
		t.Fatalf("body = %v", body)
	}
}

func mutationCount(t *testing.T, env *testEnv, kind string) int {
	t.Helper()
	var count int
	env.write(t, func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), "SELECT COUNT(*) FROM mutations WHERE kind = ?", kind).Scan(&count)
	})
	return count
}

func TestSettingsPut(t *testing.T) {
	t.Run("csrf", func(t *testing.T) {
		env := newTestEnv(t, nil)
		rec := env.do(t, "PUT", "/api/settings", `{"ownerName":"Ada"}`, map[string]string{"Sec-Fetch-Site": "cross-site"})
		body := decodeBody(t, rec)
		if body["ok"] != false || body["error"] != "cross-site request blocked" {
			t.Fatalf("body = %v", body)
		}
	})

	t.Run("too large", func(t *testing.T) {
		env := newTestEnv(t, nil)
		body := decodeBody(t, env.do(t, "PUT", "/api/settings", strings.Repeat("x", smallJSONCap+1), nil))
		if body["ok"] != false || body["error"] != "request too large" {
			t.Fatalf("body = %v", body)
		}
	})

	t.Run("partial merge ignores unknown top-level key", func(t *testing.T) {
		env := newTestEnv(t, nil)
		rec := env.do(t, "PUT", "/api/settings", `{"ownerName":"Ada","extraIgnoredKey":123}`, nil)
		body := decodeBody(t, rec)
		if body["ok"] != true {
			t.Fatalf("body = %v", body)
		}
		if body["data"].(map[string]any)["ownerName"] != "Ada" {
			t.Fatalf("data = %v", body["data"])
		}
		stored, err := core.ReadGeneralSettings(env.jaxosHome, env.userHome)
		if err != nil || stored.OwnerName != "Ada" {
			t.Fatalf("stored = %+v,%v", stored, err)
		}
		if got := mutationCount(t, env, "general-settings-write"); got != 1 {
			t.Fatalf("audit rows = %d", got)
		}
	})

	t.Run("malformed current file repairs from defaults", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeSettingsFile(t, env.jaxosHome, "{")
		body := decodeBody(t, env.do(t, "PUT", "/api/settings", `{"ownerName":"Ada"}`, nil))
		if body["ok"] != true {
			t.Fatalf("body = %v", body)
		}
		stored, err := core.ReadGeneralSettings(env.jaxosHome, env.userHome)
		if err != nil || stored.OwnerName != "Ada" || stored.Locale != "en-US" {
			t.Fatalf("stored = %+v,%v", stored, err)
		}
	})

	t.Run("unreadable refuses", func(t *testing.T) {
		env := newTestEnv(t, nil)
		if err := os.MkdirAll(filepath.Join(env.jaxosHome, "settings.json"), 0o700); err != nil {
			t.Fatal(err)
		}
		body := decodeBody(t, env.do(t, "PUT", "/api/settings", `{"ownerName":"Ada"}`, nil))
		if body["ok"] != false || body["error"] != "settings-unreadable" {
			t.Fatalf("body = %v", body)
		}
	})

	t.Run("unknown nested key is malformed", func(t *testing.T) {
		env := newTestEnv(t, nil)
		body := decodeBody(t, env.do(t, "PUT", "/api/settings", `{"integrations":{"bogus":true}}`, nil))
		if body["ok"] != false || body["error"] != "settings-malformed" {
			t.Fatalf("body = %v", body)
		}
	})
}

func TestTmuxConfig(t *testing.T) {
	var hits atomic.Int64
	var handler http.HandlerFunc
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		handler(w, r)
	}))
	defer server.Close()

	t.Run("disabled makes zero calls", func(t *testing.T) {
		hits.Store(0)
		env := newTestEnv(t, func(opts *Options) {
			opts.LookupEnv = func(key string) (string, bool) {
				if key == "TTYD_RO_URL" {
					return server.URL, true
				}
				if key == "TTYD_RW_URL" {
					return server.URL, true
				}
				return "", false
			}
		})
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != false || data["reachable"] != false {
			t.Fatalf("data = %v", data)
		}
		if hits.Load() != 0 {
			t.Fatalf("outbound calls = %d", hits.Load())
		}
	})

	t.Run("missing urls", func(t *testing.T) {
		env := newTestEnv(t, nil)
		writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true}}`)
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != false || data["reachable"] != false {
			t.Fatalf("data = %v", data)
		}
	})

	t.Run("reachable", func(t *testing.T) {
		hits.Store(0)
		handler = func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) }
		env := newTestEnv(t, func(opts *Options) {
			opts.LookupEnv = func(key string) (string, bool) {
				if key == "TTYD_RO_URL" {
					return server.URL, true
				}
				if key == "TTYD_RW_URL" {
					return server.URL + "/rw", true
				}
				return "", false
			}
		})
		writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true}}`)
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != true || data["reachable"] != true || data["roUrl"] != server.URL || data["rwUrl"] != server.URL+"/rw" {
			t.Fatalf("data = %v", data)
		}
		if hits.Load() != 1 {
			t.Fatalf("hits = %d", hits.Load())
		}
	})

	t.Run("503 is unreachable", func(t *testing.T) {
		handler = func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusServiceUnavailable) }
		env := newTestEnv(t, func(opts *Options) {
			opts.LookupEnv = func(key string) (string, bool) {
				if key == "TTYD_RO_URL" {
					return server.URL, true
				}
				if key == "TTYD_RW_URL" {
					return server.URL, true
				}
				return "", false
			}
		})
		writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true}}`)
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != true || data["reachable"] != false {
			t.Fatalf("data = %v", data)
		}
	})

	t.Run("hang is unreachable", func(t *testing.T) {
		block := make(chan struct{})
		defer close(block)
		handler = func(w http.ResponseWriter, r *http.Request) { <-block }
		env := newTestEnv(t, func(opts *Options) {
			opts.HTTPClient = &http.Client{Timeout: 50 * time.Millisecond}
			opts.LookupEnv = func(key string) (string, bool) {
				if key == "TTYD_RO_URL" {
					return server.URL, true
				}
				if key == "TTYD_RW_URL" {
					return server.URL, true
				}
				return "", false
			}
		})
		writeSettingsFile(t, env.jaxosHome, `{"integrations":{"ttyd":true}}`)
		data := dataOf(t, env.do(t, "GET", "/api/tmux/config", "", nil))
		if data["configured"] != true || data["reachable"] != false {
			t.Fatalf("data = %v", data)
		}
	})
}
