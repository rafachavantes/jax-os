package core

import (
	"os"
	"path/filepath"
	"testing"
)

func lookupMap(m map[string]string) func(string) (string, bool) {
	return func(k string) (string, bool) {
		v, ok := m[k]
		return v, ok
	}
}

func writeEnvFile(t *testing.T, home, content string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(home, ".env"), []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestJaxosHome(t *testing.T) {
	userHome := "/home/u"
	if got := JaxosHome("/cli", "/env", userHome); got != "/cli" {
		t.Fatalf("cli override: %q", got)
	}
	if got := JaxosHome("", "/env", userHome); got != "/env" {
		t.Fatalf("env override: %q", got)
	}
	if got := JaxosHome("", "", userHome); got != filepath.Join(userHome, ".jax-os") {
		t.Fatalf("fallback: %q", got)
	}
}

func TestEnvFileStatus(t *testing.T) {
	t.Run("missing", func(t *testing.T) {
		if got := EnvFileStatus(t.TempDir()); got != EnvFileMissing {
			t.Fatalf("got %q", got)
		}
	})
	t.Run("symlink", func(t *testing.T) {
		home := t.TempDir()
		target := filepath.Join(home, "target")
		if err := os.WriteFile(target, []byte("A=1\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(target, filepath.Join(home, ".env")); err != nil {
			t.Fatal(err)
		}
		if got := EnvFileStatus(home); got != EnvFileNotRegular {
			t.Fatalf("got %q", got)
		}
	})
	t.Run("bad mode", func(t *testing.T) {
		home := t.TempDir()
		writeEnvFile(t, home, "A=1\n")
		if err := os.Chmod(filepath.Join(home, ".env"), 0o644); err != nil {
			t.Fatal(err)
		}
		if got := EnvFileStatus(home); got != EnvFileBadMode {
			t.Fatalf("got %q", got)
		}
	})
	t.Run("ok", func(t *testing.T) {
		home := t.TempDir()
		writeEnvFile(t, home, "A=1\n")
		if got := EnvFileStatus(home); got != EnvFileOK {
			t.Fatalf("got %q", got)
		}
	})
}

func TestParseEnvValue(t *testing.T) {
	cases := []struct {
		text, key, want string
		found           bool
	}{
		{"A=val\nB=two\n", "A", "val", true},
		{"A=  spaced  \n", "A", "spaced", true},
		{"A=\u00a0v\u00a0\n", "A", "v", true},
		{"A=\"quoted\"\n", "A", "quoted", true},
		{"A=\"a\"b\"\n", "A", `a"b`, true},
		{"A=\"\n", "A", `"`, true},
		{"B=1\n", "A", "", false},
	}
	for _, tc := range cases {
		got, found := ParseEnvValue(tc.text, tc.key)
		if got != tc.want || found != tc.found {
			t.Fatalf("ParseEnvValue(%q,%q) = (%q,%v), want (%q,%v)", tc.text, tc.key, got, found, tc.want, tc.found)
		}
	}
}

func TestPreloadEnv(t *testing.T) {
	home := t.TempDir()
	writeEnvFile(t, home,
		"LINEAR_API_KEY=linear\nOPENCODE_GO_API_KEY=go\nTYPESAFE_API=ts\nTTYD_RO_URL=http://ro\nTTYD_RW_URL=http://rw\n")
	env := map[string]string{"LINEAR_API_KEY": "from-process", "OPENCODE_GO_API_KEY": ""}
	snap := PreloadEnv(home, lookupMap(env))
	if got := snap.Get("LINEAR_API_KEY"); got != "from-process" {
		t.Fatalf("process env must win, got %q", got)
	}
	if got := snap.Get("OPENCODE_GO_API_KEY"); got != "go" {
		t.Fatalf("empty process env must fall back, got %q", got)
	}
	if got := snap.Get("TYPESAFE_API"); got != "ts" {
		t.Fatalf("got %q", got)
	}
	if got := snap.Get("TTYD_RO_URL"); got != "http://ro" {
		t.Fatalf("got %q", got)
	}
}

func TestPreloadEnvSkipsInsecureFile(t *testing.T) {
	home := t.TempDir()
	writeEnvFile(t, home, "LINEAR_API_KEY=linear\n")
	if err := os.Chmod(filepath.Join(home, ".env"), 0o644); err != nil {
		t.Fatal(err)
	}
	snap := PreloadEnv(home, lookupMap(map[string]string{}))
	if got := snap.Get("LINEAR_API_KEY"); got != "" {
		t.Fatalf("insecure file must be skipped, got %q", got)
	}
}

func TestHotReadAndWebhook(t *testing.T) {
	home := t.TempDir()
	writeEnvFile(t, home,
		"NOTIFICATION_WEBHOOK_URL=https://hook\nNOTIFICATION_WEBHOOK_SECRET=secret\n")
	got, ok := HotReadVarWith(home, "NOTIFICATION_WEBHOOK_SECRET", lookupMap(map[string]string{}))
	if got != "secret" || !ok {
		t.Fatalf("got (%q,%v)", got, ok)
	}
	if !WebhookConfiguredWith(home, lookupMap(map[string]string{})) {
		t.Fatal("expected configured")
	}

	explicitEmpty := lookupMap(map[string]string{
		"NOTIFICATION_WEBHOOK_URL":    "https://hook",
		"NOTIFICATION_WEBHOOK_SECRET": "",
	})
	got, ok = HotReadVarWith(home, "NOTIFICATION_WEBHOOK_SECRET", explicitEmpty)
	if got != "" || ok {
		t.Fatalf("explicit empty must win, got (%q,%v)", got, ok)
	}
	if WebhookConfiguredWith(home, explicitEmpty) {
		t.Fatal("explicit empty secret must disable webhook")
	}

	if err := os.Chmod(filepath.Join(home, ".env"), 0o644); err != nil {
		t.Fatal(err)
	}
	if WebhookConfiguredWith(home, lookupMap(map[string]string{})) {
		t.Fatal("insecure .env must not configure webhook")
	}
}
