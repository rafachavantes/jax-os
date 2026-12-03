package core

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func writeCred(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestNativeCredentialsConfigured(t *testing.T) {
	now := time.Now()
	nowMs := now.UnixMilli()
	future := now.Add(10 * time.Minute).UnixMilli()
	soon := now.Add(time.Minute).UnixMilli()

	home := t.TempDir()
	writeCred(t, filepath.Join(home, ".claude", ".credentials.json"),
		fmt.Sprintf(`{"claudeAiOauth":{"accessToken":"tok","expiresAt":%d}}`, future))
	writeCred(t, filepath.Join(home, ".codex", "auth.json"),
		`{"tokens":{"access_token":"tok"}}`)
	writeCred(t, filepath.Join(home, ".gemini", "antigravity-cli", "antigravity-oauth-token"),
		fmt.Sprintf(`{"token":{"access_token":"tok","expiry":%q}}`, now.Add(10*time.Minute).Format(time.RFC3339)))

	got := NativeCredentialsConfigured(home, "go-key", nowMs)
	want := CredentialsConfigured{Claude: true, Codex: true, OpencodeGo: true, Agy: true}
	if got != want {
		t.Fatalf("got %+v", got)
	}

	empty := NativeCredentialsConfigured(t.TempDir(), "", nowMs)
	if empty != (CredentialsConfigured{}) {
		t.Fatalf("empty home got %+v", empty)
	}

	home = t.TempDir()
	writeCred(t, filepath.Join(home, ".claude", ".credentials.json"),
		fmt.Sprintf(`{"claudeAiOauth":{"accessToken":"tok","expiresAt":%d}}`, soon))
	writeCred(t, filepath.Join(home, ".codex", "auth.json"), `{"tokens":{}}`)
	writeCred(t, filepath.Join(home, ".gemini", "antigravity-cli", "antigravity-oauth-token"),
		`{"token":{"access_token":"tok","expiry":"not-a-date"}}`)
	got = NativeCredentialsConfigured(home, "", nowMs)
	if got != (CredentialsConfigured{}) {
		t.Fatalf("invalid credentials got %+v", got)
	}
}

func TestParseClaudeCredsMissingToken(t *testing.T) {
	if _, err := ParseClaudeCreds([]byte(`{"claudeAiOauth":{}}`), 0); err == nil {
		t.Fatal("expected error")
	}
	if _, err := ParseClaudeCreds([]byte(`not json`), 0); err == nil {
		t.Fatal("expected error")
	}
}

func TestParseGeminiCredsExpiryAbsent(t *testing.T) {
	if _, err := ParseGeminiCreds([]byte(`{"token":{"access_token":"tok"}}`), 0); err != nil {
		t.Fatalf("absent expiry: %v", err)
	}
}

func TestParseCredsRejectsMalformedExpiryTypes(t *testing.T) {
	if _, err := ParseClaudeCreds([]byte(`{"claudeAiOauth":{"accessToken":"tok","expiresAt":"0"}}`), 0); err == nil {
		t.Fatal("expected error for string expiresAt")
	}
	if _, err := ParseGeminiCreds([]byte(`{"token":{"access_token":"tok","expiry":0}}`), 0); err == nil {
		t.Fatal("expected error for numeric expiry")
	}
}
