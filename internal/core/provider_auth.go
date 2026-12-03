package core

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"time"
)

var (
	errMissingCredentials = errors.New("missing-credentials")
	errExpired            = errors.New("expired")
)

type CredentialsConfigured struct {
	Claude     bool `json:"claude"`
	Codex      bool `json:"codex"`
	OpencodeGo bool `json:"opencodeGo"`
	Agy        bool `json:"agy"`
}

func jsonNumber(v any) (float64, bool) {
	f, ok := v.(float64)
	if !ok || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	return f, true
}

func jsonString(v any) (string, bool) {
	s, ok := v.(string)
	return s, ok
}

func asObject(v any) map[string]any {
	m, _ := v.(map[string]any)
	if m == nil {
		return map[string]any{}
	}
	return m
}

// ParseClaudeCreds returns the access token when it is present and not within
// five minutes of expiry.
func ParseClaudeCreds(raw []byte, nowMs int64) (string, error) {
	var root any
	if err := json.Unmarshal(raw, &root); err != nil {
		return "", errMissingCredentials
	}
	oauth := asObject(asObject(root)["claudeAiOauth"])
	token, ok := jsonString(oauth["accessToken"])
	if !ok || token == "" {
		return "", errMissingCredentials
	}
	if rawExp, exists := oauth["expiresAt"]; exists && rawExp != nil {
		exp, ok := jsonNumber(rawExp)
		if !ok {
			return "", errMissingCredentials
		}
		if exp-float64(nowMs) < 5*60_000 {
			return "", errExpired
		}
	}
	return token, nil
}

// ParseCodexCreds returns tokens.access_token when present.
func ParseCodexCreds(raw []byte) (string, error) {
	var root any
	if err := json.Unmarshal(raw, &root); err != nil {
		return "", errMissingCredentials
	}
	tokens := asObject(asObject(root)["tokens"])
	token, ok := jsonString(tokens["access_token"])
	if !ok || token == "" {
		return "", errMissingCredentials
	}
	return token, nil
}

// ParseGeminiCreds returns token.access_token when present and its optional
// RFC3339 expiry is more than five minutes away.
func ParseGeminiCreds(raw []byte, nowMs int64) (string, error) {
	var root any
	if err := json.Unmarshal(raw, &root); err != nil {
		return "", errMissingCredentials
	}
	tokenBlock := asObject(asObject(root)["token"])
	token, ok := jsonString(tokenBlock["access_token"])
	if !ok || token == "" {
		return "", errMissingCredentials
	}
	if rawExp, exists := tokenBlock["expiry"]; exists && rawExp != nil {
		expiry, ok := jsonString(rawExp)
		if !ok {
			return "", errMissingCredentials
		}
		ms, err := time.Parse(time.RFC3339, expiry)
		if err != nil {
			return "", errMissingCredentials
		}
		if ms.UnixMilli()-nowMs < 5*60_000 {
			return "", errExpired
		}
	}
	return token, nil
}

func readCredFile(path string) ([]byte, error) {
	return os.ReadFile(path)
}

// NativeCredentialsConfigured mirrors nativeCredentialsConfigured: read-only
// booleans, never token values.
func NativeCredentialsConfigured(userHome, opencodeGoKey string, nowMs int64) CredentialsConfigured {
	out := CredentialsConfigured{OpencodeGo: opencodeGoKey != ""}
	if raw, err := readCredFile(filepath.Join(userHome, ".claude", ".credentials.json")); err == nil {
		if _, err := ParseClaudeCreds(raw, nowMs); err == nil {
			out.Claude = true
		}
	}
	if raw, err := readCredFile(filepath.Join(userHome, ".codex", "auth.json")); err == nil {
		if _, err := ParseCodexCreds(raw); err == nil {
			out.Codex = true
		}
	}
	if raw, err := readCredFile(filepath.Join(userHome, ".gemini", "antigravity-cli", "antigravity-oauth-token")); err == nil {
		if _, err := ParseGeminiCreds(raw, nowMs); err == nil {
			out.Agy = true
		}
	}
	return out
}
