package workflow

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"net/http"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// NotificationTarget is the owner's own webhook receiver.
type NotificationTarget struct {
	URL    string
	Secret string
}

// ForwardResult mirrors the TS forwardNotification return shape.
type ForwardResult struct {
	OK     bool
	Status int
	Error  string
}

// ResolveWebhookTarget checks the integration switch first, then resolves the
// URL and secret with hot-read precedence: process env wins, otherwise a fresh
// $JAXOS_HOME/.env read.
func ResolveWebhookTarget(jaxosHome string, lookupEnv func(string) (string, bool), webhookEnabled bool) (NotificationTarget, bool) {
	if !webhookEnabled {
		return NotificationTarget{}, false
	}
	url, urlOK := core.HotReadVarWith(jaxosHome, "NOTIFICATION_WEBHOOK_URL", lookupEnv)
	secret, secretOK := core.HotReadVarWith(jaxosHome, "NOTIFICATION_WEBHOOK_SECRET", lookupEnv)
	if !urlOK || !secretOK {
		return NotificationTarget{}, false
	}
	return NotificationTarget{URL: url, Secret: secret}, true
}

// SignBody returns "sha256=" + hex(HMAC-SHA256(secret, body)).
func SignBody(body []byte, key string) string {
	mac := hmac.New(sha256.New, []byte(key))
	_, _ = mac.Write(body)
	return "sha256=" + hex.EncodeToString(mac.Sum(nil))
}

// ForwardNotification performs exactly one bounded POST and never panics.
func ForwardNotification(ctx context.Context, client *http.Client, bodyBytes []byte, target NotificationTarget) ForwardResult {
	if client == nil {
		client = http.DefaultClient
	}
	reqCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, target.URL, bytes.NewReader(bodyBytes))
	if err != nil {
		return ForwardResult{Error: err.Error()}
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Hub-Signature-256", SignBody(bodyBytes, target.Secret))
	resp, err := client.Do(req)
	if err != nil {
		return ForwardResult{Error: err.Error()}
	}
	defer func() { _ = resp.Body.Close() }()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		return ForwardResult{OK: true, Status: resp.StatusCode}
	}
	return ForwardResult{Status: resp.StatusCode, Error: "gateway responded " + resp.Status}
}
