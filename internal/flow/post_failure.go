package flow

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/url"
	"strings"
	"syscall"
	"time"
	"unicode"
)

const workflowPostTargetLimit = 128

type workflowPostError struct {
	summary string
	cause   error
}

func (e *workflowPostError) Error() string { return e.summary }
func (e *workflowPostError) Unwrap() error { return e.cause }

func newWorkflowPostError(target string, elapsed time.Duration, cause error) *workflowPostError {
	return &workflowPostError{
		summary: fmt.Sprintf("POST %s elapsed_ms=%d kind=%s", workflowPostTarget(target), elapsed.Milliseconds(), workflowPostFailureKind(cause)),
		cause:   cause,
	}
}

func workflowPostFailureKind(err error) string {
	if errors.Is(err, context.DeadlineExceeded) {
		return "timeout"
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return "timeout"
	}
	if errors.Is(err, syscall.ECONNREFUSED) {
		return "connection-refused"
	}
	return "other"
}

func workflowPostTarget(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return "<redacted>"
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return "<redacted>"
	}
	if u.Hostname() == "" || hasURLControl(raw) {
		return "<redacted>"
	}
	path := u.EscapedPath()
	switch path {
	case "/api/workflow/events", "/api/workflow/checkpoints/restore":
	default:
		path = "/<redacted>"
	}
	target := scheme + "://" + u.Host + path
	if len(target) > workflowPostTargetLimit || hasURLControl(target) {
		return "<redacted>"
	}
	return target
}

func hasURLControl(s string) bool {
	for _, r := range s {
		if unicode.IsControl(r) {
			return true
		}
	}
	return false
}

func (e *Env) postWorkflow(url string, payload any) (int, map[string]any, error) {
	start := time.Now()
	status, decoded, err := e.post(url, payload)
	if err != nil {
		elapsed := time.Since(start)
		var rejected *HubRejected
		if errors.As(err, &rejected) {
			return status, decoded, err
		}
		return status, decoded, newWorkflowPostError(url, elapsed, err)
	}
	return status, decoded, nil
}
