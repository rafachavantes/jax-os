package flow

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"time"
)

func httpClient() *http.Client { return &http.Client{Timeout: 5 * time.Second} }

func decodeBody(body io.Reader) map[string]any {
	data, _ := io.ReadAll(io.LimitReader(body, 1<<20))
	var decoded map[string]any
	if err := json.Unmarshal(data, &decoded); err != nil {
		return map[string]any{}
	}
	return decoded
}

func defaultPost(url string, payload any) (int, map[string]any, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return 0, nil, err
	}
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return 0, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := httpClient().Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	return resp.StatusCode, decodeBody(resp.Body), nil
}

func defaultGet(url string) (int, map[string]any, error) {
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		return 0, nil, err
	}
	resp, err := httpClient().Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	return resp.StatusCode, decodeBody(resp.Body), nil
}

func (e *Env) post(url string, payload any) (int, map[string]any, error) {
	if e.Post == nil {
		return 0, nil, errors.New("post unavailable")
	}
	return e.Post(url, payload)
}

func (e *Env) getURL(url string) (int, map[string]any, error) {
	if e.Get == nil {
		return 0, nil, errors.New("get unavailable")
	}
	return e.Get(url)
}

// PostEvent mirrors scripts/jaxflow_common.py `_post_event`: a 409 counts as
// delivered (another writer claimed the terminal row); every other non-2xx or
// non-`ok:true` body raises HubRejected.
func (e *Env) PostEvent(event map[string]any) (map[string]any, error) {
	status, decoded, err := e.postWorkflow(e.EventsURL, event)
	if err != nil {
		return nil, err
	}
	if status == http.StatusConflict {
		return map[string]any{"ok": false, "claimed": true}, nil
	}
	if status < 200 || status >= 300 || decoded == nil || decoded["ok"] != true {
		msg := ""
		if decoded != nil {
			if s, ok := decoded["error"].(string); ok {
				msg = s
			}
		}
		return nil, &HubRejected{Status: status, Detail: msg}
	}
	return decoded, nil
}

func (e *Env) hubRefusal(err error) *Refusal {
	var rejected *HubRejected
	if errors.As(err, &rejected) {
		return &Refusal{Code: bound("hub-rejected: "+rejected.Error(), 200)}
	}
	var transport *workflowPostError
	if errors.As(err, &transport) {
		return Refuse("hub-unreachable", "hint: "+transport.Error())
	}
	return Refuse("hub-unreachable")
}

func (e *Env) hubRetryRefusal(err error, retryMsg string) *Refusal {
	refusal := e.hubRefusal(err)
	var rejected *HubRejected
	if errors.As(err, &rejected) && rejected.Status < 500 {
		return refusal
	}
	e.printLine("%s\n", retryMsg)
	if rejected != nil {
		refusal.Hint = "hint: " + bound(err.Error(), 200)
	}
	return refusal
}
