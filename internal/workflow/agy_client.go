package workflow

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"golang.org/x/sys/unix"
)

const (
	agyRegisterTimeout       = 1 * time.Second
	agyCallbackClientTimeout = 12 * time.Second
	agyDeliveredBatchTimeout = 200 * time.Millisecond
)

// AgyDeliveryStatus holds the point-in-time batch delivery snapshot returned
// by POST /agy-delivered.
type AgyDeliveryStatus struct {
	Delivered map[string]bool
	InFlight  map[string]bool
}

var (
	clientPeerUIDFunc = readUnixPeerUID
	clientExpectedUID = func() uint32 { return uint32(os.Getuid()) }
)

func newAgyUnixClient(sockPath string, timeout time.Duration) *http.Client {
	transport := &http.Transport{
		Proxy:             nil,
		DisableKeepAlives: true,
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			if sockPath == "" || !filepath.IsAbs(sockPath) {
				return nil, fmt.Errorf("%w: socket path must be absolute", ErrUnsafePath)
			}
			cleanPath := filepath.Clean(sockPath)
			dirFD, err := OpenDirNoFollow(filepath.Dir(cleanPath))
			if err != nil {
				return nil, err
			}
			defer func() { _ = unix.Close(dirFD) }()

			expectedUID := clientExpectedUID()
			var st unix.Stat_t
			if err := unix.Fstatat(dirFD, filepath.Base(cleanPath), &st, unix.AT_SYMLINK_NOFOLLOW); err != nil {
				return nil, err
			}
			if st.Mode&unix.S_IFMT != unix.S_IFSOCK || st.Uid != expectedUID {
				return nil, fmt.Errorf("%w: target is not an owner-owned unix socket", ErrUnsafePath)
			}

			conn, err := (&net.Dialer{}).DialContext(ctx, "unix", cleanPath)
			if err != nil {
				return nil, err
			}
			uconn, ok := conn.(*net.UnixConn)
			if !ok {
				_ = conn.Close()
				return nil, errors.New("unexpected non-unix connection")
			}
			peerUID, err := clientPeerUIDFunc(uconn)
			if err != nil || peerUID != expectedUID {
				_ = conn.Close()
				return nil, errors.New("unix socket peer uid mismatch")
			}
			return conn, nil
		},
	}
	return &http.Client{
		Transport: transport,
		Timeout:   timeout,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

func postAgyUnixJSON(ctx context.Context, sockPath, route string, timeout time.Duration, payload any) (map[string]any, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	callCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	raw, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(callCtx, http.MethodPost, "http://unix"+route, bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	client := newAgyUnixClient(sockPath, timeout)
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("unexpected status %d", resp.StatusCode)
	}
	var decoded map[string]any
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&decoded); err != nil {
		return nil, err
	}
	return decoded, nil
}

// RegisterAgyEndpoint registers a session's live LS address and token over the
// private Unix domain socket (1s timeout).
func RegisterAgyEndpoint(ctx context.Context, sockPath, conversationID, address, token string) error {
	resp, err := postAgyUnixJSON(ctx, sockPath, "/agy-endpoint", agyRegisterTimeout, agyEndpointReq{
		ConversationID: conversationID,
		Address:        address,
		Token:          token,
	})
	if err != nil {
		return err
	}
	if ok, _ := resp["ok"].(bool); !ok {
		if code, _ := resp["error"].(string); code != "" {
			return agyReasonError{code}
		}
		return errors.New("registration-failed")
	}
	return nil
}

// DeliverAgyCallback requests direct callback delivery via jaxos.service over
// the private Unix domain socket (12s timeout).
func DeliverAgyCallback(ctx context.Context, sockPath, callerSession, runID, line string) (bool, error) {
	resp, err := postAgyUnixJSON(ctx, sockPath, "/agy-callback", agyCallbackClientTimeout, agyCallbackReq{
		CallerSession: callerSession,
		RunID:         runID,
		Line:          line,
	})
	if err != nil {
		return false, err
	}
	if ok, _ := resp["ok"].(bool); !ok {
		if code, _ := resp["error"].(string); code != "" {
			return false, agyReasonError{code}
		}
		return false, errors.New("delivery-failed")
	}
	data, _ := resp["data"].(map[string]any)
	delivered, _ := data["delivered"].(bool)
	return delivered, nil
}

// CheckAgyDeliveredBatch queries which runIDs for callerSession have already
// been delivered or are currently in flight in one 200ms Unix socket call.
func CheckAgyDeliveredBatch(ctx context.Context, sockPath, callerSession string, runIDs []string) (AgyDeliveryStatus, error) {
	empty := AgyDeliveryStatus{
		Delivered: map[string]bool{},
		InFlight:  map[string]bool{},
	}
	if len(runIDs) == 0 {
		return empty, nil
	}
	resp, err := postAgyUnixJSON(ctx, sockPath, "/agy-delivered", agyDeliveredBatchTimeout, agyDeliveredReq{
		CallerSession: callerSession,
		RunIDs:        runIDs,
	})
	if err != nil {
		return empty, err
	}
	if ok, _ := resp["ok"].(bool); !ok {
		if code, _ := resp["error"].(string); code != "" {
			return empty, agyReasonError{code}
		}
		return empty, errors.New("status-check-failed")
	}
	data, _ := resp["data"].(map[string]any)
	if list, ok := data["delivered"].([]any); ok {
		for _, item := range list {
			if id, ok := item.(string); ok {
				empty.Delivered[id] = true
			}
		}
	}
	if list, ok := data["in_flight"].([]any); ok {
		for _, item := range list {
			if id, ok := item.(string); ok {
				empty.InFlight[id] = true
			}
		}
	}
	return empty, nil
}
