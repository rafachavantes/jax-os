package workflow

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"syscall"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
)

const (
	AgySocketName               = "agy-callback.sock"
	AgyLockName                 = "agy-callback.lock"
	AgySocketStartupLockTimeout = 2 * time.Second
	agySunPathMax               = 108
)

// AgySocketServer hosts the private owner-only Unix domain socket used by
// jaxflow and jaxflow-hook to reach AgyEndpointRegistry without touching the
// dashboard HTTP mux.
type AgySocketServer struct {
	dirFD     int
	sockPath  string
	boundDev  uint64
	boundIno  uint64
	srv       *http.Server
	closeOnce sync.Once
	closeErr  error
}

type agySocketOptions struct {
	startupLockTimeout time.Duration
	probeDial          func(sockPath string, timeout time.Duration) (net.Conn, error)
	expectedUID        uint32
	peerUIDFunc        func(*net.UnixConn) (uint32, error)
}

// StartAgySocketServer binds `$JAXOS_HOME/agy-callback.sock` (`0o600`) with
// flock serialization, definitive stale-socket reclaim, and SO_PEERCRED auth.
func StartAgySocketServer(jaxosHome string, registry *AgyEndpointRegistry) (*AgySocketServer, error) {
	return startAgySocketServerWithOptions(jaxosHome, registry, agySocketOptions{})
}

func startAgySocketServerWithOptions(jaxosHome string, registry *AgyEndpointRegistry, opts agySocketOptions) (*AgySocketServer, error) {
	if registry == nil {
		return nil, errors.New("nil agy endpoint registry")
	}
	if jaxosHome == "" || !filepath.IsAbs(jaxosHome) {
		return nil, fmt.Errorf("%w: jaxosHome must be absolute", ErrUnsafePath)
	}
	cleanHome := filepath.Clean(jaxosHome)
	sockPath := filepath.Join(cleanHome, AgySocketName)
	if len(sockPath) >= agySunPathMax {
		return nil, fmt.Errorf("agy socket path length %d exceeds sun_path cap", len(sockPath))
	}

	expectedUID := uint32(os.Getuid())
	if opts.expectedUID != 0 {
		expectedUID = opts.expectedUID
	}
	lockTimeout := opts.startupLockTimeout
	if lockTimeout <= 0 {
		lockTimeout = AgySocketStartupLockTimeout
	}
	probeDial := opts.probeDial
	if probeDial == nil {
		probeDial = func(path string, timeout time.Duration) (net.Conn, error) {
			return net.DialTimeout("unix", path, timeout)
		}
	}
	peerFn := opts.peerUIDFunc
	if peerFn == nil {
		peerFn = readUnixPeerUID
	}

	dirFD, err := OpenDirNoFollow(cleanHome)
	if err != nil {
		return nil, fmt.Errorf("open jaxos home: %w", err)
	}
	keepDirFD := false
	defer func() {
		if !keepDirFD {
			_ = unix.Close(dirFD)
		}
	}()

	var dirSt unix.Stat_t
	if err := unix.Fstat(dirFD, &dirSt); err != nil {
		return nil, fmt.Errorf("fstat jaxos home: %w", err)
	}
	if dirSt.Mode&unix.S_IFMT != unix.S_IFDIR || dirSt.Uid != uint32(os.Getuid()) {
		return nil, fmt.Errorf("%w: jaxos home must be an owner-owned directory", ErrUnsafePath)
	}
	if dirSt.Mode&0o077 != 0 {
		return nil, fmt.Errorf("%w: jaxos home must not be group- or world-accessible", ErrUnsafePath)
	}

	lockFD, err := unix.Openat(dirFD, AgyLockName, unix.O_CREAT|unix.O_RDWR|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return nil, fmt.Errorf("open agy callback lock: %w", err)
	}
	defer func() {
		_ = unix.Flock(lockFD, unix.LOCK_UN)
		_ = unix.Close(lockFD)
	}()

	lockCtx, cancelLock := context.WithTimeout(context.Background(), lockTimeout)
	defer cancelLock()
	if err := acquireFlockDeadline(lockCtx, lockFD); err != nil {
		return nil, fmt.Errorf("acquire agy callback lock: %w", err)
	}

	var sockSt unix.Stat_t
	if err := unix.Fstatat(dirFD, AgySocketName, &sockSt, unix.AT_SYMLINK_NOFOLLOW); err == nil {
		if sockSt.Mode&unix.S_IFMT != unix.S_IFSOCK {
			return nil, fmt.Errorf("%w: existing agy-callback.sock is not a unix socket", ErrUnsafePath)
		}
		probeConn, probeErr := probeDial(sockPath, 200*time.Millisecond)
		if probeErr == nil {
			_ = probeConn.Close()
			return nil, errors.New("live listener already owns agy-callback.sock")
		}
		if !errors.Is(probeErr, syscall.ECONNREFUSED) && !errors.Is(probeErr, syscall.ENOENT) {
			return nil, fmt.Errorf("refusing reclaim on non-definitive probe error: %w", probeErr)
		}
		var st2 unix.Stat_t
		if err := unix.Fstatat(dirFD, AgySocketName, &st2, unix.AT_SYMLINK_NOFOLLOW); err != nil {
			return nil, fmt.Errorf("recheck stale socket: %w", err)
		}
		if st2.Mode&unix.S_IFMT != unix.S_IFSOCK || st2.Dev != sockSt.Dev || st2.Ino != sockSt.Ino {
			return nil, errors.New("stale socket changed before reclaim")
		}
		if err := unix.Unlinkat(dirFD, AgySocketName, 0); err != nil && !errors.Is(err, unix.ENOENT) {
			return nil, fmt.Errorf("unlink stale socket: %w", err)
		}
	} else if !errors.Is(err, unix.ENOENT) {
		return nil, fmt.Errorf("stat agy-callback.sock: %w", err)
	}

	unixLn, err := net.ListenUnix("unix", &net.UnixAddr{Name: sockPath, Net: "unix"})
	if err != nil {
		return nil, fmt.Errorf("listen unix socket: %w", err)
	}
	unixLn.SetUnlinkOnClose(false)
	if err := unix.Fchmodat(dirFD, AgySocketName, 0o600, 0); err != nil {
		_ = unixLn.Close()
		return nil, fmt.Errorf("chmod agy-callback.sock: %w", err)
	}
	var boundSt unix.Stat_t
	if err := unix.Fstatat(dirFD, AgySocketName, &boundSt, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		_ = unixLn.Close()
		return nil, fmt.Errorf("stat bound agy-callback.sock: %w", err)
	}

	srv := &http.Server{
		Handler:           newAgySocketHandler(registry),
		ReadHeaderTimeout: 5 * time.Second,
	}
	wrappedLn := &peerCredListener{
		UnixListener: unixLn,
		expectedUID:  expectedUID,
		peerUID:      peerFn,
	}
	go func() {
		_ = srv.Serve(wrappedLn)
	}()

	keepDirFD = true
	return &AgySocketServer{
		dirFD:    dirFD,
		sockPath: sockPath,
		boundDev: boundSt.Dev,
		boundIno: boundSt.Ino,
		srv:      srv,
	}, nil
}

// SockPath returns the bound Unix socket path.
func (s *AgySocketServer) SockPath() string {
	if s == nil {
		return ""
	}
	return s.sockPath
}

// Close shuts down the Unix HTTP server and removes only this server's own
// bound socket inode while holding agy-callback.lock within ctx's deadline.
func (s *AgySocketServer) Close(ctx context.Context) error {
	if s == nil {
		return nil
	}
	s.closeOnce.Do(func() {
		defer func() { _ = unix.Close(s.dirFD) }()
		if ctx == nil {
			ctx = context.Background()
		}
		lockFD, openErr := unix.Openat(s.dirFD, AgyLockName, unix.O_CREAT|unix.O_RDWR|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
		lockAcquired := false
		if openErr == nil {
			if flockErr := acquireFlockDeadline(ctx, lockFD); flockErr == nil {
				lockAcquired = true
				defer func() {
					_ = unix.Flock(lockFD, unix.LOCK_UN)
					_ = unix.Close(lockFD)
				}()
			} else {
				_ = unix.Close(lockFD)
			}
		}

		shutdownErr := s.srv.Shutdown(ctx)
		if shutdownErr != nil {
			_ = s.srv.Close()
		}
		if lockAcquired {
			var curSt unix.Stat_t
			if err := unix.Fstatat(s.dirFD, AgySocketName, &curSt, unix.AT_SYMLINK_NOFOLLOW); err == nil {
				if curSt.Mode&unix.S_IFMT == unix.S_IFSOCK && curSt.Dev == s.boundDev && curSt.Ino == s.boundIno {
					_ = unix.Unlinkat(s.dirFD, AgySocketName, 0)
				}
			}
		}
		s.closeErr = shutdownErr
	})
	return s.closeErr
}

func acquireFlockDeadline(ctx context.Context, lockFD int) error {
	for {
		err := unix.Flock(lockFD, unix.LOCK_EX|unix.LOCK_NB)
		if err == nil {
			return nil
		}
		if !errors.Is(err, unix.EWOULDBLOCK) && !errors.Is(err, unix.EAGAIN) && !errors.Is(err, unix.EINTR) {
			return err
		}
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
		timer := time.NewTimer(20 * time.Millisecond)
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-timer.C:
		}
	}
}

type peerCredListener struct {
	*net.UnixListener
	expectedUID uint32
	peerUID     func(*net.UnixConn) (uint32, error)
}

func (l *peerCredListener) Accept() (net.Conn, error) {
	for {
		conn, err := l.UnixListener.AcceptUnix()
		if err != nil {
			return nil, err
		}
		uid, credErr := l.peerUID(conn)
		if credErr != nil || uid != l.expectedUID {
			_ = conn.Close()
			continue
		}
		return conn, nil
	}
}

func readUnixPeerUID(conn *net.UnixConn) (uint32, error) {
	raw, err := conn.SyscallConn()
	if err != nil {
		return 0, err
	}
	var uid uint32
	var sockErr error
	ctrlErr := raw.Control(func(fd uintptr) {
		cred, err := unix.GetsockoptUcred(int(fd), unix.SOL_SOCKET, unix.SO_PEERCRED)
		if err != nil {
			sockErr = err
			return
		}
		uid = cred.Uid
	})
	if ctrlErr != nil {
		return 0, ctrlErr
	}
	if sockErr != nil {
		return 0, sockErr
	}
	return uid, nil
}

type agyEndpointReq struct {
	ConversationID string `json:"conversation_id"`
	Address        string `json:"address"`
	Token          string `json:"token"`
}

type agyCallbackReq struct {
	CallerSession string `json:"caller_session"`
	RunID         string `json:"run_id"`
	Line          string `json:"line"`
}

type agyDeliveredReq struct {
	CallerSession string   `json:"caller_session"`
	RunIDs        []string `json:"run_ids"`
}

func newAgySocketHandler(registry *AgyEndpointRegistry) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/agy-endpoint", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		if r.Method != http.MethodPost {
			writeAgyJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method-not-allowed"})
			return
		}
		obj, err := decodeClosedObject(w, r, "conversation_id", "address", "token")
		if err != nil {
			writeAgyJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "invalid-payload"})
			return
		}
		convID, ok1 := requireStringField(obj, "conversation_id")
		address, ok2 := requireStringField(obj, "address")
		token, ok3 := requireStringField(obj, "token")
		if !ok1 || !ok2 || !ok3 {
			writeAgyJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "invalid-payload"})
			return
		}
		if err := registry.Register(convID, address, token); err != nil {
			writeAgyJSON(w, http.StatusOK, map[string]any{"ok": false, "error": sanitizeAgyReason(err)})
			return
		}
		writeAgyJSON(w, http.StatusOK, map[string]any{"ok": true, "data": map[string]any{"registered": true}})
	})

	mux.HandleFunc("/agy-callback", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		if r.Method != http.MethodPost {
			writeAgyJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method-not-allowed"})
			return
		}
		obj, err := decodeClosedObject(w, r, "caller_session", "run_id", "line")
		if err != nil {
			writeAgyJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "invalid-payload"})
			return
		}
		callerSession, ok1 := requireStringField(obj, "caller_session")
		runID, ok2 := requireStringField(obj, "run_id")
		line, ok3 := requireStringField(obj, "line")
		if !ok1 || !ok2 || !ok3 {
			writeAgyJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "invalid-payload"})
			return
		}
		reason, err := registry.Deliver(r.Context(), callerSession, runID, line)
		if err != nil {
			if reason == "" {
				reason = sanitizeAgyReason(err)
			}
			writeAgyJSON(w, http.StatusOK, map[string]any{"ok": false, "error": reason})
			return
		}
		writeAgyJSON(w, http.StatusOK, map[string]any{"ok": true, "data": map[string]any{"delivered": true}})
	})

	mux.HandleFunc("/agy-delivered", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		if r.Method != http.MethodPost {
			writeAgyJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method-not-allowed"})
			return
		}
		obj, err := decodeClosedObject(w, r, "caller_session", "run_ids")
		if err != nil {
			writeAgyJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "invalid-payload"})
			return
		}
		callerSession, ok1 := requireStringField(obj, "caller_session")
		runIDs, ok2 := requireStringSliceField(obj, "run_ids")
		if !ok1 || !ok2 {
			writeAgyJSON(w, http.StatusOK, map[string]any{"ok": false, "error": "invalid-payload"})
			return
		}
		delivered, inFlight, err := registry.DeliveryStatus(callerSession, runIDs)
		if err != nil {
			writeAgyJSON(w, http.StatusOK, map[string]any{"ok": false, "error": sanitizeAgyReason(err)})
			return
		}
		writeAgyJSON(w, http.StatusOK, map[string]any{
			"ok":   true,
			"data": map[string]any{"delivered": delivered, "in_flight": inFlight},
		})
	})
	return mux
}

func decodeClosedObject(w http.ResponseWriter, r *http.Request, allowed ...string) (map[string]any, error) {
	r.Body = http.MaxBytesReader(w, r.Body, core.WorkflowRequestBytes)
	obj, err := decodeStrictJSONObjectNoDup(r.Body, core.WorkflowRequestBytes)
	if err != nil {
		return nil, err
	}
	allowSet := make(map[string]struct{}, len(allowed))
	for _, k := range allowed {
		allowSet[k] = struct{}{}
	}
	for k := range obj {
		if _, ok := allowSet[k]; !ok {
			return nil, fmt.Errorf("unknown field %q", k)
		}
	}
	return obj, nil
}

func requireStringField(obj map[string]any, key string) (string, bool) {
	v, ok := obj[key]
	if !ok {
		return "", true
	}
	s, ok := v.(string)
	return s, ok
}

func requireStringSliceField(obj map[string]any, key string) ([]string, bool) {
	v, ok := obj[key]
	if !ok {
		return nil, true
	}
	raw, ok := v.([]any)
	if !ok {
		return nil, false
	}
	out := make([]string, 0, len(raw))
	for _, elem := range raw {
		s, ok := elem.(string)
		if !ok {
			return nil, false
		}
		out = append(out, s)
	}
	return out, true
}

func writeAgyJSON(w http.ResponseWriter, status int, body map[string]any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(body)
}

func sanitizeAgyReason(err error) string {
	var rErr agyReasonError
	if errors.As(err, &rErr) && rErr.code != "" {
		return rErr.code
	}
	return "internal-error"
}
