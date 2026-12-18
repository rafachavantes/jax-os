package update

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/pem"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

const installScriptRelative = "../../scripts/install.sh"

func installScriptPath(t *testing.T) string {
	t.Helper()
	abs, err := filepath.Abs(installScriptRelative)
	if err != nil {
		t.Fatal(err)
	}
	return abs
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

type installFixture struct {
	t          *testing.T
	mu         sync.Mutex
	tag        string
	binary     []byte
	checksum   string
	home       string
	installDir string
	tmpDir     string
	server     *httptest.Server
	routes     map[string]http.HandlerFunc
	hits       map[string]*atomic.Int32
}

func newInstallFixture(t *testing.T, tag string) *installFixture {
	t.Helper()
	home := t.TempDir()
	f := &installFixture{
		t:          t,
		tag:        tag,
		binary:     []byte("JAXOS-BINARY-\x00-" + tag),
		home:       home,
		installDir: filepath.Join(home, ".local", "bin"),
		tmpDir:     t.TempDir(),
		routes:     map[string]http.HandlerFunc{},
		hits:       map[string]*atomic.Int32{},
	}
	f.checksum = sha256Hex(f.binary)
	f.server = httptest.NewServer(http.HandlerFunc(f.serve))
	t.Cleanup(f.server.Close)
	return f
}

func newTLSInstallFixture(t *testing.T, tag string) *installFixture {
	f := newInstallFixture(t, tag)
	f.server.Close()
	f.server = httptest.NewTLSServer(http.HandlerFunc(f.serve))
	t.Cleanup(f.server.Close)
	return f
}

func (f *installFixture) setTag(tag string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.tag = tag
}

func (f *installFixture) setBinary(binary []byte) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.binary = binary
	f.checksum = sha256Hex(binary)
}

func (f *installFixture) setChecksum(checksum string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.checksum = checksum
}

func (f *installFixture) route(method, rawPath string, handler http.HandlerFunc) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.routes[method+" "+rawPath] = handler
}

func (f *installFixture) hitCount(method, rawPath string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	counter := f.hits[method+" "+rawPath]
	if counter == nil {
		return 0
	}
	return int(counter.Load())
}

func (f *installFixture) totalHits() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	total := 0
	for _, counter := range f.hits {
		total += int(counter.Load())
	}
	return total
}

func (f *installFixture) serve(w http.ResponseWriter, r *http.Request) {
	key := r.Method + " " + r.URL.Path
	f.mu.Lock()
	counter := f.hits[key]
	if counter == nil {
		counter = &atomic.Int32{}
		f.hits[key] = counter
	}
	counter.Add(1)
	handler := f.routes[r.Method+" "+r.URL.Path]
	tag := f.tag
	checksum := f.checksum
	binary := f.binary
	f.mu.Unlock()
	if handler != nil {
		handler(w, r)
		return
	}
	switch {
	case r.URL.Path == "/latest":
		http.Redirect(w, r, "/tag/"+tag, http.StatusFound)
	case r.URL.Path == "/tag/"+tag:
		_, _ = w.Write([]byte("tag page"))
	case strings.HasPrefix(r.URL.Path, "/download/"+tag+"/"):
		switch path.Base(r.URL.Path) {
		case "checksums.txt":
			_, _ = w.Write([]byte(checksum + "  jaxos-linux-amd64\n"))
		case "jaxos-linux-amd64":
			_, _ = w.Write(binary)
		default:
			http.NotFound(w, r)
		}
	default:
		http.NotFound(w, r)
	}
}

func (f *installFixture) certFile(t *testing.T) string {
	t.Helper()
	encoded := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: f.server.Certificate().Raw})
	certPath := filepath.Join(t.TempDir(), "cert.pem")
	if err := os.WriteFile(certPath, encoded, 0o600); err != nil {
		t.Fatal(err)
	}
	return certPath
}

func (f *installFixture) environ(overrides map[string]string) []string {
	reserved := map[string]bool{
		"HOME": true, "PATH": true, "TMPDIR": true,
		"JAXOS_INSTALL_DIR": true, "JAXOS_VERSION": true, "JAXOS_RELEASE_BASE_URL": true,
		"CURL_HOME": true, "https_proxy": true, "HTTPS_PROXY": true, "SSL_CERT_FILE": true,
	}
	env := []string{}
	for _, entry := range os.Environ() {
		key := entry
		if idx := strings.IndexByte(entry, '='); idx >= 0 {
			key = entry[:idx]
		}
		if reserved[key] {
			continue
		}
		env = append(env, entry)
	}
	pathEnv := os.Getenv("PATH")
	if override, ok := overrides["PATH"]; ok {
		pathEnv = override
	}
	env = append(env,
		"HOME="+f.home,
		"PATH="+pathEnv,
		"TMPDIR="+f.tmpDir,
		"JAXOS_INSTALL_DIR="+f.installDir,
		"JAXOS_VERSION=latest",
		"JAXOS_RELEASE_BASE_URL="+f.server.URL,
	)
	if strings.HasPrefix(f.server.URL, "https://") {
		env = append(env, "SSL_CERT_FILE="+f.certFile(f.t))
	}
	for key, value := range overrides {
		if key == "PATH" {
			continue
		}
		env = append(env, key+"="+value)
	}
	return env
}

func (f *installFixture) runScript(t *testing.T, overrides map[string]string, timeout time.Duration) (string, string, int) {
	t.Helper()
	cmd := exec.Command("sh", installScriptPath(t))
	cmd.Env = f.environ(overrides)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	done := make(chan struct{})
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	go func() {
		_ = cmd.Wait()
		close(done)
	}()
	select {
	case <-done:
		return stdout.String(), stderr.String(), cmd.ProcessState.ExitCode()
	case <-time.After(timeout):
		_ = cmd.Process.Kill()
		<-done
		t.Fatalf("installer timed out; stdout=%s stderr=%s", stdout.String(), stderr.String())
		return "", "", -1
	}
}

func (f *installFixture) installedBytes(t *testing.T) ([]byte, os.FileMode) {
	t.Helper()
	dest := filepath.Join(f.installDir, "jaxos")
	data, err := os.ReadFile(dest)
	if err != nil {
		t.Fatalf("installed binary: %v", err)
	}
	info, err := os.Stat(dest)
	if err != nil {
		t.Fatal(err)
	}
	return data, info.Mode().Perm()
}

func TestInstallScriptHappyPath(t *testing.T) {
	for _, version := range []string{"latest", "v0.2.0"} {
		f := newInstallFixture(t, "v0.2.0")
		_, stderr, code := f.runScript(t, map[string]string{"JAXOS_VERSION": version}, 30*time.Second)
		if code != 0 {
			t.Fatalf("%s: exit = %d, stderr = %s", version, code, stderr)
		}
		data, mode := f.installedBytes(t)
		if !bytes.Equal(data, f.binary) || mode != 0o755 {
			t.Fatalf("%s: installed = %q mode %o", version, data, mode)
		}
		if version == "latest" && f.hitCount("HEAD", "/latest") == 0 {
			t.Fatalf("latest did not resolve the tag")
		}
		if version == "v0.2.0" && f.hitCount("HEAD", "/latest") != 0 {
			t.Fatalf("pinned version resolved latest")
		}
	}
}

func bootstrapOneLiner(url string) string {
	return "(tmp=$(mktemp) && trap 'rm -f \"$tmp\"' EXIT && trap 'exit 130' INT && trap 'exit 143' TERM && code=$(curl -q -g -sS --proto '=https' --tlsv1.2 --max-redirs 0 -w '%{http_code}' " + url + " -o \"$tmp\") && [ \"$code\" = \"200\" ] && sh \"$tmp\")"
}

func TestInstallBootstrapHardening(t *testing.T) {
	scriptBytes, err := os.ReadFile(installScriptPath(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Run("curlrc ignored and install runs", func(t *testing.T) {
		f := newTLSInstallFixture(t, "v0.2.0")
		f.route("GET", "/install.sh", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write(scriptBytes)
		})
		curlHome := t.TempDir()
		traceFile := filepath.Join(t.TempDir(), "trace.out")
		curlrc := "insecure\ntrace = " + traceFile + "\n"
		if err := os.WriteFile(filepath.Join(curlHome, ".curlrc"), []byte(curlrc), 0o600); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command("sh", "-c", bootstrapOneLiner(f.server.URL+"/install.sh"))
		cmd.Dir = t.TempDir()
		cmd.Env = f.environ(map[string]string{"CURL_HOME": curlHome})
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("bootstrap: %v\n%s", err, out)
		}
		if _, err := os.Stat(traceFile); !os.IsNotExist(err) {
			t.Fatalf(".curlrc was honored (trace file created)")
		}
		data, mode := f.installedBytes(t)
		if !bytes.Equal(data, f.binary) || mode != 0o755 {
			t.Fatalf("bootstrap installed wrong bytes or mode %o", mode)
		}
	})
	t.Run("300-with-body is not executed", func(t *testing.T) {
		f := newTLSInstallFixture(t, "v0.2.0")
		marker := filepath.Join(t.TempDir(), "marker")
		f.route("GET", "/install.sh", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Location", "/elsewhere")
			w.WriteHeader(http.StatusFound)
			_, _ = w.Write([]byte("#!/bin/sh\ntouch '" + marker + "'\n"))
		})
		cmd := exec.Command("sh", "-c", bootstrapOneLiner(f.server.URL+"/install.sh"))
		cmd.Env = f.environ(nil)
		_ = cmd.Run()
		if _, err := os.Stat(marker); !os.IsNotExist(err) {
			t.Fatalf("302 body executed")
		}
	})
	t.Run("truncated 200 is not executed", func(t *testing.T) {
		f := newTLSInstallFixture(t, "v0.2.0")
		marker := filepath.Join(t.TempDir(), "marker")
		f.route("GET", "/install.sh", func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Length", "4096")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("#!/bin/sh\ntouch '" + marker + "'\n"))
			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
			if hijacker, ok := w.(http.Hijacker); ok {
				conn, _, err := hijacker.Hijack()
				if err == nil {
					_ = conn.Close()
				}
			}
		})
		cmd := exec.Command("sh", "-c", bootstrapOneLiner(f.server.URL+"/install.sh"))
		cmd.Env = f.environ(nil)
		_ = cmd.Run()
		if _, err := os.Stat(marker); !os.IsNotExist(err) {
			t.Fatalf("truncated body executed")
		}
	})
	t.Run("install.sh ignores curlrc", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		curlHome := t.TempDir()
		traceFile := filepath.Join(t.TempDir(), "trace.out")
		if err := os.WriteFile(filepath.Join(curlHome, ".curlrc"), []byte("insecure\ntrace = "+traceFile+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		_, stderr, code := f.runScript(t, map[string]string{"CURL_HOME": curlHome}, 30*time.Second)
		if code != 0 {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		if _, err := os.Stat(traceFile); !os.IsNotExist(err) {
			t.Fatalf(".curlrc honored by install.sh")
		}
	})
}

func (f *installFixture) destPath() string {
	return filepath.Join(f.installDir, "jaxos")
}

func (f *installFixture) lockPath() string {
	return filepath.Join(f.installDir, ".jaxos-update.lock")
}

func (f *installFixture) prepareInstallDir(t *testing.T) {
	t.Helper()
	if err := os.MkdirAll(f.installDir, 0o755); err != nil {
		t.Fatal(err)
	}
}

func (f *installFixture) writeDest(t *testing.T, content string, mode os.FileMode) {
	t.Helper()
	f.prepareInstallDir(t)
	if err := os.WriteFile(f.destPath(), []byte(content), mode); err != nil {
		t.Fatal(err)
	}
}

func findProcessesWithToken(token string) []int {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil
	}
	pids := []int{}
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid == os.Getpid() {
			continue
		}
		data, err := os.ReadFile(filepath.Join("/proc", entry.Name(), "cmdline"))
		if err != nil {
			continue
		}
		if strings.Contains(string(data), token) {
			pids = append(pids, pid)
		}
	}
	return pids
}

func waitNoProcessesWithToken(t *testing.T, token string) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if len(findProcessesWithToken(token)) == 0 {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("orphan processes remain: %v", findProcessesWithToken(token))
}

func TestInstallSignalInterruption(t *testing.T) {
	t.Run("stalled transfer", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		release := make(chan struct{})
		t.Cleanup(func() { close(release) })
		f.route("GET", "/download/v0.2.0/jaxos-linux-amd64", func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Length", "1000000")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("partial"))
			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
			<-release
		})
		cmd := exec.Command("sh", installScriptPath(t))
		cmd.Env = f.environ(nil)
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		deadline := time.Now().Add(10 * time.Second)
		for f.hitCount("GET", "/download/v0.2.0/jaxos-linux-amd64") == 0 && time.Now().Before(deadline) {
			time.Sleep(10 * time.Millisecond)
		}
		if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
			t.Fatal(err)
		}
		done := make(chan struct{})
		go func() {
			_ = cmd.Wait()
			close(done)
		}()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			_ = cmd.Process.Kill()
			t.Fatalf("installer did not exit in 5s after SIGTERM")
		}
		if code := cmd.ProcessState.ExitCode(); code != 143 {
			t.Fatalf("exit = %d, stderr = %s", code, stderr.String())
		}
		data, err := os.ReadFile(f.destPath())
		if err != nil || string(data) != "OLD" {
			t.Fatalf("dest mutated: %q, %v", data, err)
		}
		if entries, err := os.ReadDir(f.tmpDir); err != nil || len(entries) != 0 {
			t.Fatalf("tmp not cleaned: %v", entries)
		}
		waitNoProcessesWithToken(t, f.server.URL)
	})
	t.Run("startup window", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		shimDir := t.TempDir()
		shim := "#!/bin/sh\nkill -TERM \"$PPID\" 2>/dev/null || true\nexit 1\n"
		if err := os.WriteFile(filepath.Join(shimDir, "curl"), []byte(shim), 0o755); err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		_, stderr, code := f.runScript(t, map[string]string{"PATH": shimDir + ":" + os.Getenv("PATH")}, 10*time.Second)
		if code != 143 {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		if time.Since(start) > 5*time.Second {
			t.Fatalf("startup-window signal was slow")
		}
		data, _ := os.ReadFile(f.destPath())
		if string(data) != "OLD" {
			t.Fatalf("dest mutated")
		}
	})
}

func TestInstallByteCaps(t *testing.T) {
	t.Run("redirect body over 64KiB stalls", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		release := make(chan struct{})
		t.Cleanup(func() { close(release) })
		f.route("GET", "/download/v0.2.0/jaxos-linux-amd64", func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Length", "1000000")
			w.Header().Set("Location", "/stall")
			w.WriteHeader(http.StatusFound)
			_, _ = w.Write(bytes.Repeat([]byte("x"), 65537))
			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
			<-release
		})
		start := time.Now()
		_, stderr, code := f.runScript(t, nil, 15*time.Second)
		if code == 0 || !strings.Contains(stderr, "response-too-large") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		if time.Since(start) > 10*time.Second {
			t.Fatalf("cap enforcement was slow")
		}
	})
	t.Run("excessive header lines", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.route("GET", "/download/v0.2.0/checksums.txt", func(w http.ResponseWriter, _ *http.Request) {
			for i := 0; i < 300; i++ {
				w.Header().Add("X-Extra-"+strconv.Itoa(i), "1")
			}
			_, _ = w.Write([]byte(f.checksum + "  jaxos-linux-amd64\n"))
		})
		_, stderr, code := f.runScript(t, nil, 15*time.Second)
		if code == 0 || !strings.Contains(stderr, "response-too-large") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
	})
	t.Run("unterminated multi-line headers over 64KiB", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		release := make(chan struct{})
		t.Cleanup(func() { close(release) })
		f.route("GET", "/download/v0.2.0/checksums.txt", func(w http.ResponseWriter, _ *http.Request) {
			conn, buf, err := w.(http.Hijacker).Hijack()
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			_, _ = buf.WriteString("HTTP/1.1 200 OK\r\n")
			line := "X-Long: " + strings.Repeat("a", 1000) + "\r\n"
			for i := 0; i < 70; i++ {
				_, _ = buf.WriteString(line)
			}
			_ = buf.Flush()
			<-release
		})
		start := time.Now()
		_, stderr, code := f.runScript(t, nil, 15*time.Second)
		if code == 0 || !strings.Contains(stderr, "response-too-large") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		if elapsed := time.Since(start); elapsed >= 5*time.Second {
			t.Fatalf("unterminated multi-line header abort was slow: %v", elapsed)
		}
	})
	t.Run("unterminated single header line over 100KiB", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		release := make(chan struct{})
		t.Cleanup(func() { close(release) })
		f.route("GET", "/download/v0.2.0/checksums.txt", func(w http.ResponseWriter, _ *http.Request) {
			conn, buf, err := w.(http.Hijacker).Hijack()
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			_, _ = buf.WriteString("HTTP/1.1 200 OK\r\n")
			_, _ = buf.WriteString("X-Long: " + strings.Repeat("a", 105000))
			_ = buf.Flush()
			<-release
		})
		start := time.Now()
		_, stderr, code := f.runScript(t, nil, 15*time.Second)
		if code == 0 || !strings.Contains(stderr, "response-too-large") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		if elapsed := time.Since(start); elapsed >= 5*time.Second {
			t.Fatalf("unterminated single header abort was slow: %v", elapsed)
		}
	})
	t.Run("large binary with NULs installs", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.setBinary(bytes.Repeat([]byte{0x00, 0x01, 0xfe, 0xff}, 32<<10))
		_, stderr, code := f.runScript(t, nil, 30*time.Second)
		if code != 0 {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		data, _ := f.installedBytes(t)
		if !bytes.Equal(data, f.binary) {
			t.Fatalf("large binary mismatch")
		}
	})
	t.Run("oversized chunked checksums", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.route("GET", "/download/v0.2.0/checksums.txt", func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write(bytes.Repeat([]byte("a"), 70000))
			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
		})
		_, stderr, code := f.runScript(t, nil, 15*time.Second)
		if code == 0 || !strings.Contains(stderr, "response-too-large") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
	})
	t.Run("oversized chunked binary", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.route("GET", "/download/v0.2.0/jaxos-linux-amd64", func(w http.ResponseWriter, _ *http.Request) {
			chunk := bytes.Repeat([]byte("b"), 1<<20)
			for i := 0; i < 129; i++ {
				if _, err := w.Write(chunk); err != nil {
					return
				}
				if flusher, ok := w.(http.Flusher); ok {
					flusher.Flush()
				}
			}
		})
		_, stderr, code := f.runScript(t, nil, 30*time.Second)
		if code == 0 || !strings.Contains(stderr, "response-too-large") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
	})
}

func startConnectProxy(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			go tunnelConnect(conn)
		}
	}()
	t.Cleanup(func() {
		_ = listener.Close()
		<-done
	})
	return listener.Addr().String()
}

func tunnelConnect(client net.Conn) {
	defer func() { _ = client.Close() }()
	reader := bufio.NewReader(client)
	line, err := reader.ReadString('\n')
	if err != nil {
		return
	}
	for {
		header, err := reader.ReadString('\n')
		if err != nil {
			return
		}
		if header == "\r\n" || header == "\n" {
			break
		}
	}
	fields := strings.Fields(line)
	if len(fields) < 2 || fields[0] != "CONNECT" {
		return
	}
	upstream, err := net.Dial("tcp", fields[1])
	if err != nil {
		return
	}
	defer func() { _ = upstream.Close() }()
	if _, err := client.Write([]byte("HTTP/1.1 200 Connection established\r\n\r\n")); err != nil {
		return
	}
	go func() { _, _ = io.Copy(upstream, reader) }()
	_, _ = io.Copy(client, upstream)
}

func TestInstallConnectProxy(t *testing.T) {
	f := newTLSInstallFixture(t, "v0.2.0")
	proxyAddr := startConnectProxy(t)
	proxyURL := "http://" + proxyAddr
	_, stderr, code := f.runScript(t, map[string]string{
		"https_proxy": proxyURL,
		"HTTPS_PROXY": proxyURL,
	}, 30*time.Second)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	data, _ := f.installedBytes(t)
	if !bytes.Equal(data, f.binary) {
		t.Fatalf("CONNECT proxy install mismatch")
	}
}

func TestInstallRelativeRedirects(t *testing.T) {
	t.Run("scheme relative", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.route("HEAD", "/latest", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Location", "//"+r.Host+"/tag/v0.2.0")
			w.WriteHeader(http.StatusFound)
		})
		_, stderr, code := f.runScript(t, nil, 20*time.Second)
		if code != 0 {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
	})
	t.Run("lowercase location header", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.route("HEAD", "/latest", func(w http.ResponseWriter, _ *http.Request) {
			conn, buf, err := w.(http.Hijacker).Hijack()
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			_, _ = buf.WriteString("HTTP/1.1 302 Found\r\nlocation: /tag/v0.2.0\r\nContent-Length: 0\r\n\r\n")
			_ = buf.Flush()
		})
		_, stderr, code := f.runScript(t, nil, 20*time.Second)
		if code != 0 {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
	})
	t.Run("root relative with scheme in query", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.route("HEAD", "/latest", func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Location", "/tag/v0.2.0?ref=https://example.com")
			w.WriteHeader(http.StatusFound)
		})
		_, stderr, code := f.runScript(t, nil, 20*time.Second)
		if code != 0 {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		data, _ := f.installedBytes(t)
		if !bytes.Equal(data, f.binary) {
			t.Fatalf("installed binary mismatch")
		}
	})
	for _, tc := range []struct{ name, location string }{
		{"path relative with colon in first segment", "foo:bar/baz"},
		{"path relative with dotdot", "../other"},
	} {
		t.Run(tc.name+" rejected", func(t *testing.T) {
			f := newInstallFixture(t, "v0.2.0")
			f.route("HEAD", "/latest", func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Location", tc.location)
				w.WriteHeader(http.StatusFound)
			})
			_, stderr, code := f.runScript(t, nil, 20*time.Second)
			if code == 0 || !strings.Contains(stderr, "redirect-invalid") {
				t.Fatalf("exit = %d, stderr = %s", code, stderr)
			}
			if _, err := os.Stat(f.destPath()); !os.IsNotExist(err) {
				t.Fatalf("destination touched")
			}
		})
	}
}

func TestInstallExtractsTagWithoutFetchingTagPage(t *testing.T) {
	f := newInstallFixture(t, "v0.2.0")
	f.route("HEAD", "/tag/v0.2.0", func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "tag page unavailable", http.StatusServiceUnavailable)
	})
	_, stderr, code := f.runScript(t, nil, 20*time.Second)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	if hits := f.hitCount("HEAD", "/tag/v0.2.0"); hits != 0 {
		t.Fatalf("expected 0 HEAD requests to /tag/v0.2.0, got %d", hits)
	}
	data, _ := f.installedBytes(t)
	if !bytes.Equal(data, f.binary) {
		t.Fatalf("installed binary mismatch")
	}
}

func TestInstallQueryOnlyTagTrap(t *testing.T) {
	f := newInstallFixture(t, "v0.2.0")
	f.route("HEAD", "/latest", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Location", "/releases/tag?next=/rafachavantes/jax-os/releases/tag/v9.9.9")
		w.WriteHeader(http.StatusFound)
	})
	_, stderr, code := f.runScript(t, nil, 20*time.Second)
	if code == 0 {
		t.Fatalf("query-only trap accepted")
	}
	if !strings.Contains(stderr, "invalid-release-url") {
		t.Fatalf("stderr = %s", stderr)
	}
}

func TestInstallTamperedAndDuplicateChecksums(t *testing.T) {
	t.Run("tampered binary", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.setChecksum(strings.Repeat("0", 64))
		_, stderr, code := f.runScript(t, nil, 20*time.Second)
		if code == 0 || !strings.Contains(stderr, "checksum-mismatch") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		if _, err := os.Stat(f.destPath()); !os.IsNotExist(err) {
			t.Fatalf("destination touched")
		}
	})
	for _, duplicate := range []string{"identical", "conflicting"} {
		t.Run("duplicate "+duplicate, func(t *testing.T) {
			f := newInstallFixture(t, "v0.2.0")
			second := f.checksum
			if duplicate == "conflicting" {
				second = strings.Repeat("f", 64)
			}
			checksum := f.checksum
			f.route("GET", "/download/v0.2.0/checksums.txt", func(w http.ResponseWriter, _ *http.Request) {
				_, _ = w.Write([]byte(checksum + "  jaxos-linux-amd64\n" + second + "  jaxos-linux-amd64\n"))
			})
			_, stderr, code := f.runScript(t, nil, 20*time.Second)
			if code == 0 || !strings.Contains(stderr, "checksum-invalid") {
				t.Fatalf("exit = %d, stderr = %s", code, stderr)
			}
		})
	}
}

func TestInstallLatestPinnedToFirstResolution(t *testing.T) {
	f := newInstallFixture(t, "v0.2.0")
	oldBinary := []byte("V020-BINARY")
	f.setBinary(oldBinary)
	f.route("GET", "/download/v0.2.0/jaxos-linux-amd64", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(oldBinary)
	})
	checksum := f.checksum
	f.route("GET", "/download/v0.2.0/checksums.txt", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(checksum + "  jaxos-linux-amd64\n"))
	})
	f.route("HEAD", "/latest", func(w http.ResponseWriter, r *http.Request) {
		f.setTag("v0.3.0")
		http.Redirect(w, r, "/tag/v0.2.0", http.StatusFound)
	})
	f.route("HEAD", "/tag/v0.2.0", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("tag page"))
	})
	_, stderr, code := f.runScript(t, nil, 30*time.Second)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	data, _ := f.installedBytes(t)
	if !bytes.Equal(data, oldBinary) {
		t.Fatalf("latest advanced mid-install")
	}
}

func TestInstallDisallowedRedirect(t *testing.T) {
	f := newInstallFixture(t, "v0.2.0")
	f.route("HEAD", "/latest", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Location", "https://evil.example/steal")
		w.WriteHeader(http.StatusFound)
	})
	_, stderr, code := f.runScript(t, nil, 20*time.Second)
	if code == 0 || !strings.Contains(stderr, "redirect-blocked") {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
}

func TestInstallSignedRedirectFailureSanitized(t *testing.T) {
	f := newInstallFixture(t, "v0.2.0")
	f.route("GET", "/download/v0.2.0/jaxos-linux-amd64", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Location", "/fail?sig=TOPSECRET")
		w.WriteHeader(http.StatusFound)
	})
	f.route("GET", "/fail", func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "nope", http.StatusInternalServerError)
	})
	stdout, stderr, code := f.runScript(t, nil, 20*time.Second)
	if code == 0 {
		t.Fatalf("download failure accepted")
	}
	if strings.Contains(stdout+stderr, "TOPSECRET") {
		t.Fatalf("secret leaked: %s%s", stdout, stderr)
	}
}

func TestInstallSymlinkEscapes(t *testing.T) {
	t.Run("ancestor symlink", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		real := filepath.Join(f.home, "real")
		if err := os.MkdirAll(filepath.Join(real, "bin"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(real, filepath.Join(f.home, "link")); err != nil {
			t.Fatal(err)
		}
		f.installDir = filepath.Join(f.home, "link", "bin")
		_, stderr, code := f.runScript(t, nil, 20*time.Second)
		if code == 0 || !strings.Contains(stderr, "symlink-escape-refused") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
	})
	t.Run("dest symlink", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.prepareInstallDir(t)
		target := filepath.Join(f.home, "elsewhere")
		if err := os.WriteFile(target, []byte("x"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(target, f.destPath()); err != nil {
			t.Fatal(err)
		}
		_, stderr, code := f.runScript(t, nil, 20*time.Second)
		if code == 0 || !strings.Contains(stderr, "symlink-escape-refused") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
	})
	t.Run("dest directory", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.prepareInstallDir(t)
		if err := os.Mkdir(f.destPath(), 0o755); err != nil {
			t.Fatal(err)
		}
		_, stderr, code := f.runScript(t, nil, 20*time.Second)
		if code == 0 || !strings.Contains(stderr, "invalid-target") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
	})
	t.Run("lockfile symlink", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.prepareInstallDir(t)
		target := filepath.Join(f.home, "elsewhere")
		if err := os.WriteFile(target, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(target, f.lockPath()); err != nil {
			t.Fatal(err)
		}
		_, stderr, code := f.runScript(t, nil, 20*time.Second)
		if code == 0 || !strings.Contains(stderr, "symlink-escape-refused") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
	})
}

func TestInstallMalformedVersionRejectedBeforeNetwork(t *testing.T) {
	for _, version := range []string{"v01.2.3", "v1.2.3-", "v1.2.3foo", "v1.2.3\nv1.2.4"} {
		f := newInstallFixture(t, "v0.2.0")
		_, stderr, code := f.runScript(t, map[string]string{"JAXOS_VERSION": version}, 20*time.Second)
		if code == 0 || !strings.Contains(stderr, "invalid JAXOS_VERSION") {
			t.Fatalf("%q: exit = %d, stderr = %s", version, code, stderr)
		}
		if hits := f.totalHits(); hits != 0 {
			t.Fatalf("%q reached the network %d times", version, hits)
		}
	}
}

func TestInstallHungVersionProbe(t *testing.T) {
	f := newInstallFixture(t, "v0.2.0")
	script := "#!/bin/sh\ntrap '' TERM\nexec sleep 1000\n"
	f.writeDest(t, script, 0o755)
	start := time.Now()
	_, stderr, code := f.runScript(t, nil, 30*time.Second)
	if code == 0 || !strings.Contains(stderr, "version-probe-failed") {
		t.Fatalf("exit = %d, stderr = %s", code, stderr)
	}
	if time.Since(start) > 20*time.Second {
		t.Fatalf("probe timeout too slow")
	}
	data, _ := os.ReadFile(f.destPath())
	if string(data) != script {
		t.Fatalf("dest mutated")
	}
	fd, err := os.OpenFile(f.lockPath(), os.O_RDWR, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = fd.Close() }()
	if err := unix.Flock(int(fd.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
		t.Fatalf("lock was not released: %v", err)
	}
}

func TestInstallFlockInterleavingAndDowngrade(t *testing.T) {
	t.Run("held lock refuses", func(t *testing.T) {
		f := newInstallFixture(t, "v0.2.0")
		f.writeDest(t, "OLD", 0o600)
		fd, err := os.OpenFile(f.lockPath(), os.O_CREATE|os.O_RDWR, 0o600)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = fd.Close() }()
		if err := unix.Flock(int(fd.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
			t.Fatal(err)
		}
		_, stderr, code := f.runScript(t, nil, 20*time.Second)
		if code == 0 || !strings.Contains(stderr, "update-in-progress") {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		data, _ := os.ReadFile(f.destPath())
		if string(data) != "OLD" {
			t.Fatalf("dest mutated under lock")
		}
	})
	cases := []struct{ installed, tag string }{
		{"jaxos v0.2.0-rc.10", "v0.2.0-rc.2"},
		{"jaxos v0.2.0", "v0.2.0-rc.1"},
		{"jaxos v0.9007199254740993.0", "v0.9007199254740992.0"},
		{"jaxos v0.2.0-rc.9007199254740993", "v0.2.0-rc.9007199254740992"},
	}
	for _, tc := range cases {
		t.Run("downgrade refused "+tc.installed, func(t *testing.T) {
			f := newInstallFixture(t, tc.tag)
			destScript := "#!/bin/sh\necho \"" + tc.installed + "\"\n"
			f.writeDest(t, destScript, 0o755)
			_, stderr, code := f.runScript(t, nil, 20*time.Second)
			if code == 0 || !strings.Contains(stderr, "downgrade-refused") {
				t.Fatalf("exit = %d, stderr = %s", code, stderr)
			}
			data, _ := os.ReadFile(f.destPath())
			if string(data) != destScript {
				t.Fatalf("downgrade overwrote the binary")
			}
		})
	}
	t.Run("pinned version installs over newer binary", func(t *testing.T) {
		f := newInstallFixture(t, "v0.1.0")
		f.writeDest(t, "#!/bin/sh\necho \"jaxos v0.9.0\"\n", 0o755)
		_, stderr, code := f.runScript(t, map[string]string{"JAXOS_VERSION": "v0.1.0"}, 30*time.Second)
		if code != 0 {
			t.Fatalf("exit = %d, stderr = %s", code, stderr)
		}
		data, _ := f.installedBytes(t)
		if !bytes.Equal(data, f.binary) {
			t.Fatalf("pinned install mismatch")
		}
	})
}

func TestInstallScriptSyntax(t *testing.T) {
	out, err := exec.Command("sh", "-n", installScriptPath(t)).CombinedOutput()
	if err != nil {
		t.Fatalf("sh -n failed: %v\n%s", err, out)
	}
}
