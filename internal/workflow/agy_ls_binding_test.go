package workflow

import (
	"encoding/binary"
	"fmt"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func formatProcIPv4Hex(addr netip.Addr) string {
	b := addr.As4()
	return fmt.Sprintf("%08X", binary.NativeEndian.Uint32(b[:]))
}

func formatProcIPv6Hex(addr netip.Addr) string {
	b := addr.As16()
	var sb strings.Builder
	for i := 0; i < 4; i++ {
		fmt.Fprintf(&sb, "%08X", binary.NativeEndian.Uint32(b[i*4:(i+1)*4]))
	}
	return sb.String()
}

func writeFakeProcNet(t *testing.T, procRoot, name string, lines []string) {
	t.Helper()
	dir := filepath.Join(procRoot, "net")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	header := "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
	content := header + strings.Join(lines, "\n") + "\n"
	if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func writeFakeProcPID(t *testing.T, procRoot string, pid int, comm string, startTicks uint64, socketInodes []uint64) {
	t.Helper()
	pidDir := filepath.Join(procRoot, strconv.Itoa(pid))
	fdDir := filepath.Join(pidDir, "fd")
	if err := os.MkdirAll(fdDir, 0o700); err != nil {
		t.Fatal(err)
	}
	// Fields after ")": state(0) .. fields[18]=0, fields[19]=starttime (field 22).
	statLine := fmt.Sprintf("%d (%s) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 %d 1000 10\n", pid, comm, startTicks)
	if err := os.WriteFile(filepath.Join(pidDir, "stat"), []byte(statLine), 0o600); err != nil {
		t.Fatal(err)
	}
	for i, ino := range socketInodes {
		target := fmt.Sprintf("socket:[%d]", ino)
		if err := os.Symlink(target, filepath.Join(fdDir, strconv.Itoa(i+3))); err != nil {
			t.Fatal(err)
		}
	}
}

func TestProcLSBindingResolverLiveSocketAndPortReuse(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen tcp4: %v", err)
	}
	addr := ln.Addr().String()
	_, portStr, _ := net.SplitHostPort(addr)

	resolver := NewProcLSBindingResolver()
	binding, err := resolver.Resolve(addr)
	if err != nil {
		_ = ln.Close()
		t.Fatalf("Resolve(%q): %v", addr, err)
	}
	if binding.Address != addr {
		t.Fatalf("binding.Address = %q, want %q", binding.Address, addr)
	}
	if binding.PID != os.Getpid() {
		t.Fatalf("binding.PID = %d, want %d", binding.PID, os.Getpid())
	}
	if binding.StartTicks == 0 || binding.SocketInode == 0 {
		t.Fatalf("unexpected zero binding fields: %+v", binding)
	}
	if err := resolver.Verify(binding); err != nil {
		_ = ln.Close()
		t.Fatalf("Verify(live): %v", err)
	}

	// Simulate localhost resolution when only IPv4 listens on this ephemeral port.
	viaLocalhost, err := resolver.Resolve("localhost:" + portStr)
	if err != nil {
		_ = ln.Close()
		t.Fatalf("Resolve(localhost:%s): %v", portStr, err)
	}
	if viaLocalhost.Address != addr || viaLocalhost.SocketInode != binding.SocketInode {
		t.Fatalf("viaLocalhost = %+v, want %+v", viaLocalhost, binding)
	}

	// Close original LS listener and immediately bind a replacement listener on the same port.
	if err := ln.Close(); err != nil {
		t.Fatal(err)
	}
	replacement, err := net.Listen("tcp4", addr)
	if err != nil {
		t.Fatalf("bind replacement on %s: %v", addr, err)
	}
	defer func() { _ = replacement.Close() }()

	if err := resolver.Verify(binding); err == nil {
		t.Fatal("Verify must fail after listener closed and port reused by new socket inode")
	}
}

func TestProcLSBindingResolverSyntheticProcCases(t *testing.T) {
	uid := os.Getuid()
	v4Hex := formatProcIPv4Hex(netip.MustParseAddr("127.0.0.1"))
	v6Hex := formatProcIPv6Hex(netip.MustParseAddr("::1"))
	v4In6Hex := formatProcIPv6Hex(netip.MustParseAddr("::ffff:127.0.0.1"))

	t.Run("comm with spaces and parens plus ipv4-mapped tcp6 normalized as ipv4", func(t *testing.T) {
		procRoot := t.TempDir()
		writeFakeProcNet(t, procRoot, "tcp", nil)
		writeFakeProcNet(t, procRoot, "tcp6", []string{
			fmt.Sprintf("   0: %s:1F90 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 98765 1 0", v4In6Hex, uid),
		})
		writeFakeProcPID(t, procRoot, 4242, "agy (ls) helper", 555666, []uint64{98765})

		r := &ProcLSBindingResolver{procRoot: procRoot, uid: func() int { return uid }}
		got, err := r.Resolve("127.0.0.1:8080")
		if err != nil {
			t.Fatalf("Resolve(127.0.0.1:8080): %v", err)
		}
		if got.Address != "127.0.0.1:8080" || got.PID != 4242 || got.StartTicks != 555666 || got.SocketInode != 98765 {
			t.Fatalf("got = %+v", got)
		}
		// Must NOT match pure IPv6 [::1]:8080.
		if _, err := r.Resolve("[::1]:8080"); err == nil {
			t.Fatal("IPv4-mapped tcp6 entry must not match pure IPv6 ::1")
		}
		if err := r.Verify(got); err != nil {
			t.Fatalf("Verify: %v", err)
		}
	})

	t.Run("pure ipv6 loopback resolution", func(t *testing.T) {
		procRoot := t.TempDir()
		writeFakeProcNet(t, procRoot, "tcp", nil)
		writeFakeProcNet(t, procRoot, "tcp6", []string{
			fmt.Sprintf("   0: %s:1F91 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 77777 1 0", v6Hex, uid),
		})
		writeFakeProcPID(t, procRoot, 5151, "agy", 12345, []uint64{77777})

		r := &ProcLSBindingResolver{procRoot: procRoot, uid: func() int { return uid }}
		got, err := r.Resolve("localhost:8081")
		if err != nil {
			t.Fatalf("Resolve(localhost:8081): %v", err)
		}
		if got.Address != "[::1]:8081" || got.PID != 5151 || got.SocketInode != 77777 {
			t.Fatalf("got = %+v", got)
		}
	})

	t.Run("rejects ambiguous dual-stack localhost", func(t *testing.T) {
		procRoot := t.TempDir()
		writeFakeProcNet(t, procRoot, "tcp", []string{
			fmt.Sprintf("   0: %s:1F92 00000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 11111 1 0", v4Hex, uid),
		})
		writeFakeProcNet(t, procRoot, "tcp6", []string{
			fmt.Sprintf("   0: %s:1F92 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 22222 1 0", v6Hex, uid),
		})
		writeFakeProcPID(t, procRoot, 6161, "agy", 999, []uint64{11111, 22222})

		r := &ProcLSBindingResolver{procRoot: procRoot, uid: func() int { return uid }}
		if _, err := r.Resolve("localhost:8082"); err == nil {
			t.Fatal("expected dual-stack localhost rejection")
		}
	})

	t.Run("rejects inode 0, wrong uid, zero or multiple owners, non-loopback, unavailable proc", func(t *testing.T) {
		procRoot := t.TempDir()
		writeFakeProcNet(t, procRoot, "tcp", []string{
			fmt.Sprintf("   0: %s:1F93 00000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 0 1 0", v4Hex, uid),
			fmt.Sprintf("   1: %s:1F94 00000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 33333 1 0", v4Hex, uid+1),
			fmt.Sprintf("   2: %s:1F95 00000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 44444 1 0", v4Hex, uid),
			fmt.Sprintf("   3: %s:1F96 00000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 55555 1 0", v4Hex, uid),
		})
		writeFakeProcNet(t, procRoot, "tcp6", nil)
		// 44444 has 0 owners; 55555 has 2 owners.
		writeFakeProcPID(t, procRoot, 7001, "p1", 10, []uint64{55555})
		writeFakeProcPID(t, procRoot, 7002, "p2", 20, []uint64{55555})

		r := &ProcLSBindingResolver{procRoot: procRoot, uid: func() int { return uid }}
		for _, addr := range []string{
			"127.0.0.1:8083", // inode == 0
			"127.0.0.1:8084", // wrong uid
			"127.0.0.1:8085", // 0 owners
			"127.0.0.1:8086", // 2 owners
			"192.168.1.5:8080",
			"http://127.0.0.1:8080",
			"example.com:8080",
			"127.0.0.1:0",
			"127.0.0.1:70000",
			"127.0.0.1:8080\n",
			"",
		} {
			if _, err := r.Resolve(addr); err == nil {
				t.Fatalf("Resolve(%q) succeeded, want error", addr)
			}
		}

		broken := &ProcLSBindingResolver{procRoot: filepath.Join(t.TempDir(), "missing"), uid: func() int { return uid }}
		if _, err := broken.Resolve("127.0.0.1:8080"); err == nil {
			t.Fatal("expected error when /proc is unavailable")
		}
	})

	t.Run("unreadable tcp6 fails closed in both Resolve and Verify", func(t *testing.T) {
		procRoot := t.TempDir()
		writeFakeProcNet(t, procRoot, "tcp", []string{
			fmt.Sprintf("   0: %s:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 98765 1 0", v4Hex, uid),
		})
		// Intentionally omit /proc/net/tcp6 so reading tcp6 returns an error.
		writeFakeProcPID(t, procRoot, 4242, "agy", 555666, []uint64{98765})

		r := &ProcLSBindingResolver{procRoot: procRoot, uid: func() int { return uid }}
		if _, err := r.Resolve("localhost:8080"); err == nil {
			t.Fatal("Resolve(localhost:8080) must fail closed when tcp6 is unreadable")
		}
		if _, err := r.Resolve("127.0.0.1:8080"); err == nil {
			t.Fatal("Resolve(127.0.0.1:8080) must fail closed when tcp6 is unreadable")
		}
		if err := r.Verify(AgyLSBinding{
			Address:     "127.0.0.1:8080",
			PID:         4242,
			StartTicks:  555666,
			SocketInode: 98765,
		}); err == nil {
			t.Fatal("Verify must fail closed when tcp6 is unreadable")
		}
	})

	t.Run("second matching listener appearing after registration causes Verify to fail", func(t *testing.T) {
		procRoot := t.TempDir()
		writeFakeProcNet(t, procRoot, "tcp", []string{
			fmt.Sprintf("   0: %s:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 98765 1 0", v4Hex, uid),
		})
		writeFakeProcNet(t, procRoot, "tcp6", nil)
		writeFakeProcPID(t, procRoot, 4242, "agy", 555666, []uint64{98765})

		r := &ProcLSBindingResolver{procRoot: procRoot, uid: func() int { return uid }}
		binding, err := r.Resolve("127.0.0.1:8080")
		if err != nil {
			t.Fatalf("Resolve: %v", err)
		}
		if err := r.Verify(binding); err != nil {
			t.Fatalf("Verify(unique): %v", err)
		}

		// A second same-UID LISTEN socket appears on the same 127.0.0.1:8080 (e.g. IPv4-mapped in tcp6).
		writeFakeProcNet(t, procRoot, "tcp6", []string{
			fmt.Sprintf("   0: %s:1F90 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 %d 0 99999 1 0", v4In6Hex, uid),
		})
		if err := r.Verify(binding); err == nil {
			t.Fatal("Verify must fail when a second matching listener appears alongside binding.SocketInode")
		}
	})
}
