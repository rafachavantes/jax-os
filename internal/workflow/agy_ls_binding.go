package workflow

import (
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"
)

// AgyLSBinding records the verified Linux /proc identity of an Antigravity
// language server listener so Deliver never sends a CSRF token after LS exit
// or ephemeral port reuse.
type AgyLSBinding struct {
	Address     string // verified numeric loopback ip:port (never "localhost")
	PID         int
	StartTicks  uint64 // field 22 (starttime) of /proc/<pid>/stat
	SocketInode uint64 // socket:[<inode>] from /proc/net/tcp[6] & /proc/<pid>/fd
}

// LSBindingResolver resolves and re-verifies a loopback LS socket binding.
type LSBindingResolver interface {
	Resolve(address string) (AgyLSBinding, error)
	Verify(binding AgyLSBinding) error
}

// ProcLSBindingResolver reads Linux /proc directly using only the Go stdlib.
type ProcLSBindingResolver struct {
	procRoot string
	uid      func() int
}

// NewProcLSBindingResolver returns the production /proc binding resolver.
func NewProcLSBindingResolver() *ProcLSBindingResolver {
	return &ProcLSBindingResolver{
		procRoot: "/proc",
		uid:      os.Getuid,
	}
}

type procListenSocket struct {
	addr  netip.Addr
	port  int
	inode uint64
}

func (r *ProcLSBindingResolver) currentUID() int {
	if r.uid != nil {
		return r.uid()
	}
	return os.Getuid()
}

func (r *ProcLSBindingResolver) root() string {
	if r.procRoot != "" {
		return r.procRoot
	}
	return "/proc"
}

func parseLoopbackAddress(address string, allowLocalhost bool) (host string, ip netip.Addr, isLocalhost bool, port int, err error) {
	if address == "" || len(address) > 128 {
		return "", netip.Addr{}, false, 0, errors.New("invalid address length")
	}
	for i := 0; i < len(address); i++ {
		if address[i] <= 0x20 || address[i] >= 0x7f {
			return "", netip.Addr{}, false, 0, errors.New("invalid address characters")
		}
	}
	h, portStr, splitErr := net.SplitHostPort(address)
	if splitErr != nil || h == "" || portStr == "" {
		return "", netip.Addr{}, false, 0, errors.New("invalid host:port")
	}
	for i := 0; i < len(portStr); i++ {
		if portStr[i] < '0' || portStr[i] > '9' {
			return "", netip.Addr{}, false, 0, errors.New("invalid port")
		}
	}
	p, parseErr := strconv.Atoi(portStr)
	if parseErr != nil || p < 1 || p > 65535 {
		return "", netip.Addr{}, false, 0, errors.New("port out of range")
	}
	if h == "localhost" {
		if !allowLocalhost {
			return "", netip.Addr{}, false, 0, errors.New("localhost not permitted here")
		}
		return h, netip.Addr{}, true, p, nil
	}
	parsedIP, ipErr := netip.ParseAddr(h)
	if ipErr != nil || !parsedIP.IsLoopback() || parsedIP.Zone() != "" {
		return "", netip.Addr{}, false, 0, errors.New("non-loopback address")
	}
	parsedIP = parsedIP.Unmap()
	return h, parsedIP, false, p, nil
}

// Resolve locates the unique same-UID LISTEN socket and owning process for a
// loopback host:port (or unambiguous localhost:port) in /proc.
func (r *ProcLSBindingResolver) Resolve(address string) (AgyLSBinding, error) {
	_, ip, isLocalhost, port, err := parseLoopbackAddress(address, true)
	if err != nil {
		return AgyLSBinding{}, err
	}
	expectedUID := r.currentUID()
	var matches []procListenSocket
	if isLocalhost {
		matches, err = r.findListenSockets(expectedUID, port, true, netip.Addr{})
	} else {
		matches, err = r.findListenSockets(expectedUID, port, false, ip)
	}
	if err != nil || len(matches) != 1 {
		return AgyLSBinding{}, errors.New("unique listening loopback socket not found")
	}
	sock := matches[0]
	owners, err := findSocketOwners(r.root(), expectedUID, sock.inode)
	if err != nil || len(owners) != 1 {
		return AgyLSBinding{}, errors.New("unique socket owner process not found")
	}
	pid := owners[0]
	startTicks, err := readProcStartTicks(r.root(), pid)
	if err != nil {
		return AgyLSBinding{}, err
	}
	return AgyLSBinding{
		Address:     net.JoinHostPort(sock.addr.String(), strconv.Itoa(sock.port)),
		PID:         pid,
		StartTicks:  startTicks,
		SocketInode: sock.inode,
	}, nil
}

// Verify confirms that the originally resolved (Address, PID, StartTicks,
// SocketInode) tuple is still live, owned by os.Getuid(), and in LISTEN state.
func (r *ProcLSBindingResolver) Verify(binding AgyLSBinding) error {
	if binding.PID <= 0 || binding.SocketInode == 0 {
		return errors.New("incomplete ls binding")
	}
	_, ip, _, port, err := parseLoopbackAddress(binding.Address, false)
	if err != nil {
		return err
	}
	expectedUID := r.currentUID()
	pidPath := filepath.Join(r.root(), strconv.Itoa(binding.PID))
	var st unix.Stat_t
	if err := unix.Stat(pidPath, &st); err != nil || st.Uid != uint32(expectedUID) {
		return errors.New("ls process missing or uid mismatch")
	}
	startTicks, err := readProcStartTicks(r.root(), binding.PID)
	if err != nil || startTicks != binding.StartTicks {
		return errors.New("ls process start ticks mismatch")
	}
	if !pidOwnsSocketInode(r.root(), binding.PID, binding.SocketInode) {
		return errors.New("ls process no longer holds socket inode")
	}
	matches, err := r.findListenSockets(expectedUID, port, false, ip)
	if err != nil {
		return err
	}
	if len(matches) != 1 || matches[0].inode != binding.SocketInode {
		return errors.New("ls socket no longer uniquely listening")
	}
	return nil
}

func (r *ProcLSBindingResolver) findListenSockets(expectedUID, targetPort int, matchLocalhost bool, targetIP netip.Addr) ([]procListenSocket, error) {
	v4Target := netip.MustParseAddr("127.0.0.1")
	v6Target := netip.MustParseAddr("::1")

	needV4Table := matchLocalhost || targetIP.Is4()
	// Always require /proc/net/tcp6: pure IPv6 listeners live there, and IPv4
	// loopback listeners may also appear as IPv4-mapped sockets in tcp6.
	var matches []procListenSocket

	if needV4Table {
		raw4, err4 := os.ReadFile(filepath.Join(r.root(), "net", "tcp"))
		if err4 != nil {
			return nil, fmt.Errorf("read proc net tcp: %w", err4)
		}
		for _, s := range parseProcNetTCP(string(raw4), false, expectedUID, targetPort) {
			if matchLocalhost && s.addr == v4Target {
				matches = append(matches, s)
			} else if !matchLocalhost && s.addr == targetIP {
				matches = append(matches, s)
			}
		}
	}

	raw6, err6 := os.ReadFile(filepath.Join(r.root(), "net", "tcp6"))
	if err6 != nil {
		return nil, fmt.Errorf("read proc net tcp6: %w", err6)
	}
	for _, s := range parseProcNetTCP(string(raw6), true, expectedUID, targetPort) {
		if matchLocalhost {
			if (s.addr.Is4() && s.addr == v4Target) || (s.addr.Is6() && s.addr == v6Target) {
				matches = append(matches, s)
			}
		} else if targetIP.Is4() && s.addr.Is4() && s.addr == targetIP {
			matches = append(matches, s)
		} else if targetIP.Is6() && s.addr.Is6() && s.addr == targetIP {
			matches = append(matches, s)
		}
	}

	return matches, nil
}

func parseProcNetTCP(content string, ipv6 bool, expectedUID, targetPort int) []procListenSocket {
	lines := strings.Split(content, "\n")
	var out []procListenSocket
	for i, line := range lines {
		if i == 0 {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 10 {
			continue
		}
		if !strings.EqualFold(fields[3], "0A") {
			continue
		}
		uid, err := strconv.Atoi(fields[7])
		if err != nil || uid != expectedUID {
			continue
		}
		inode, err := strconv.ParseUint(fields[9], 10, 64)
		if err != nil || inode == 0 {
			continue
		}
		addrHex, portHex, ok := strings.Cut(fields[1], ":")
		if !ok {
			continue
		}
		port64, err := strconv.ParseUint(portHex, 16, 16)
		if err != nil || int(port64) != targetPort {
			continue
		}
		addr, ok := decodeProcAddrHex(addrHex, ipv6)
		if !ok {
			continue
		}
		out = append(out, procListenSocket{
			addr:  addr,
			port:  targetPort,
			inode: inode,
		})
	}
	return out
}

func decodeProcAddrHex(hexStr string, ipv6 bool) (netip.Addr, bool) {
	if !ipv6 {
		if len(hexStr) != 8 {
			return netip.Addr{}, false
		}
		word, err := strconv.ParseUint(hexStr, 16, 32)
		if err != nil {
			return netip.Addr{}, false
		}
		var b [4]byte
		binary.NativeEndian.PutUint32(b[:], uint32(word))
		return netip.AddrFrom4(b), true
	}
	if len(hexStr) != 32 {
		return netip.Addr{}, false
	}
	var b [16]byte
	for i := 0; i < 4; i++ {
		word, err := strconv.ParseUint(hexStr[i*8:(i+1)*8], 16, 32)
		if err != nil {
			return netip.Addr{}, false
		}
		binary.NativeEndian.PutUint32(b[i*4:(i+1)*4], uint32(word))
	}
	addr := netip.AddrFrom16(b)
	if addr.Is4In6() {
		return addr.Unmap(), true
	}
	return addr, true
}

func findSocketOwners(procRoot string, expectedUID int, inode uint64) ([]int, error) {
	entries, err := os.ReadDir(procRoot)
	if err != nil {
		return nil, err
	}
	var owners []int
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid <= 0 {
			continue
		}
		var st unix.Stat_t
		if err := unix.Stat(filepath.Join(procRoot, entry.Name()), &st); err != nil || st.Uid != uint32(expectedUID) {
			continue
		}
		if pidOwnsSocketInode(procRoot, pid, inode) {
			owners = append(owners, pid)
		}
	}
	return owners, nil
}

func pidOwnsSocketInode(procRoot string, pid int, inode uint64) bool {
	fdDir := filepath.Join(procRoot, strconv.Itoa(pid), "fd")
	entries, err := os.ReadDir(fdDir)
	if err != nil {
		return false
	}
	want := fmt.Sprintf("socket:[%d]", inode)
	for _, entry := range entries {
		target, err := os.Readlink(filepath.Join(fdDir, entry.Name()))
		if err == nil && target == want {
			return true
		}
	}
	return false
}

func readProcStartTicks(procRoot string, pid int) (uint64, error) {
	raw, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(pid), "stat"))
	if err != nil {
		return 0, err
	}
	text := string(raw)
	idx := strings.LastIndexByte(text, ')')
	if idx < 0 || idx+1 >= len(text) {
		return 0, errors.New("malformed proc stat")
	}
	// Field 3 (state) is fields[0]; field 22 (starttime) is fields[19].
	fields := strings.Fields(text[idx+1:])
	if len(fields) <= 19 {
		return 0, errors.New("short proc stat")
	}
	return strconv.ParseUint(fields[19], 10, 64)
}
