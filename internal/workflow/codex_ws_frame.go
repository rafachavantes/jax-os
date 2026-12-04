package workflow

import (
	"bufio"
	"crypto/rand"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"
	"sync"
)

// Minimal RFC 6455 client framing: masked client frames, unmasked server
// text/continuation/close/ping frames, no compression, and an aggregate 1 MiB
// message cap across fragments.

const (
	wsOpcodeContinuation = 0x0
	wsOpcodeText         = 0x1
	wsOpcodeClose        = 0x8
	wsOpcodePing         = 0x9
	wsOpcodePong         = 0xA
	wsGUID               = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
	wsMaxMessageBytes    = 1024 * 1024
)

var (
	errWSDenied   = errors.New("websocket upgrade failed")
	errWSClosed   = errors.New("websocket closed")
	errWSProtocol = errors.New("websocket protocol error")
)

type wsFrameConn struct {
	conn net.Conn
	r    *bufio.Reader
	wmu  sync.Mutex
}

func newWSFrameConn(conn net.Conn, r *bufio.Reader) *wsFrameConn {
	return &wsFrameConn{conn: conn, r: r}
}

// upgradeWS performs the HTTP Upgrade handshake over an already-dialed conn.
func upgradeWS(conn net.Conn, r *bufio.Reader) (*wsFrameConn, error) {
	var keyBytes [16]byte
	if _, err := rand.Read(keyBytes[:]); err != nil {
		return nil, err
	}
	key := base64.StdEncoding.EncodeToString(keyBytes[:])
	request := "GET / HTTP/1.1\r\n" +
		"Host: localhost\r\n" +
		"Upgrade: websocket\r\n" +
		"Connection: Upgrade\r\n" +
		"Sec-WebSocket-Key: " + key + "\r\n" +
		"Sec-WebSocket-Version: 13\r\n\r\n"
	if _, err := io.WriteString(conn, request); err != nil {
		return nil, err
	}
	status, err := r.ReadString('\n')
	if err != nil {
		return nil, err
	}
	if !strings.Contains(status, " 101 ") {
		return nil, errWSDenied
	}
	headers := map[string]string{}
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			return nil, err
		}
		line = strings.TrimRight(line, "\r\n")
		if line == "" {
			break
		}
		if i := strings.Index(line, ":"); i > 0 {
			headers[strings.ToLower(strings.TrimSpace(line[:i]))] = strings.TrimSpace(line[i+1:])
		}
	}
	mac := sha1.Sum([]byte(key + wsGUID))
	wantAccept := base64.StdEncoding.EncodeToString(mac[:])
	if got := headers["sec-websocket-accept"]; got != "" && got != wantAccept {
		return nil, errWSProtocol
	}
	if !strings.EqualFold(headers["upgrade"], "websocket") {
		return nil, errWSDenied
	}
	return newWSFrameConn(conn, r), nil
}

func (c *wsFrameConn) writeFrame(opcode byte, payload []byte) error {
	c.wmu.Lock()
	defer c.wmu.Unlock()
	header := make([]byte, 0, 14)
	header = append(header, 0x80|opcode)
	n := len(payload)
	switch {
	case n <= 125:
		header = append(header, byte(n)|0x80)
	case n <= 0xFFFF:
		header = append(header, 126|0x80, byte(n>>8), byte(n))
	default:
		header = append(header, 127|0x80)
		var length [8]byte
		binary.BigEndian.PutUint64(length[:], uint64(n))
		header = append(header, length[:]...)
	}
	var mask [4]byte
	if _, err := rand.Read(mask[:]); err != nil {
		return err
	}
	header = append(header, mask[:]...)
	masked := make([]byte, len(payload))
	for i := range payload {
		masked[i] = payload[i] ^ mask[i%4]
	}
	if _, err := c.conn.Write(append(header, masked...)); err != nil {
		return err
	}
	return nil
}

func (c *wsFrameConn) sendText(payload []byte) error { return c.writeFrame(wsOpcodeText, payload) }
func (c *wsFrameConn) sendPong(payload []byte) error { return c.writeFrame(wsOpcodePong, payload) }
func (c *wsFrameConn) sendClose() error              { return c.writeFrame(wsOpcodeClose, nil) }

func (c *wsFrameConn) readFrame() (fin bool, opcode byte, payload []byte, err error) {
	head := make([]byte, 2)
	if _, err = io.ReadFull(c.r, head); err != nil {
		return false, 0, nil, err
	}
	fin = head[0]&0x80 != 0
	if head[0]&0x70 != 0 {
		return false, 0, nil, errWSProtocol
	}
	opcode = head[0] & 0x0f
	masked := head[1]&0x80 != 0
	length := uint64(head[1] & 0x7f)
	switch length {
	case 126:
		var ext [2]byte
		if _, err = io.ReadFull(c.r, ext[:]); err != nil {
			return false, 0, nil, err
		}
		length = uint64(binary.BigEndian.Uint16(ext[:]))
	case 127:
		var ext [8]byte
		if _, err = io.ReadFull(c.r, ext[:]); err != nil {
			return false, 0, nil, err
		}
		length = binary.BigEndian.Uint64(ext[:])
	}
	if length > wsMaxMessageBytes {
		return false, 0, nil, errWSProtocol
	}
	var mask [4]byte
	if masked {
		if _, err = io.ReadFull(c.r, mask[:]); err != nil {
			return false, 0, nil, err
		}
	}
	payload = make([]byte, length)
	if _, err = io.ReadFull(c.r, payload); err != nil {
		return false, 0, nil, err
	}
	if masked {
		for i := range payload {
			payload[i] ^= mask[i%4]
		}
	}
	return fin, opcode, payload, nil
}

// readMessage reassembles a fragmented message, answers pings mid-fragment and
// enforces the aggregate 1 MiB cap immediately.
func (c *wsFrameConn) readMessage() ([]byte, error) {
	var message []byte
	inMessage := false
	for {
		fin, opcode, payload, err := c.readFrame()
		if err != nil {
			return nil, err
		}
		switch opcode {
		case wsOpcodePing:
			if err := c.sendPong(payload); err != nil {
				return nil, err
			}
			continue
		case wsOpcodePong:
			continue
		case wsOpcodeClose:
			_ = c.sendClose()
			return nil, errWSClosed
		case wsOpcodeText:
			if inMessage {
				return nil, errWSProtocol
			}
			inMessage = true
			message = append(message, payload...)
		case wsOpcodeContinuation:
			if !inMessage {
				return nil, errWSProtocol
			}
			message = append(message, payload...)
		default:
			return nil, errWSProtocol
		}
		if len(message) > wsMaxMessageBytes {
			_ = c.closeWithProtocolError()
			return nil, errWSProtocol
		}
		if fin {
			if !inMessage {
				return nil, errWSProtocol
			}
			return message, nil
		}
	}
}

func (c *wsFrameConn) closeWithProtocolError() error {
	_ = c.sendClose()
	return c.conn.Close()
}

func (c *wsFrameConn) Close() error {
	_ = c.sendClose()
	return c.conn.Close()
}

func (c *wsFrameConn) String() string { return fmt.Sprintf("ws(%s)", c.conn.RemoteAddr()) }
