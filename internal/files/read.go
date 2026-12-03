package files

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"

	"golang.org/x/sys/unix"
)

const (
	ReadCap         = 2 * 1024 * 1024
	UploadCap       = 5 * 1024 * 1024
	RawPDFCap       = 20 * 1024 * 1024
	RawMediaCap     = 64 * 1024 * 1024
	StreamChunkSize = 64 * 1024
	BinaryPrefixLen = 8192
)

// ReadResult is the /api/files/read payload.
type ReadResult struct {
	Binary  bool    `json:"binary"`
	Content *string `json:"content"`
	Hash    string  `json:"hash"`
	Size    int64   `json:"size"`
}

// VerifiedFile is an open, TOCTOU-checked regular file ready for streaming.
type VerifiedFile struct {
	File *os.File
	Size int64
}

func (v *VerifiedFile) Close() error {
	if v.File == nil {
		return nil
	}
	return v.File.Close()
}

// IsBinary reports whether the first BinaryPrefixLen bytes contain a NUL.
func IsBinary(data []byte) bool {
	n := len(data)
	if n > BinaryPrefixLen {
		n = BinaryPrefixLen
	}
	for _, b := range data[:n] {
		if b == 0 {
			return true
		}
	}
	return false
}

func openNoFollow(abs string) (int, error) {
	return unix.Open(abs, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK, 0)
}

func isRegularStat(st *unix.Stat_t) bool {
	return st.Mode&unix.S_IFMT == unix.S_IFREG
}

// ReadFileAt reads a file with a 2 MiB cap, returning binary metadata for
// oversized or NUL-containing content.
func ReadFileAt(base, rel string) (ReadResult, error) {
	abs, err := ResolveWithin(base, rel)
	if err != nil {
		return ReadResult{}, err
	}
	fd, err := openNoFollow(abs)
	if err != nil {
		return ReadResult{}, err
	}
	file := os.NewFile(uintptr(fd), abs)
	defer func() { _ = file.Close() }()

	var before unix.Stat_t
	if err := unix.Fstat(fd, &before); err != nil {
		return ReadResult{}, err
	}
	if !isRegularStat(&before) {
		return ReadResult{}, errors.New("not a regular file")
	}
	if before.Size > ReadCap {
		return ReadResult{Binary: true, Content: nil, Hash: "", Size: before.Size}, nil
	}
	data, err := io.ReadAll(io.LimitReader(file, ReadCap+1))
	if err != nil {
		return ReadResult{}, err
	}
	var after unix.Stat_t
	if err := unix.Fstat(fd, &after); err != nil {
		return ReadResult{}, err
	}
	if int64(len(data)) > ReadCap || after.Size > ReadCap {
		size := int64(len(data))
		if after.Size > size {
			size = after.Size
		}
		return ReadResult{Binary: true, Content: nil, Hash: "", Size: size}, nil
	}
	sum := sha256.Sum256(data)
	hash := hex.EncodeToString(sum[:])
	if IsBinary(data) {
		return ReadResult{Binary: true, Content: nil, Hash: hash, Size: int64(len(data))}, nil
	}
	content := string(data)
	return ReadResult{Binary: false, Content: &content, Hash: hash, Size: int64(len(data))}, nil
}

func extension(rel string) string {
	ext := rel
	if i := strings.LastIndex(rel, "."); i >= 0 {
		ext = rel[i+1:]
	}
	return strings.ToLower(ext)
}

// ImageMIME maps a filename to a raw-preview image MIME type.
func ImageMIME(rel string) (string, bool) {
	switch extension(rel) {
	case "png":
		return "image/png", true
	case "jpg", "jpeg":
		return "image/jpeg", true
	case "gif":
		return "image/gif", true
	case "webp":
		return "image/webp", true
	case "svg":
		return "image/svg+xml", true
	}
	return "", false
}

// MediaMIME maps a filename to its streaming MIME type, kind and cap.
func MediaMIME(rel string) (mime string, kind string, capBytes int64, ok bool) {
	switch extension(rel) {
	case "pdf":
		return "application/pdf", "pdf", RawPDFCap, true
	case "mp3":
		return "audio/mpeg", "audio", RawMediaCap, true
	case "m4a":
		return "audio/mp4", "audio", RawMediaCap, true
	case "wav":
		return "audio/wav", "audio", RawMediaCap, true
	case "ogg":
		return "audio/ogg", "audio", RawMediaCap, true
	case "aac":
		return "audio/aac", "audio", RawMediaCap, true
	case "mp4":
		return "video/mp4", "video", RawMediaCap, true
	case "webm":
		return "video/webm", "video", RawMediaCap, true
	case "mov":
		return "video/quicktime", "video", RawMediaCap, true
	}
	return "", "", 0, false
}

// ReadRawPreviewAt reads a whole image preview capped at UploadCap.
func ReadRawPreviewAt(base, rel string) ([]byte, error) {
	abs, err := ResolveWithin(base, rel)
	if err != nil {
		return nil, err
	}
	fd, err := openNoFollow(abs)
	if err != nil {
		return nil, err
	}
	file := os.NewFile(uintptr(fd), abs)
	defer func() { _ = file.Close() }()

	var before unix.Stat_t
	if err := unix.Fstat(fd, &before); err != nil {
		return nil, err
	}
	if !isRegularStat(&before) {
		return nil, errors.New("not a regular file")
	}
	if before.Size > UploadCap {
		return nil, ErrTooLarge
	}
	data, err := io.ReadAll(io.LimitReader(file, UploadCap+1))
	if err != nil {
		return nil, err
	}
	var after unix.Stat_t
	if err := unix.Fstat(fd, &after); err != nil {
		return nil, err
	}
	if int64(len(data)) > UploadCap || after.Size > UploadCap {
		return nil, ErrTooLarge
	}
	return data, nil
}

// OpenVerifiedRegularAt resolves and opens a regular file with TOCTOU
// symlink-swap protection and an optional size cap.
func OpenVerifiedRegularAt(base, rel string, maxSize int64) (*VerifiedFile, error) {
	abs, err := ResolveWithin(base, rel)
	if err != nil {
		return nil, err
	}
	fd, err := openNoFollow(abs)
	if err != nil {
		return nil, err
	}
	file := os.NewFile(uintptr(fd), abs)
	closeOnError := func(err error) (*VerifiedFile, error) {
		_ = file.Close()
		return nil, err
	}
	var opened unix.Stat_t
	if err := unix.Fstat(fd, &opened); err != nil {
		return closeOnError(err)
	}
	if !isRegularStat(&opened) {
		return closeOnError(errors.New("not a regular file"))
	}
	listed, err := os.Lstat(abs)
	if err != nil {
		return closeOnError(err)
	}
	listedStat, ok := listed.Sys().(*syscall.Stat_t)
	if !ok || listedStat.Dev != opened.Dev || listedStat.Ino != opened.Ino {
		return closeOnError(ErrChangedOnDisk)
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil || resolved != abs {
		return closeOnError(ErrChangedOnDisk)
	}
	if maxSize > 0 && opened.Size > maxSize {
		return closeOnError(ErrTooLarge)
	}
	return &VerifiedFile{File: file, Size: opened.Size}, nil
}

const attrChars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$&+-.^_`|~"

func isAttrChar(b byte) bool {
	return strings.IndexByte(attrChars, b) >= 0
}

// ContentDisposition builds an RFC 5987 attachment disposition with an ASCII
// fallback and a percent-encoded UTF-8 filename.
func ContentDisposition(filename string) (string, error) {
	var fallback strings.Builder
	for _, r := range filename {
		if r < 0x20 || r == 0x7f {
			return "", errors.New("invalid filename")
		}
		if r > 0x7e || r == '"' || r == '\\' {
			fallback.WriteByte('_')
			continue
		}
		fallback.WriteRune(r)
	}
	var encoded strings.Builder
	for i := 0; i < len(filename); i++ {
		b := filename[i]
		if b < 0x80 && isAttrChar(b) {
			encoded.WriteByte(b)
			continue
		}
		encoded.WriteString(fmt.Sprintf("%%%02X", b))
	}
	return fmt.Sprintf(`attachment; filename="%s"; filename*=UTF-8''%s`, fallback.String(), encoded.String()), nil
}

// ByteRange is an inclusive single byte range.
type ByteRange struct {
	Start int64
	End   int64
}

var rangeHeaderRe = regexp.MustCompile(`^bytes=(\d*)-(\d*)$`)

// parseDigits saturates on overflow: a huge bound has the same satisfiability
// outcome as the JS Number it mirrors (start huge -> unsatisfiable, end/suffix
// huge -> clamped by size).
func parseDigits(raw string) (int64, bool) {
	value, err := strconv.ParseUint(raw, 10, 64)
	if err != nil {
		if errors.Is(err, strconv.ErrRange) {
			return math.MaxInt64, true
		}
		return 0, false
	}
	if value > math.MaxInt64 {
		return math.MaxInt64, true
	}
	return int64(value), true
}

// ParseRange parses a single `Range: bytes=...` header against size.
// present=false means no Range header at all: (nil, true) asks the caller to
// stream a full 200. A present but malformed/unsatisfiable range returns
// (nil, false) so the caller answers 416.
func ParseRange(values []string, present bool, size int64) (*ByteRange, bool) {
	if !present {
		return nil, true
	}
	if len(values) != 1 {
		return nil, false
	}
	matches := rangeHeaderRe.FindStringSubmatch(strings.TrimSpace(values[0]))
	if matches == nil || (matches[1] == "" && matches[2] == "") {
		return nil, false
	}
	var start, end int64
	if matches[1] == "" {
		suffixLength, ok := parseDigits(matches[2])
		if !ok || suffixLength <= 0 {
			return nil, false
		}
		start = size - suffixLength
		if start < 0 {
			start = 0
		}
		end = size - 1
	} else {
		var ok bool
		if start, ok = parseDigits(matches[1]); !ok {
			return nil, false
		}
		if matches[2] == "" {
			end = size - 1
		} else if end, ok = parseDigits(matches[2]); !ok {
			return nil, false
		}
	}
	if start < 0 || start >= size || start > end {
		return nil, false
	}
	if end > size-1 {
		end = size - 1
	}
	return &ByteRange{Start: start, End: end}, true
}
