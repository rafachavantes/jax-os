package files

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestIsBinary(t *testing.T) {
	at8191 := bytes.Repeat([]byte("a"), 8192)
	at8191[8191] = 0
	if !IsBinary(at8191) {
		t.Fatal("NUL at byte 8191 must be binary")
	}
	at8192 := bytes.Repeat([]byte("a"), 8193)
	at8192[8192] = 0
	if IsBinary(at8192) {
		t.Fatal("NUL at byte 8192 must not be binary")
	}
	if IsBinary([]byte("plain text")) {
		t.Fatal("text misdetected as binary")
	}
}

func TestReadFileAt(t *testing.T) {
	base := t.TempDir()
	mustWrite(t, filepath.Join(base, "hello.txt"), "hello")
	got, err := ReadFileAt(base, "hello.txt")
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte("hello"))
	if got.Binary || got.Content == nil || *got.Content != "hello" || got.Hash != hex.EncodeToString(sum[:]) || got.Size != 5 {
		t.Fatalf("read = %+v", got)
	}

	binaryPath := filepath.Join(base, "blob.bin")
	if err := os.WriteFile(binaryPath, []byte{1, 2, 0, 4}, 0o644); err != nil {
		t.Fatal(err)
	}
	got, err = ReadFileAt(base, "blob.bin")
	if err != nil {
		t.Fatal(err)
	}
	if !got.Binary || got.Content != nil || got.Hash == "" || got.Size != 4 {
		t.Fatalf("binary read = %+v", got)
	}

	oversize := filepath.Join(base, "big.txt")
	if err := os.WriteFile(oversize, bytes.Repeat([]byte("a"), ReadCap+1), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err = ReadFileAt(base, "big.txt")
	if err != nil {
		t.Fatal(err)
	}
	if !got.Binary || got.Content != nil || got.Hash != "" || got.Size != ReadCap+1 {
		t.Fatalf("oversize read = %+v", got)
	}
}

func TestReadFileAtSymlinkEscape(t *testing.T) {
	root := t.TempDir()
	base := filepath.Join(root, "repos")
	mustMkdir(t, base)
	outside := filepath.Join(root, "outside.txt")
	mustWrite(t, outside, "secret")
	if err := os.Symlink(outside, filepath.Join(base, "link.txt")); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadFileAt(base, "link.txt"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("err = %v", err)
	}
	if _, err := ReadRawPreviewAt(base, "link.txt"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("preview err = %v", err)
	}
	if _, err := OpenVerifiedRegularAt(base, "link.txt", 0); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("verified err = %v", err)
	}
}

func TestReadRawPreviewAt(t *testing.T) {
	base := t.TempDir()
	png := []byte("\x89PNG\r\n")
	mustWrite(t, filepath.Join(base, "img.png"), string(png))
	got, err := ReadRawPreviewAt(base, "img.png")
	if err != nil || !bytes.Equal(got, png) {
		t.Fatalf("preview = %v, %v", got, err)
	}
	if err := os.WriteFile(filepath.Join(base, "big.bin"), bytes.Repeat([]byte("a"), UploadCap+1), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadRawPreviewAt(base, "big.bin"); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("err = %v", err)
	}
}

func TestMIMETables(t *testing.T) {
	cases := map[string]string{
		"a.png": "image/png", "a.JPG": "image/jpeg", "a.jpeg": "image/jpeg",
		"a.gif": "image/gif", "a.webp": "image/webp", "a.svg": "image/svg+xml",
	}
	for rel, want := range cases {
		if got, ok := ImageMIME(rel); !ok || got != want {
			t.Fatalf("ImageMIME(%q) = %q, %v", rel, got, ok)
		}
	}
	for _, rel := range []string{"a.html", "a.htm", "a.txt", "noext"} {
		if _, ok := ImageMIME(rel); ok {
			t.Fatalf("ImageMIME(%q) should fail", rel)
		}
	}
	if mime, kind, capBytes, ok := MediaMIME("doc.pdf"); !ok || mime != "application/pdf" || kind != "pdf" || capBytes != RawPDFCap {
		t.Fatalf("pdf = %q %q %d %v", mime, kind, capBytes, ok)
	}
	if mime, kind, capBytes, ok := MediaMIME("clip.MP4"); !ok || mime != "video/mp4" || kind != "video" || capBytes != RawMediaCap {
		t.Fatalf("mp4 = %q %q %d %v", mime, kind, capBytes, ok)
	}
	if _, _, _, ok := MediaMIME("a.html"); ok {
		t.Fatal("html must not be media")
	}
}

func TestContentDisposition(t *testing.T) {
	got, err := ContentDisposition("a.txt")
	if err != nil {
		t.Fatal(err)
	}
	want := `attachment; filename="a.txt"; filename*=UTF-8''a.txt`
	if got != want {
		t.Fatalf("got %q", got)
	}

	got, err = ContentDisposition("a:b@c=d (1) 'x'*.txt")
	if err != nil {
		t.Fatal(err)
	}
	want = `attachment; filename="a:b@c=d (1) 'x'*.txt"; filename*=UTF-8''a%3Ab%40c%3Dd%20%281%29%20%27x%27%2A.txt`
	if got != want {
		t.Fatalf("got %q want %q", got, want)
	}

	got, err = ContentDisposition("é.txt")
	if err != nil {
		t.Fatal(err)
	}
	want = `attachment; filename="_.txt"; filename*=UTF-8''%C3%A9.txt`
	if got != want {
		t.Fatalf("got %q want %q", got, want)
	}

	if _, err := ContentDisposition("a\tb"); err == nil {
		t.Fatal("control char must be rejected")
	}
	if _, err := ContentDisposition("a\x7fb"); err == nil {
		t.Fatal("DEL must be rejected")
	}
	got, err = ContentDisposition(`q"u\ote.txt`)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, `filename="q_u_ote.txt"`) {
		t.Fatalf("fallback = %q", got)
	}
}

func TestParseRange(t *testing.T) {
	okRange := func(start, end int64) *ByteRange { return &ByteRange{Start: start, End: end} }
	cases := []struct {
		name    string
		values  []string
		present bool
		size    int64
		want    *ByteRange
		ok      bool
	}{
		{"absent", nil, false, 100, nil, true},
		{"empty header", []string{""}, true, 100, nil, false},
		{"two values", []string{"bytes=0-1", "bytes=2-3"}, true, 100, nil, false},
		{"first byte", []string{"bytes=0-0"}, true, 100, okRange(0, 0), true},
		{"suffix", []string{"bytes=-5"}, true, 10, okRange(5, 9), true},
		{"suffix zero", []string{"bytes=-0"}, true, 10, nil, false},
		{"suffix oversized", []string{"bytes=-100"}, true, 10, okRange(0, 9), true},
		{"open ended", []string{"bytes=10-"}, true, 100, okRange(10, 99), true},
		{"clamped", []string{"bytes=0-9999"}, true, 10, okRange(0, 9), true},
		{"reversed", []string{"bytes=5-2"}, true, 100, nil, false},
		{"multi", []string{"bytes=0-1,3-4"}, true, 100, nil, false},
		{"no bytes prefix", []string{"items=0-1"}, true, 100, nil, false},
		{"empty file", []string{"bytes=0-"}, true, 0, nil, false},
		{"start at size", []string{"bytes=10-"}, true, 10, nil, false},
		{"whole", []string{"bytes=0-"}, true, 100, okRange(0, 99), true},
		{"padded", []string{" bytes=0-1 "}, true, 100, okRange(0, 1), true},
		{"plus sign", []string{"bytes=+1-2"}, true, 100, nil, false},
		{"huge suffix", []string{"bytes=-99999999999999999999"}, true, 10, okRange(0, 9), true},
	}
	for _, tc := range cases {
		got, ok := ParseRange(tc.values, tc.present, tc.size)
		if ok != tc.ok {
			t.Fatalf("%s: ok = %v, want %v", tc.name, ok, tc.ok)
		}
		if tc.want == nil {
			if got != nil {
				t.Fatalf("%s: got %+v, want nil", tc.name, got)
			}
			continue
		}
		if got == nil || *got != *tc.want {
			t.Fatalf("%s: got %+v, want %+v", tc.name, got, tc.want)
		}
	}
}

func TestOpenVerifiedRegularAt(t *testing.T) {
	base := t.TempDir()
	mustWrite(t, filepath.Join(base, "file.txt"), "abc")
	verified, err := OpenVerifiedRegularAt(base, "file.txt", 0)
	if err != nil {
		t.Fatal(err)
	}
	if verified.Size != 3 {
		t.Fatalf("size = %d", verified.Size)
	}
	if err := verified.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenVerifiedRegularAt(base, "file.txt", 2); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("err = %v", err)
	}
	if _, err := OpenVerifiedRegularAt(base, "missing.txt", 0); err == nil {
		t.Fatal("missing file must error")
	}
}
