package update

import (
	"errors"
	"testing"
)

const validDigest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

func TestParseChecksumValid(t *testing.T) {
	for _, raw := range []string{
		validDigest + "  jaxos-linux-amd64\n",
		"0000000000000000000000000000000000000000000000000000000000000000  checksums.txt\n" + validDigest + "  jaxos-linux-amd64\n",
		validDigest + "\tjaxos-linux-amd64\n",
		validDigest + " jaxos-linux-amd64\n",
		"\n" + validDigest + "  jaxos-linux-amd64\n\n",
	} {
		got, err := ParseChecksum([]byte(raw), "jaxos-linux-amd64")
		if err != nil {
			t.Fatalf("ParseChecksum(%q) error: %v", raw, err)
		}
		if got != validDigest {
			t.Fatalf("ParseChecksum(%q) = %q", raw, got)
		}
	}
}

func TestParseChecksumMissing(t *testing.T) {
	_, err := ParseChecksum([]byte(validDigest+"  jaxos-linux-arm64\n"), "jaxos-linux-amd64")
	if !errors.Is(err, ErrChecksumMissing) {
		t.Fatalf("err = %v, want ErrChecksumMissing", err)
	}
}

func TestParseChecksumInvalid(t *testing.T) {
	cases := []string{
		"0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF  jaxos-linux-amd64\n",
		"0123  jaxos-linux-amd64\n",
		"zz23456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  jaxos-linux-amd64\n",
		validDigest + "\n",
		validDigest + "  jaxos-linux-amd64 extra\n",
		"garbage line\n" + validDigest + "  jaxos-linux-amd64\n",
	}
	for _, raw := range cases {
		if _, err := ParseChecksum([]byte(raw), "jaxos-linux-amd64"); !errors.Is(err, ErrChecksumInvalid) {
			t.Fatalf("ParseChecksum(%q) err = %v, want ErrChecksumInvalid", raw, err)
		}
	}
}

func TestParseChecksumDuplicates(t *testing.T) {
	identical := validDigest + "  jaxos-linux-amd64\n" + validDigest + "  jaxos-linux-amd64\n"
	if _, err := ParseChecksum([]byte(identical), "jaxos-linux-amd64"); !errors.Is(err, ErrChecksumInvalid) {
		t.Fatalf("identical duplicate err = %v", err)
	}
	conflicting := validDigest + "  jaxos-linux-amd64\n" +
		"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff  jaxos-linux-amd64\n"
	if _, err := ParseChecksum([]byte(conflicting), "jaxos-linux-amd64"); !errors.Is(err, ErrChecksumInvalid) {
		t.Fatalf("conflicting duplicate err = %v", err)
	}
}
