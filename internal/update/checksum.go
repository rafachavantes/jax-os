package update

import (
	"errors"
	"regexp"
	"strings"
)

var (
	// ErrChecksumMissing means checksums.txt has no entry for the asset.
	ErrChecksumMissing = errors.New("checksum-missing")
	// ErrChecksumInvalid means a checksums.txt line is malformed or the target
	// filename is duplicated (even with an identical digest).
	ErrChecksumInvalid = errors.New("checksum-invalid")
)

var sha256HexRe = regexp.MustCompile(`^[0-9a-f]{64}$`)

// ParseChecksum returns the single lowercase SHA-256 digest for asset.
func ParseChecksum(raw []byte, asset string) (string, error) {
	digest := ""
	found := 0
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimRight(line, "\r")
		if strings.TrimSpace(line) == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) != 2 || !sha256HexRe.MatchString(fields[0]) {
			return "", ErrChecksumInvalid
		}
		if fields[1] != asset {
			continue
		}
		found++
		if found > 1 {
			return "", ErrChecksumInvalid
		}
		digest = fields[0]
	}
	if found == 0 {
		return "", ErrChecksumMissing
	}
	return digest, nil
}
