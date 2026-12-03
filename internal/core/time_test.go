package core

import (
	"testing"
	"time"
)

func TestFormatTS(t *testing.T) {
	ts := time.Date(2026, 12, 3, 10, 0, 5, 123456789, time.UTC)
	if got := FormatTS(ts); got != "2026-12-03T10:00:05.123Z" {
		t.Fatalf("FormatTS = %q", got)
	}
	offset := time.FixedZone("BRT", -3*60*60)
	got := FormatTS(time.Date(2026, 12, 3, 7, 0, 5, 0, offset))
	if got != "2026-12-03T10:00:05.000Z" {
		t.Fatalf("FormatTS offset = %q", got)
	}
}
