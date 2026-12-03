package core

import "time"

// FormatTS renders UTC RFC3339 with millisecond precision, matching JS
// Date.prototype.toISOString().
func FormatTS(t time.Time) string {
	return t.UTC().Format("2006-01-02T15:04:05.000Z")
}
