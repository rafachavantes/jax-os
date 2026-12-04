package hook

import (
	"bytes"
	"sort"
	"testing"
	"time"
)

// The hook handler itself must stay inside the 5 ms fast-path budget. Process
// startup of the full jaxos binary (which also links the Wave 2 HTTP server)
// is measured separately in cmd/jaxos.
func TestFastPathHandlerLatency(t *testing.T) {
	env := envMap{"JAXFLOW_ONESHOT": "1"}
	opts := Options{
		LookupEnv: env.lookup,
		Home:      t.TempDir(),
		Stdin:     bytes.NewReader(nil),
		Stdout:    &bytes.Buffer{},
		Stderr:    &bytes.Buffer{},
	}
	measured := make([]time.Duration, 0, 1000)
	for i := 0; i < 1000; i++ {
		start := time.Now()
		if code := Run([]string{"claude-pretool"}, opts); code != 0 {
			t.Fatalf("exit = %d", code)
		}
		measured = append(measured, time.Since(start))
	}
	sort.Slice(measured, func(i, j int) bool { return measured[i] < measured[j] })
	if median := measured[len(measured)/2]; median >= 5*time.Millisecond {
		t.Fatalf("median = %v, want < 5ms", median)
	}
}
