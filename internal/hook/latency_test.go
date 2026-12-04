package hook

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"testing"
	"time"
)

// The hook handler itself must stay inside the 5 ms fast-path budget on every
// fast-exit scenario. Process startup of the single jaxos binary (which also
// links the Wave 2 HTTP server and SQLite driver) is measured separately in
// cmd/jaxos.
func TestFastPathHandlerLatency(t *testing.T) {
	home := t.TempDir()
	now := time.Unix(1700000000, 0)
	throttleDir := filepath.Join(home, "hook-throttle")
	if err := os.MkdirAll(throttleDir, 0o755); err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(throttleDir, "_2-"+strconv.FormatInt(now.Unix()/10, 10))
	if err := os.WriteFile(marker, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	noRun := func(context.Context, []string, string) (Result, error) {
		t.Fatal("fast path must not spawn subprocesses")
		return Result{}, nil
	}
	noPost := func(string, map[string]any) (map[string]any, error) {
		t.Fatal("fast path must not post HTTP")
		return nil, nil
	}
	tmuxEnv := envMap{"TMUX": "/tmp/tmux", "TMUX_PANE": "%2"}
	cases := []struct {
		name  string
		env   envMap
		stdin []byte
		args  []string
	}{
		{
			name: "oneshot",
			env:  envMap{"JAXFLOW_ONESHOT": "1"},
			args: []string{"claude-pretool"},
		},
		{
			name:  "non-matching pretool",
			env:   tmuxEnv,
			stdin: []byte(`{"tool_name":"Bash"}`),
			args:  []string{"claude-pretool"},
		},
		{
			name:  "throttled toolused",
			env:   tmuxEnv,
			stdin: []byte(`{"tool_name":"Bash"}`),
			args:  []string{"claude-toolused"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reader := bytes.NewReader(tc.stdin)
			opts := Options{
				LookupEnv: tc.env.lookup,
				Run:       noRun,
				Post:      noPost,
				Now:       func() time.Time { return now },
				Home:      home,
				Stdin:     reader,
				Stdout:    io.Discard,
				Stderr:    io.Discard,
			}
			measured := make([]time.Duration, 0, 1000)
			for i := 0; i < 1000; i++ {
				reader.Reset(tc.stdin)
				start := time.Now()
				if code := Run(tc.args, opts); code != 0 {
					t.Fatalf("exit = %d", code)
				}
				measured = append(measured, time.Since(start))
			}
			sort.Slice(measured, func(i, j int) bool { return measured[i] < measured[j] })
			median := measured[len(measured)/2]
			t.Logf("in-process handler median = %v", median)
			if median >= 5*time.Millisecond {
				t.Fatalf("median = %v, want < 5ms", median)
			}
		})
	}
}
