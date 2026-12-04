package workers

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

type fakeRunner struct {
	calls  []string
	output map[string]host.CommandResult
}

func (f *fakeRunner) Run(_ context.Context, cmd host.Command) (host.CommandResult, error) {
	f.calls = append(f.calls, cmd.Name+" "+cmd.Args[0])
	if result, ok := f.output[cmd.Name+" "+cmd.Args[0]]; ok {
		return result, nil
	}
	if cmd.Name == "docker" {
		return host.CommandResult{Stdout: "alpha\trunning\nbeta\texited\n"}, nil
	}
	return host.CommandResult{ExitCode: 1}, nil
}

func TestParseProcStatCPU(t *testing.T) {
	a, ok := parseProcStat("cpu  100 0 100 800 0 0 0 0\ncpu0 1 2 3 4\n")
	if !ok || a.total != 1000 || a.idle != 800 {
		t.Fatalf("stat = %+v ok=%v", a, ok)
	}
	b := procStat{total: 1200, idle: 900}
	pct := cpuPctFrom(a, b)
	if pct == nil || math.Abs(*pct-50) > 1e-9 {
		t.Fatalf("cpu pct = %v", pct)
	}
	if cpuPctFrom(b, b) != nil {
		t.Fatal("dt <= 0 must yield nil")
	}
}

func TestParseMeminfoFloorDivision(t *testing.T) {
	mem, ok := parseMeminfo("MemTotal:       2047 kB\nMemAvailable:   1023 kB\nSwapTotal:      1023 kB\nSwapFree:       1023 kB\n")
	if !ok {
		t.Fatal("meminfo did not parse")
	}
	if *mem.TotalMB != 1 || *mem.UsedMB != 1 || *mem.SwapUsedMB != 0 {
		t.Fatalf("mem = %+v", mem)
	}
}

func TestRoundDecimalGB(t *testing.T) {
	if got := roundDecimalGB(12_345_678_901); got != 12.35 {
		t.Fatalf("gb = %v", got)
	}
	if got := roundDecimalGB(0); got != 0 {
		t.Fatalf("gb = %v", got)
	}
}

func metricsTestWorker(t *testing.T, probes MetricsProbes, now func() time.Time) (WorkerSpec, *db.DbHandle, string) {
	t.Helper()
	root := t.TempDir()
	dbPath := filepath.Join(root, "jaxos.db")
	h, err := db.OpenFile(context.Background(), dbPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = h.Close() })
	spec := MetricsWorker(MetricsWorkerOptions{
		DB: h, DBPath: dbPath, JaxosHome: root, UserHome: root, Probes: probes, Now: now,
	})
	return spec, h, dbPath
}

func TestMetricsWorkerWritesSampleWhenProbesFail(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	probes := MetricsProbes{
		CPU:    func(context.Context) (*float64, error) { return nil, errors.New("cpu down") },
		Memory: func(context.Context) (MemorySample, error) { return memorySample(2048, 1024, 0), nil },
		Disk:   func(context.Context) (DiskSample, error) { return DiskSample{}, errors.New("disk down") },
		Load:   func(context.Context) (LoadSample, error) { return LoadSample{Load1: ptrF(0.5)}, nil },
		Uptime: func(context.Context) (*int64, error) { return nil, errors.New("uptime down") },
		Services: func(context.Context, core.MonitoredUnits) (string, error) {
			return "", errors.New("services down")
		},
	}
	spec, h, _ := metricsTestWorker(t, probes, func() time.Time { return now })
	if err := spec.Run(context.Background()); err != nil {
		t.Fatal(err)
	}
	payload, err := db.QueryMetrics(context.Background(), h.Reader(), db.Range24h, now, 1, "host")
	if err != nil {
		t.Fatal(err)
	}
	if payload.Latest == nil {
		t.Fatal("sample not written")
	}
	if payload.Latest.CpuPct != nil || payload.Latest.DiskUsedGb != nil || payload.Latest.UptimeS != nil {
		t.Fatalf("failed probes kept values: %+v", payload.Latest)
	}
	if payload.Latest.MemUsedMb == nil || *payload.Latest.MemUsedMb != 1024 {
		t.Fatalf("mem = %+v", payload.Latest.MemUsedMb)
	}
	if payload.Latest.Load1 == nil || *payload.Latest.Load1 != 0.5 {
		t.Fatalf("load = %+v", payload.Latest.Load1)
	}
}

func TestDefaultProbesServicesSerialization(t *testing.T) {
	runner := &fakeRunner{output: map[string]host.CommandResult{
		"systemctl --user":    {Stdout: "active\n"},
		"systemctl is-active": {Stdout: "inactive\n"},
	}}
	probes := DefaultMetricsProbes(runner)
	raw, err := probes.Services(context.Background(), core.MonitoredUnits{User: []string{"svc-user"}, System: []string{"svc-system"}})
	if err != nil {
		t.Fatal(err)
	}
	var decoded struct {
		Units      map[string]string `json:"units"`
		Containers []struct {
			Name  string `json:"name"`
			State string `json:"state"`
		} `json:"containers"`
	}
	if err := json.Unmarshal([]byte(raw), &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded.Units["svc-user"] != "active" || decoded.Units["svc-system"] != "inactive" {
		t.Fatalf("units = %+v", decoded.Units)
	}
	if len(decoded.Containers) != 2 || decoded.Containers[0].Name != "alpha" || decoded.Containers[0].State != "running" {
		t.Fatalf("containers = %+v", decoded.Containers)
	}
}

func TestMetricsWorkerEndToEndUnderCustomHome(t *testing.T) {
	first := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	second := first.Add(time.Hour + time.Minute)
	current := first
	probes := MetricsProbes{
		CPU:    func(context.Context) (*float64, error) { return ptrF(12.5), nil },
		Memory: func(context.Context) (MemorySample, error) { return memorySample(4096, 2048, 16), nil },
		Disk: func(context.Context) (DiskSample, error) {
			return DiskSample{UsedGB: ptrF(42.5), TotalGB: ptrF(100)}, nil
		},
		Load: func(context.Context) (LoadSample, error) {
			return LoadSample{Load1: ptrF(0.1), Load5: ptrF(0.2), Load15: ptrF(0.3)}, nil
		},
		Uptime: func(context.Context) (*int64, error) { return ptrI(5000), nil },
		Services: func(context.Context, core.MonitoredUnits) (string, error) {
			return `{"units":{"a":"active"},"containers":[]}`, nil
		},
	}
	spec, h, dbPath := metricsTestWorker(t, probes, func() time.Time { return current })
	if err := spec.Run(context.Background()); err != nil {
		t.Fatal(err)
	}
	current = second
	if err := spec.Run(context.Background()); err != nil {
		t.Fatal(err)
	}
	raw := queryInt(t, h, "SELECT count(*) FROM metrics")
	hourly := queryInt(t, h, "SELECT count(*) FROM metrics_hourly WHERE hour = '2026-12-03T10'")
	if raw != 2 || hourly != 1 {
		t.Fatalf("raw=%d hourly=%d", raw, hourly)
	}
	if _, err := os.Stat(dbPath + ".bak"); err != nil {
		t.Fatalf("daily backup missing: %v", err)
	}
}

func queryInt(t *testing.T, h *db.DbHandle, query string) int {
	t.Helper()
	var value int
	if err := h.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		return tx.QueryRowContext(context.Background(), query).Scan(&value)
	}); err != nil {
		t.Fatal(err)
	}
	return value
}

func ptrF(v float64) *float64 { return &v }
func ptrI(v int64) *int64     { return &v }

func memorySample(total, used, swap int64) MemorySample {
	return MemorySample{TotalMB: ptrI(total), UsedMB: ptrI(used), SwapUsedMB: ptrI(swap)}
}
