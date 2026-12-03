package db

import (
	"testing"
	"time"
)

func insertMetric(t *testing.T, h *DbHandle, ts string, cpu float64, mem int64, disk, load5 float64, services string) {
	t.Helper()
	err := h.Writer().WriteTx(testCtx(), func(tx *Tx) error {
		_, err := tx.ExecContext(testCtx(),
			`INSERT INTO metrics (ts, cpu_pct, mem_used_mb, mem_total_mb, swap_used_mb, disk_used_gb,
			                      disk_total_gb, load1, load5, load15, uptime_s, services)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			ts, cpu, mem, 16000, 0, disk, 100.0, 0.1, load5, 0.2, 1000, services)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestQueryMetricsEmpty(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	got, err := QueryMetrics(testCtx(), h.Reader(), Range24h, now, 8, "host")
	if err != nil {
		t.Fatal(err)
	}
	if got.Latest != nil || got.Services != nil || got.CollectedAgoS != nil || got.SeriesMax != nil {
		t.Fatalf("empty payload = %+v", got)
	}
	if got.Series == nil || got.Spark == nil || len(got.Series) != 0 || len(got.Spark) != 0 {
		t.Fatalf("series/spark must be non-nil empty: %+v", got)
	}
	if got.Cores != 8 || got.Hostname != "host" {
		t.Fatalf("host fields = %+v", got)
	}
}

func TestQueryMetricsRanges(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	insertMetric(t, h, "2026-12-03T11:30:00.000Z", 10, 100, 5, 0.5, `{"units":{"a":"active"},"containers":[]}`)
	insertMetric(t, h, "2026-12-03T10:00:00.000Z", 20, 200, 6, 0.6, `{"units":{},"containers":[]}`)
	insertMetric(t, h, "2026-12-03T09:00:00.000Z", 30, 300, 7, 0.7, `{"units":{},"containers":[]}`)
	insertMetric(t, h, "2026-12-01T12:00:00.000Z", 40, 400, 8, 0.8, `{"units":{},"containers":[]}`)

	got, err := QueryMetrics(testCtx(), h.Reader(), Range1h, now, 4, "host")
	if err != nil {
		t.Fatal(err)
	}
	if got.SeriesMax != nil {
		t.Fatalf("seriesMax = %+v", got.SeriesMax)
	}
	if len(got.Series) != 1 || got.Series[0].Ts != "2026-12-03T11:30:00.000Z" {
		t.Fatalf("1h series = %+v", got.Series)
	}
	if len(got.Spark) != 3 {
		t.Fatalf("24h spark = %+v", got.Spark)
	}
	if got.CollectedAgoS == nil || *got.CollectedAgoS != 1800 {
		t.Fatalf("collectedAgoS = %+v", got.CollectedAgoS)
	}
	if got.Latest == nil || got.Latest.MemTotalMb == nil || *got.Latest.MemTotalMb != 16000 {
		t.Fatalf("latest = %+v", got.Latest)
	}
	if got.Services == nil || got.Services.Units["a"] != "active" {
		t.Fatalf("services = %+v", got.Services)
	}

	got, err = QueryMetrics(testCtx(), h.Reader(), Range7d, now, 4, "host")
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Series) != 4 {
		t.Fatalf("7d series = %+v", got.Series)
	}
}

func TestQueryMetrics90d(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	insertMetric(t, h, "2026-12-03T11:30:00.000Z", 10, 100, 5, 0.5, `{"units":{},"containers":[]}`)
	execWrite(t, h.Writer(),
		"INSERT INTO metrics_hourly (hour, cpu_pct_avg, cpu_pct_max, mem_used_mb_avg, mem_used_mb_max, load5_max, disk_used_gb_last, samples) VALUES ('2026-12-01T10', 10.5, 20.5, 100, 200, 1.5, 5.5, 60)",
		"INSERT INTO metrics_hourly (hour, cpu_pct_avg, cpu_pct_max, mem_used_mb_avg, mem_used_mb_max, load5_max, disk_used_gb_last, samples) VALUES ('2026-12-01T11', 11.5, 21.5, 101, 201, 1.6, 5.6, 60)")

	got, err := QueryMetrics(testCtx(), h.Reader(), Range90d, now, 4, "host")
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Series) != 2 || len(got.SeriesMax) != 2 {
		t.Fatalf("90d series len = %d/%d", len(got.Series), len(got.SeriesMax))
	}
	if got.Series[0].Ts != "2026-12-01T10:00:00.000Z" || *got.Series[0].CpuPct != 10.5 || *got.Series[0].DiskUsedGb != 5.5 {
		t.Fatalf("avg series = %+v", got.Series[0])
	}
	if *got.SeriesMax[0].CpuPct != 20.5 || *got.SeriesMax[0].Load5 != 1.5 || got.SeriesMax[0].DiskUsedGb != nil {
		t.Fatalf("max series = %+v", got.SeriesMax[0])
	}
}

func TestQueryMetricsClampsNegativeAgo(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	insertMetric(t, h, "2026-12-03T13:00:00.000Z", 1, 1, 1, 0.1, `{"units":{},"containers":[]}`)
	got, err := QueryMetrics(testCtx(), h.Reader(), Range24h, now, 1, "h")
	if err != nil {
		t.Fatal(err)
	}
	if got.CollectedAgoS == nil || *got.CollectedAgoS != 0 {
		t.Fatalf("collectedAgoS = %+v", got.CollectedAgoS)
	}
}

func TestQueryMetricsCorruptServices(t *testing.T) {
	h := openMemory(t)
	now := time.Date(2026, 12, 3, 12, 0, 0, 0, time.UTC)
	insertMetric(t, h, "2026-12-03T11:30:00.000Z", 1, 1, 1, 0.1, "not-json")
	got, err := QueryMetrics(testCtx(), h.Reader(), Range24h, now, 1, "h")
	if err != nil {
		t.Fatal(err)
	}
	if got.Services != nil {
		t.Fatalf("services = %+v", got.Services)
	}
}

func TestThin(t *testing.T) {
	rows := make([]int, 1200)
	for i := range rows {
		rows[i] = i
	}
	out := Thin(rows, 500)
	if len(out) > 500 {
		t.Fatalf("len = %d", len(out))
	}
	if out[0] != 0 || out[len(out)-1] != 1199 {
		t.Fatalf("endpoints = %d..%d", out[0], out[len(out)-1])
	}
	rows1000 := make([]int, 1000)
	for i := range rows1000 {
		rows1000[i] = i
	}
	out1000 := Thin(rows1000, 500)
	if len(out1000) > 500 {
		t.Fatalf("1000-row len = %d, want <= 500", len(out1000))
	}
	if out1000[0] != 0 || out1000[len(out1000)-1] != 999 {
		t.Fatalf("1000-row endpoints = %d..%d", out1000[0], out1000[len(out1000)-1])
	}
	small := []int{1, 2, 3}
	if got := Thin(small, 500); len(got) != 3 {
		t.Fatalf("small = %v", got)
	}
}
