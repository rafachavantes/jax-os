package db

import (
	"context"
	"database/sql"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func f64(v float64) *float64 { return &v }
func i64(v int64) *int64     { return &v }

func metricsSample(ts string, disk float64) MetricsSample {
	return MetricsSample{
		TS: ts, CPUPct: f64(10), MemUsedMB: i64(1000), MemTotalMB: i64(2000),
		SwapUsedMB: i64(0), DiskUsedGB: f64(disk), DiskTotalGB: f64(100),
		Load1: f64(0.1), Load5: f64(0.2), Load15: f64(0.3), UptimeS: i64(100),
		ServicesJSON: `{"units":{},"containers":[]}`,
	}
}

func countMetricsRows(t *testing.T, h *DbHandle, query string, args ...any) int {
	t.Helper()
	var count int
	if err := h.Reader().query(context.Background(), func(conn *sql.Conn) error {
		return conn.QueryRowContext(context.Background(), query, args...).Scan(&count)
	}); err != nil {
		t.Fatal(err)
	}
	return count
}

func TestRecordMetricsSampleAggregatesCompletedHours(t *testing.T) {
	ctx := context.Background()
	h, err := OpenInMemory(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()

	steps := []struct {
		now  time.Time
		disk float64
	}{
		{time.Date(2026, 12, 3, 9, 5, 0, 0, time.UTC), 10.5},
		{time.Date(2026, 12, 3, 9, 55, 0, 0, time.UTC), 11.5},
		{time.Date(2026, 12, 3, 10, 10, 0, 0, time.UTC), 12.5},
		{time.Date(2026, 12, 3, 11, 0, 0, 0, time.UTC), 13.5},
	}
	for _, step := range steps {
		sample := metricsSample(FormatTS(step.now), step.disk)
		if err := RecordMetricsSample(ctx, h.Writer(), sample, step.now); err != nil {
			t.Fatal(err)
		}
	}

	type hourly struct {
		hour     string
		samples  int
		diskLast float64
	}
	rows := []hourly{}
	if err := h.Reader().query(ctx, func(conn *sql.Conn) error {
		result, err := conn.QueryContext(ctx,
			"SELECT hour, samples, disk_used_gb_last FROM metrics_hourly ORDER BY hour")
		if err != nil {
			return err
		}
		defer func() { _ = result.Close() }()
		for result.Next() {
			var row hourly
			if err := result.Scan(&row.hour, &row.samples, &row.diskLast); err != nil {
				return err
			}
			rows = append(rows, row)
		}
		return result.Err()
	}); err != nil {
		t.Fatal(err)
	}
	if len(rows) != 2 {
		t.Fatalf("hourly rows = %+v", rows)
	}
	if rows[0].hour != "2026-12-03T09" || rows[0].samples != 2 || rows[0].diskLast != 11.5 {
		t.Fatalf("hour 09 = %+v", rows[0])
	}
	if rows[1].hour != "2026-12-03T10" || rows[1].samples != 1 || rows[1].diskLast != 12.5 {
		t.Fatalf("hour 10 = %+v", rows[1])
	}
	if current := countMetricsRows(t, h, "SELECT count(*) FROM metrics_hourly WHERE hour = '2026-12-03T11'"); current != 0 {
		t.Fatalf("current hour aggregated: %d", current)
	}

	late := metricsSample("2026-12-03T09:30:00.000Z", 99)
	if err := RecordMetricsSample(ctx, h.Writer(), late, time.Date(2026, 12, 3, 11, 5, 0, 0, time.UTC)); err != nil {
		t.Fatal(err)
	}
	if got := countMetricsRows(t, h, "SELECT samples FROM metrics_hourly WHERE hour = '2026-12-03T09'"); got != 2 {
		t.Fatalf("already-aggregated hour recomputed: samples=%d", got)
	}
	var diskLast float64
	if err := h.Reader().query(ctx, func(conn *sql.Conn) error {
		return conn.QueryRowContext(ctx,
			"SELECT disk_used_gb_last FROM metrics_hourly WHERE hour = '2026-12-03T09'").Scan(&diskLast)
	}); err != nil {
		t.Fatal(err)
	}
	if diskLast != 11.5 {
		t.Fatalf("already-aggregated disk last = %v", diskLast)
	}
}

func TestRecordMetricsSamplePrunesWindow(t *testing.T) {
	ctx := context.Background()
	h, err := OpenInMemory(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()

	now := time.Date(2026, 12, 3, 11, 0, 0, 0, time.UTC)
	oldRaw := FormatTS(now.Add(-7*24*time.Hour - time.Minute))
	freshRaw := FormatTS(now.Add(-7*24*time.Hour + time.Minute))
	oldHour := now.Add(-90 * 24 * time.Hour).Add(-time.Hour).UTC().Format("2006-01-02T15")
	freshHour := now.Add(-90 * 24 * time.Hour).Add(time.Hour).UTC().Format("2006-01-02T15")
	if err := h.Writer().WriteTx(ctx, func(tx *Tx) error {
		if _, err := tx.ExecContext(ctx,
			`INSERT INTO metrics (ts, services) VALUES (?, '{}'), (?, '{}')`, oldRaw, freshRaw); err != nil {
			return err
		}
		_, err := tx.ExecContext(ctx,
			`INSERT INTO metrics_hourly (hour, samples) VALUES (?, 1), (?, 1)`, oldHour, freshHour)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if err := RecordMetricsSample(ctx, h.Writer(), metricsSample(FormatTS(now), 1), now); err != nil {
		t.Fatal(err)
	}
	if got := countMetricsRows(t, h, "SELECT count(*) FROM metrics WHERE ts = ?", oldRaw); got != 0 {
		t.Fatalf("old raw row kept: %d", got)
	}
	if got := countMetricsRows(t, h, "SELECT count(*) FROM metrics WHERE ts = ?", freshRaw); got != 1 {
		t.Fatalf("fresh raw row pruned: %d", got)
	}
	if got := countMetricsRows(t, h, "SELECT count(*) FROM metrics_hourly WHERE hour = ?", oldHour); got != 0 {
		t.Fatalf("old hourly row kept: %d", got)
	}
	if got := countMetricsRows(t, h, "SELECT count(*) FROM metrics_hourly WHERE hour = ?", freshHour); got != 1 {
		t.Fatalf("fresh hourly row pruned: %d", got)
	}
}

func backupCount(t *testing.T, path string) int {
	t.Helper()
	conn, err := sql.Open("sqlite", "file:"+path+"?mode=ro")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = conn.Close() }()
	var count int
	if err := conn.QueryRow("SELECT count(*) FROM metrics").Scan(&count); err != nil {
		t.Fatalf("backup is not a readable database: %v", err)
	}
	return count
}

func TestBackupDatabaseDaily(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	home := filepath.Join(root, "custom-home")
	if err := os.MkdirAll(home, 0o700); err != nil {
		t.Fatal(err)
	}
	dbPath := filepath.Join(home, "jaxos.db")
	h, err := OpenFile(ctx, dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = h.Close() }()
	now := time.Now().UTC()
	if err := RecordMetricsSample(ctx, h.Writer(), metricsSample(FormatTS(now), 1), now); err != nil {
		t.Fatal(err)
	}
	if err := BackupDatabaseDaily(ctx, h.Writer(), dbPath, now); err != nil {
		t.Fatal(err)
	}
	bakPath := dbPath + ".bak"
	info, err := os.Stat(bakPath)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("backup mode = %o", info.Mode().Perm())
	}
	if count := backupCount(t, bakPath); count != 1 {
		t.Fatalf("backup rows = %d", count)
	}
	if matches, _ := filepath.Glob(filepath.Join(home, ".jaxos-bak-*")); len(matches) != 0 {
		t.Fatalf("staging dirs left behind: %v", matches)
	}

	firstMod := info.ModTime()
	if err := BackupDatabaseDaily(ctx, h.Writer(), dbPath, now.Add(time.Hour)); err != nil {
		t.Fatal(err)
	}
	again, err := os.Stat(bakPath)
	if err != nil {
		t.Fatal(err)
	}
	if !again.ModTime().Equal(firstMod) {
		t.Fatal("24h skip rewrote the backup")
	}

	if err := RecordMetricsSample(ctx, h.Writer(), metricsSample(FormatTS(now.Add(2*time.Minute)), 2), now.Add(2*time.Minute)); err != nil {
		t.Fatal(err)
	}
	old := now.Add(-25 * time.Hour)
	if err := os.Chtimes(bakPath, old, old); err != nil {
		t.Fatal(err)
	}
	if err := BackupDatabaseDaily(ctx, h.Writer(), dbPath, now.Add(3*time.Minute)); err != nil {
		t.Fatal(err)
	}
	if count := backupCount(t, bakPath); count != 2 {
		t.Fatalf("overdue backup rows = %d", count)
	}

	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if err := BackupDatabaseDaily(canceled, h.Writer(), dbPath, now.Add(48*time.Hour)); err == nil {
		t.Fatal("expected a backup failure on a cancelled context")
	}
	if matches, _ := filepath.Glob(filepath.Join(home, ".jaxos-bak-*")); len(matches) != 0 {
		t.Fatalf("failed backup left staging dirs: %v", matches)
	}
}
