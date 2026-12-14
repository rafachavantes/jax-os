package db

import (
	"context"
	"os"
	"path/filepath"
	"time"
)

// MetricsSample mirrors one row of the metrics table.
type MetricsSample struct {
	TS           string
	CPUPct       *float64
	MemUsedMB    *int64
	MemTotalMB   *int64
	SwapUsedMB   *int64
	DiskUsedGB   *float64
	DiskTotalGB  *float64
	Load1        *float64
	Load5        *float64
	Load15       *float64
	UptimeS      *int64
	ServicesJSON string
}

// aggregateCompletedHours replaces the legacy correlated subquery with a
// single-pass window aggregation. The ts predicate keeps the metrics_ts index
// usable; the NOT IN guard preserves "exactly once per completed hour".
const aggregateCompletedHours = `
INSERT OR REPLACE INTO metrics_hourly
  (hour, cpu_pct_avg, cpu_pct_max, mem_used_mb_avg, mem_used_mb_max, load5_max, disk_used_gb_last, samples)
SELECT hour, avg_cpu, max_cpu, CAST(avg_mem AS INTEGER), max_mem, max_load5, disk_used_gb, samples
FROM (
  SELECT substr(ts, 1, 13) AS hour,
         avg(cpu_pct) OVER (PARTITION BY substr(ts, 1, 13)) AS avg_cpu,
         max(cpu_pct) OVER (PARTITION BY substr(ts, 1, 13)) AS max_cpu,
         avg(mem_used_mb) OVER (PARTITION BY substr(ts, 1, 13)) AS avg_mem,
         max(mem_used_mb) OVER (PARTITION BY substr(ts, 1, 13)) AS max_mem,
         max(load5) OVER (PARTITION BY substr(ts, 1, 13)) AS max_load5,
         count(*) OVER (PARTITION BY substr(ts, 1, 13)) AS samples,
         disk_used_gb,
         ROW_NUMBER() OVER (PARTITION BY substr(ts, 1, 13) ORDER BY ts DESC, id DESC) AS rn
  FROM metrics
  WHERE ts < ?
    AND substr(ts, 1, 13) NOT IN (SELECT hour FROM metrics_hourly)
)
WHERE rn = 1`

// RecordMetricsSample inserts one raw sample, aggregates completed hours, and
// prunes the 7d raw / 90d hourly windows in a single transaction.
func RecordMetricsSample(ctx context.Context, writer *DbWriter, sample MetricsSample, now time.Time) error {
	curHour := now.UTC().Format("2006-01-02T15")
	rawCutoff := now.UTC().Add(-7 * 24 * time.Hour).Format("2006-01-02T15:04:05.000Z")
	hourlyCutoff := now.UTC().Add(-90 * 24 * time.Hour).Format("2006-01-02T15")
	return writer.WriteTx(ctx, func(tx *Tx) error {
		if _, err := tx.ExecContext(ctx,
			`INSERT INTO metrics (ts, cpu_pct, mem_used_mb, mem_total_mb, swap_used_mb,
			                      disk_used_gb, disk_total_gb, load1, load5, load15, uptime_s, services)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			sample.TS, sample.CPUPct, sample.MemUsedMB, sample.MemTotalMB, sample.SwapUsedMB,
			sample.DiskUsedGB, sample.DiskTotalGB, sample.Load1, sample.Load5, sample.Load15,
			sample.UptimeS, sample.ServicesJSON); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, aggregateCompletedHours, curHour); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, "DELETE FROM metrics WHERE ts < ?", rawCutoff); err != nil {
			return err
		}
		_, err := tx.ExecContext(ctx, "DELETE FROM metrics_hourly WHERE hour < ?", hourlyCutoff)
		return err
	})
}

// BackupDatabaseDaily keeps `<dbPath>.bak` no older than 24h. The backup is
// built in a private staging directory and atomically renamed into place, so a
// failure never exposes a partial file.
func BackupDatabaseDaily(ctx context.Context, writer *DbWriter, dbPath string, now time.Time) error {
	bakPath := dbPath + ".bak"
	if info, err := os.Stat(bakPath); err == nil && now.Sub(info.ModTime()) < 24*time.Hour {
		return nil
	}
	tmpDir, err := os.MkdirTemp(filepath.Dir(dbPath), ".jaxos-bak-*")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(tmpDir) }()
	if err := os.Chmod(tmpDir, 0o700); err != nil {
		return err
	}
	tmpFile := filepath.Join(tmpDir, "jaxos.db.bak")

	writer.mu.Lock()
	vacuumErr := func() error {
		defer writer.mu.Unlock()
		if writer.TraceWrite != nil {
			writer.TraceWrite(ctx, "backup-locked")
		}
		conn, err := writer.db.Conn(ctx)
		if err != nil {
			return err
		}
		defer func() { _ = conn.Close() }()
		_, err = conn.ExecContext(ctx, "VACUUM INTO ?", tmpFile)
		return err
	}()
	if vacuumErr != nil {
		return vacuumErr
	}
	if err := os.Chmod(tmpFile, 0o600); err != nil {
		return err
	}
	return os.Rename(tmpFile, bakPath)
}
