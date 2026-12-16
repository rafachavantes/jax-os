package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"time"
)

type HealthRange string

const (
	Range1h  HealthRange = "1h"
	Range24h HealthRange = "24h"
	Range7d  HealthRange = "7d"
	Range90d HealthRange = "90d"
)

var rangeMillis = map[HealthRange]int64{
	Range1h:  3_600_000,
	Range24h: 86_400_000,
	Range7d:  7 * 86_400_000,
	Range90d: 90 * 86_400_000,
}

type MetricPoint struct {
	Ts         string   `json:"ts"`
	CpuPct     *float64 `json:"cpuPct"`
	MemUsedMb  *int64   `json:"memUsedMb"`
	DiskUsedGb *float64 `json:"diskUsedGb"`
	Load5      *float64 `json:"load5"`
}

type HealthLatest struct {
	Ts          string   `json:"ts"`
	CpuPct      *float64 `json:"cpuPct"`
	MemUsedMb   *int64   `json:"memUsedMb"`
	MemTotalMb  *int64   `json:"memTotalMb"`
	SwapUsedMb  *int64   `json:"swapUsedMb"`
	DiskUsedGb  *float64 `json:"diskUsedGb"`
	DiskTotalGb *float64 `json:"diskTotalGb"`
	Load1       *float64 `json:"load1"`
	Load5       *float64 `json:"load5"`
	Load15      *float64 `json:"load15"`
	UptimeS     *int64   `json:"uptimeS"`
}

type ContainerStatus struct {
	Name  string `json:"name"`
	State string `json:"state"`
}

type ServiceStatus struct {
	Units      map[string]string `json:"units"`
	Containers []ContainerStatus `json:"containers"`
}

type HealthPayload struct {
	Latest        *HealthLatest  `json:"latest"`
	Series        []MetricPoint  `json:"series"`
	SeriesMax     []MetricPoint  `json:"seriesMax"`
	Spark         []MetricPoint  `json:"spark"`
	Services      *ServiceStatus `json:"services"`
	CollectedAgoS *int64         `json:"collectedAgoS"`
	Cores         int            `json:"cores"`
	Hostname      string         `json:"hostname"`
}

// Thin keeps every Nth point and always retains the newest point.
func Thin[T any](rows []T, capacity int) []T {
	if capacity <= 0 || len(rows) <= capacity {
		return rows
	}
	step := (len(rows) + capacity - 1) / capacity
	out := make([]T, 0, capacity)
	for i := 0; i < len(rows); i += step {
		out = append(out, rows[i])
	}
	lastIndex := len(rows) - 1
	lastEmitted := lastIndex - lastIndex%step
	if lastEmitted != lastIndex {
		if len(out) >= capacity {
			out[len(out)-1] = rows[lastIndex]
		} else {
			out = append(out, rows[lastIndex])
		}
	}
	return out
}

func rawPoints(ctx context.Context, conn *sql.Conn, sinceIso string) ([]MetricPoint, error) {
	rows, err := conn.QueryContext(ctx,
		"SELECT ts, cpu_pct, mem_used_mb, disk_used_gb, load5 FROM metrics WHERE ts >= ? ORDER BY ts ASC", sinceIso)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	out := make([]MetricPoint, 0)
	for rows.Next() {
		var p MetricPoint
		if err := rows.Scan(&p.Ts, &p.CpuPct, &p.MemUsedMb, &p.DiskUsedGb, &p.Load5); err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

func queryLatestMetric(ctx context.Context, conn *sql.Conn) (*HealthLatest, error) {
	var latest HealthLatest
	err := conn.QueryRowContext(ctx,
		`SELECT ts, cpu_pct, mem_used_mb, mem_total_mb, swap_used_mb, disk_used_gb, disk_total_gb,
		        load1, load5, load15, uptime_s FROM metrics ORDER BY ts DESC, id DESC LIMIT 1`).
		Scan(&latest.Ts, &latest.CpuPct, &latest.MemUsedMb, &latest.MemTotalMb, &latest.SwapUsedMb,
			&latest.DiskUsedGb, &latest.DiskTotalGb, &latest.Load1, &latest.Load5, &latest.Load15, &latest.UptimeS)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &latest, nil
}

// QueryLatestMetric returns only the newest metrics row, or nil when the table
// is empty, without reading series, spark or services.
func QueryLatestMetric(ctx context.Context, reader *DbReader) (*HealthLatest, error) {
	var latest *HealthLatest
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var err error
		latest, err = queryLatestMetric(ctx, conn)
		return err
	})
	if err != nil {
		return nil, err
	}
	return latest, nil
}

// QueryMetrics mirrors src/server/db/metrics.ts:40-118.
func QueryMetrics(ctx context.Context, reader *DbReader, rng HealthRange, now time.Time, cores int, hostname string) (HealthPayload, error) {
	nowMs := now.UnixMilli()
	payload := HealthPayload{
		Series:   []MetricPoint{},
		Spark:    []MetricPoint{},
		Cores:    cores,
		Hostname: hostname,
	}
	err := reader.query(ctx, func(conn *sql.Conn) error {
		latest, err := queryLatestMetric(ctx, conn)
		if err != nil {
			return err
		}
		if latest == nil {
			return nil
		}
		payload.Latest = latest

		var servicesRaw string
		if err := conn.QueryRowContext(ctx, "SELECT services FROM metrics ORDER BY ts DESC, id DESC LIMIT 1").Scan(&servicesRaw); err != nil {
			return err
		}
		var services ServiceStatus
		if err := json.Unmarshal([]byte(servicesRaw), &services); err == nil {
			payload.Services = &services
		}

		if rng == Range90d {
			cutoffHour := time.UnixMilli(nowMs - rangeMillis[Range90d]).UTC().Format("2006-01-02T15")
			rows, err := conn.QueryContext(ctx,
				`SELECT hour, cpu_pct_avg, cpu_pct_max, mem_used_mb_avg, mem_used_mb_max,
				        load5_max, disk_used_gb_last
				 FROM metrics_hourly WHERE hour >= ? ORDER BY hour ASC`, cutoffHour)
			if err != nil {
				return err
			}
			type hourly struct {
				hour                            string
				cpuAvg, cpuMax, diskLast, load5 *float64
				memAvg, memMax                  *int64
			}
			items := make([]hourly, 0)
			for rows.Next() {
				var h hourly
				if err := rows.Scan(&h.hour, &h.cpuAvg, &h.cpuMax, &h.memAvg, &h.memMax, &h.load5, &h.diskLast); err != nil {
					_ = rows.Close()
					return err
				}
				items = append(items, h)
			}
			if err := rows.Close(); err != nil {
				return err
			}
			avg := make([]MetricPoint, 0, len(items))
			maxes := make([]MetricPoint, 0, len(items))
			for _, h := range items {
				ts := h.hour + ":00:00.000Z"
				avg = append(avg, MetricPoint{Ts: ts, CpuPct: h.cpuAvg, MemUsedMb: h.memAvg, DiskUsedGb: h.diskLast})
				maxes = append(maxes, MetricPoint{Ts: ts, CpuPct: h.cpuMax, MemUsedMb: h.memMax, Load5: h.load5})
			}
			payload.Series = Thin(avg, 500)
			payload.SeriesMax = Thin(maxes, 500)
		} else {
			series, err := rawPoints(ctx, conn, time.UnixMilli(nowMs-rangeMillis[rng]).UTC().Format("2006-01-02T15:04:05.000Z"))
			if err != nil {
				return err
			}
			payload.Series = Thin(series, 500)
		}

		spark, err := rawPoints(ctx, conn, time.UnixMilli(nowMs-rangeMillis[Range24h]).UTC().Format("2006-01-02T15:04:05.000Z"))
		if err != nil {
			return err
		}
		payload.Spark = Thin(spark, 500)

		if parsed, err := time.Parse(time.RFC3339Nano, latest.Ts); err == nil {
			ago := (nowMs - parsed.UnixMilli()) / 1000
			if ago < 0 {
				ago = 0
			}
			payload.CollectedAgoS = &ago
		}
		return nil
	})
	return payload, err
}
