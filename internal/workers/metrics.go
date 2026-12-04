package workers

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

type procStat struct{ total, idle int64 }

type MemorySample struct {
	TotalMB    *int64
	UsedMB     *int64
	SwapUsedMB *int64
}

type DiskSample struct {
	UsedGB  *float64
	TotalGB *float64
}

type LoadSample struct {
	Load1  *float64
	Load5  *float64
	Load15 *float64
}

// MetricsProbes lets tests replace host access; every probe fails on its own.
type MetricsProbes struct {
	CPU      func(context.Context) (*float64, error)
	Memory   func(context.Context) (MemorySample, error)
	Disk     func(context.Context) (DiskSample, error)
	Load     func(context.Context) (LoadSample, error)
	Uptime   func(context.Context) (*int64, error)
	Services func(context.Context, core.MonitoredUnits) (string, error)
}

type MetricsWorkerOptions struct {
	DB        *db.DbHandle
	DBPath    string
	JaxosHome string
	UserHome  string
	Probes    MetricsProbes
	Now       func() time.Time
	Logger    *slog.Logger
}

type metricsWorker struct {
	opts MetricsWorkerOptions
}

// MetricsWorker builds the 1m host metrics spec (2m boot delay).
func MetricsWorker(opts MetricsWorkerOptions) WorkerSpec {
	worker := &metricsWorker{opts: opts}
	return WorkerSpec{Name: "metrics", Interval: time.Minute, InitialDelay: 2 * time.Minute, Run: worker.run}
}

func (w *metricsWorker) now() time.Time {
	if w.opts.Now == nil {
		return time.Now()
	}
	return w.opts.Now()
}

func (w *metricsWorker) logger() *slog.Logger {
	if w.opts.Logger == nil {
		return slog.Default()
	}
	return w.opts.Logger
}

func (w *metricsWorker) run(ctx context.Context) error {
	if w.opts.DB == nil {
		return errors.New("metrics worker: no database")
	}
	now := w.now()
	sample := db.MetricsSample{
		TS:           db.FormatTS(now),
		ServicesJSON: `{"units":{},"containers":[]}`,
	}
	if value, err := w.opts.Probes.CPU(ctx); err == nil {
		sample.CPUPct = value
	}
	if value, err := w.opts.Probes.Memory(ctx); err == nil {
		sample.MemTotalMB, sample.MemUsedMB, sample.SwapUsedMB = value.TotalMB, value.UsedMB, value.SwapUsedMB
	}
	if value, err := w.opts.Probes.Disk(ctx); err == nil {
		sample.DiskUsedGB, sample.DiskTotalGB = value.UsedGB, value.TotalGB
	}
	if value, err := w.opts.Probes.Load(ctx); err == nil {
		sample.Load1, sample.Load5, sample.Load15 = value.Load1, value.Load5, value.Load15
	}
	if value, err := w.opts.Probes.Uptime(ctx); err == nil {
		sample.UptimeS = value
	}
	settings, settingsErr := core.ReadGeneralSettings(w.opts.JaxosHome, w.opts.UserHome)
	if settingsErr != nil {
		w.logger().Warn("metrics: settings unreadable, monitoring no units", "error", settingsErr)
	}
	if value, err := w.opts.Probes.Services(ctx, settings.MonitoredUnits); err == nil {
		sample.ServicesJSON = value
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err := db.RecordMetricsSample(ctx, w.opts.DB.Writer(), sample, now); err != nil {
		return err
	}
	if err := db.BackupDatabaseDaily(ctx, w.opts.DB.Writer(), w.opts.DBPath, now); err != nil {
		w.logger().Warn("metrics: daily backup failed", "error", err)
	}
	return nil
}

// DefaultMetricsProbes returns the Linux /proc + statfs + systemctl + docker
// probes used in production.
func DefaultMetricsProbes(runner host.CmdRunner) MetricsProbes {
	if runner == nil {
		runner = host.ExecRunner{}
	}
	return MetricsProbes{
		CPU:    probeCPU,
		Memory: probeMemory,
		Disk:   probeDisk,
		Load:   probeLoad,
		Uptime: probeUptime,
		Services: func(ctx context.Context, units core.MonitoredUnits) (string, error) {
			return probeServices(ctx, runner, units)
		},
	}
}

func readProcStatFile() (procStat, bool) {
	raw, err := os.ReadFile("/proc/stat")
	if err != nil {
		return procStat{}, false
	}
	return parseProcStat(string(raw))
}

func parseProcStat(text string) (procStat, bool) {
	lines := strings.Split(text, "\n")
	if len(lines) == 0 {
		return procStat{}, false
	}
	fields := strings.Fields(lines[0])
	if len(fields) < 5 || fields[0] != "cpu" {
		return procStat{}, false
	}
	values := make([]int64, 0, len(fields)-1)
	for _, field := range fields[1:] {
		value, err := strconv.ParseInt(field, 10, 64)
		if err != nil {
			return procStat{}, false
		}
		values = append(values, value)
	}
	var total int64
	for _, value := range values {
		total += value
	}
	idle := values[3]
	if len(values) > 4 {
		idle += values[4]
	}
	return procStat{total: total, idle: idle}, true
}

func cpuPctFrom(a, b procStat) *float64 {
	dt := b.total - a.total
	if dt <= 0 {
		return nil
	}
	value := 100.0 * float64(dt-(b.idle-a.idle)) / float64(dt)
	return &value
}

func probeCPU(ctx context.Context) (*float64, error) {
	first, ok := readProcStatFile()
	if !ok {
		return nil, errors.New("/proc/stat unreadable")
	}
	timer := time.NewTimer(time.Second)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-timer.C:
	}
	second, ok := readProcStatFile()
	if !ok {
		return nil, errors.New("/proc/stat unreadable")
	}
	return cpuPctFrom(first, second), nil
}

func parseMeminfo(text string) (MemorySample, bool) {
	values := map[string]int64{}
	for _, line := range strings.Split(text, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 || !strings.HasSuffix(fields[0], ":") {
			continue
		}
		value, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil {
			continue
		}
		values[strings.TrimSuffix(fields[0], ":")] = value
	}
	memTotal, ok := values["MemTotal"]
	if !ok {
		return MemorySample{}, false
	}
	memAvailable, ok := values["MemAvailable"]
	if !ok {
		return MemorySample{}, false
	}
	total := memTotal / 1024
	used := total - memAvailable/1024
	swap := (values["SwapTotal"] - values["SwapFree"]) / 1024
	return MemorySample{TotalMB: &total, UsedMB: &used, SwapUsedMB: &swap}, true
}

func probeMemory(context.Context) (MemorySample, error) {
	raw, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return MemorySample{}, err
	}
	sample, ok := parseMeminfo(string(raw))
	if !ok {
		return MemorySample{}, errors.New("/proc/meminfo unreadable")
	}
	return sample, nil
}

func roundDecimalGB(bytes float64) float64 {
	return math.Round(bytes/1e9*100) / 100
}

func probeDisk(context.Context) (DiskSample, error) {
	var stat unix.Statfs_t
	if err := unix.Statfs("/", &stat); err != nil {
		return DiskSample{}, err
	}
	frsize := uint64(stat.Frsize)
	used := (stat.Blocks - stat.Bfree) * frsize
	avail := stat.Bavail * frsize
	usedGB := roundDecimalGB(float64(used))
	totalGB := roundDecimalGB(float64(used + avail))
	return DiskSample{UsedGB: &usedGB, TotalGB: &totalGB}, nil
}

func parseLoadavg(text string) (LoadSample, bool) {
	fields := strings.Fields(text)
	if len(fields) < 3 {
		return LoadSample{}, false
	}
	values := make([]float64, 3)
	for index := 0; index < 3; index++ {
		value, err := strconv.ParseFloat(fields[index], 64)
		if err != nil {
			return LoadSample{}, false
		}
		values[index] = value
	}
	return LoadSample{Load1: &values[0], Load5: &values[1], Load15: &values[2]}, true
}

func probeLoad(context.Context) (LoadSample, error) {
	raw, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return LoadSample{}, err
	}
	sample, ok := parseLoadavg(string(raw))
	if !ok {
		return LoadSample{}, errors.New("/proc/loadavg unreadable")
	}
	return sample, nil
}

func probeUptime(context.Context) (*int64, error) {
	raw, err := os.ReadFile("/proc/uptime")
	if err != nil {
		return nil, err
	}
	fields := strings.Fields(string(raw))
	if len(fields) == 0 {
		return nil, errors.New("/proc/uptime unreadable")
	}
	value, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return nil, err
	}
	uptime := int64(value)
	return &uptime, nil
}

type serviceContainer struct {
	Name  string `json:"name"`
	State string `json:"state"`
}

type serviceStatus struct {
	Units      map[string]string  `json:"units"`
	Containers []serviceContainer `json:"containers"`
}

func commandFailed(err error) bool {
	return err != nil && (errors.Is(err, host.ErrTimeout) || errors.Is(err, host.ErrOutputCapExceeded))
}

func isActive(ctx context.Context, runner host.CmdRunner, unit string, user bool) string {
	args := []string{"is-active", unit}
	if user {
		args = append([]string{"--user"}, args...)
	}
	result, err := runner.Run(ctx, host.Command{Name: "systemctl", Args: args, Timeout: 10 * time.Second, MaxBytes: 4096})
	if commandFailed(err) {
		return "unknown"
	}
	state := strings.TrimSpace(result.Stdout)
	if state == "active" || state == "inactive" || state == "failed" {
		return state
	}
	return "unknown"
}

func probeServices(ctx context.Context, runner host.CmdRunner, units core.MonitoredUnits) (string, error) {
	status := serviceStatus{Units: map[string]string{}, Containers: []serviceContainer{}}
	for _, unit := range units.User {
		status.Units[unit] = isActive(ctx, runner, unit, true)
	}
	for _, unit := range units.System {
		status.Units[unit] = isActive(ctx, runner, unit, false)
	}
	result, err := runner.Run(ctx, host.Command{
		Name: "docker", Args: []string{"ps", "--format", "{{.Names}}\t{{.State}}"},
		Timeout: 10 * time.Second, MaxBytes: 1 << 20,
	})
	if !commandFailed(err) {
		for _, line := range strings.Split(result.Stdout, "\n") {
			name, state, found := strings.Cut(line, "\t")
			if found && name != "" {
				status.Containers = append(status.Containers, serviceContainer{Name: name, State: state})
			}
		}
	}
	encoded, err := json.Marshal(status)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
}
