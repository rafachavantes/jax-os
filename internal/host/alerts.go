package host

import (
	"context"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ZombieRow is one zombie process with its parent command.
type ZombieRow struct {
	PID           int     `json:"pid"`
	PPID          int     `json:"ppid"`
	AgeSeconds    int     `json:"ageSeconds"`
	ParentCommand *string `json:"parentCommand"`
}

// Alert is the discriminated /api/mission/alerts union. Optional fields are
// pointers/interfaces so genuine zero values survive while unset fields are
// omitted.
type Alert struct {
	Kind        string   `json:"kind"`
	Mount       string   `json:"mount,omitempty"`
	UsedPercent *int     `json:"usedPercent,omitempty"`
	Load5       *float64 `json:"load5,omitempty"`
	Cores       *int     `json:"cores,omitempty"`
	Count       *int     `json:"count,omitempty"`
	Rows        any      `json:"rows,omitempty"`
	Source      string   `json:"source,omitempty"`
	State       string   `json:"state,omitempty"`
}

const diskThreshold = 80

// ParseDfOutput emits a disk alert for each /dev/* mount above threshold.
func ParseDfOutput(out string) []Alert {
	lines := splitAdjustedLines(out)
	if len(lines) > 0 {
		lines = lines[1:]
	}
	alerts := make([]Alert, 0)
	for _, line := range lines {
		fields := strings.Fields(line)
		if len(fields) < 6 || !strings.HasPrefix(fields[0], "/dev/") {
			continue
		}
		used, err := strconv.Atoi(strings.TrimSuffix(fields[4], "%"))
		if err != nil || used <= diskThreshold {
			continue
		}
		value := used
		alerts = append(alerts, Alert{Kind: "disk", Mount: strings.Join(fields[5:], " "), UsedPercent: &value})
	}
	return alerts
}

// ParseLoadAvg emits a load alert when load5 is strictly above cores.
func ParseLoadAvg(loadavg string, cores int) *Alert {
	fields := strings.Fields(strings.TrimSpace(loadavg))
	if len(fields) < 2 {
		return nil
	}
	load5, err := strconv.ParseFloat(fields[1], 64)
	if err != nil || load5 <= float64(cores) {
		return nil
	}
	loadValue := load5
	coresValue := cores
	return &Alert{Kind: "load", Load5: &loadValue, Cores: &coresValue}
}

var psRowRe = regexp.MustCompile(`^\s*(\d+)\s+(\d+)\s+(\S+)\s+(\d+)\s+(.+)$`)

// ParseZombieRows reads `ps -eo pid,ppid,stat,etimes,comm`, keeping the full
// remainder as comm and resolving parent commands from the same snapshot.
func ParseZombieRows(psOut string) []ZombieRow {
	commandByPID := make(map[int]string)
	zombies := make([]ZombieRow, 0)
	for _, line := range splitAdjustedLines(psOut) {
		m := psRowRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		pid, err := strconv.Atoi(m[1])
		if err != nil {
			continue
		}
		ppid, err := strconv.Atoi(m[2])
		if err != nil {
			continue
		}
		age, err := strconv.Atoi(m[4])
		if err != nil {
			continue
		}
		commandByPID[pid] = strings.TrimSpace(m[5])
		if strings.HasPrefix(m[3], "Z") {
			zombies = append(zombies, ZombieRow{PID: pid, PPID: ppid, AgeSeconds: age})
		}
	}
	for i := range zombies {
		if command, ok := commandByPID[zombies[i].PPID]; ok {
			value := command
			zombies[i].ParentCommand = &value
		}
	}
	return zombies
}

const packageAlertBudget = time.Second

type hostProbe struct {
	alerts []Alert
	rows   []ZombieRow
	failed bool
}

func runHostProbes(ctx context.Context, runner CmdRunner, cores int, readLoadAvg func() (string, error)) (hostProbe, hostProbe, hostProbe) {
	var disk, load, zombies hostProbe
	var wg sync.WaitGroup
	wg.Add(3)
	go func() {
		defer wg.Done()
		result, err := runner.Run(ctx, Command{
			Name: "df", Args: []string{"-P", "-x", "tmpfs", "-x", "devtmpfs", "-x", "squashfs"},
			Timeout: 5 * time.Second, MaxBytes: 1 << 20, LocaleC: true,
		})
		if err != nil {
			disk.failed = true
			return
		}
		disk.alerts = ParseDfOutput(result.Stdout)
	}()
	go func() {
		defer wg.Done()
		loadavg, err := readLoadAvg()
		if err != nil {
			load.failed = true
			return
		}
		if alert := ParseLoadAvg(loadavg, cores); alert != nil {
			load.alerts = []Alert{*alert}
		}
	}()
	go func() {
		defer wg.Done()
		result, err := runner.Run(ctx, Command{
			Name: "ps", Args: []string{"-eo", "pid,ppid,stat,etimes,comm"},
			Timeout: 5 * time.Second, MaxBytes: 2 << 20, LocaleC: true,
		})
		if err != nil {
			zombies.failed = true
			return
		}
		zombies.rows = ParseZombieRows(result.Stdout)
	}()
	wg.Wait()
	return disk, load, zombies
}

// GetAlerts runs the three fast host probes alongside the shared packages
// observation. Each probe fails independently into an explicit source alert.
func GetAlerts(ctx context.Context, runner CmdRunner, observer *PackageObserver, cores int, readLoadAvg func() (string, error)) []Alert {
	var (
		disk, load, zombies hostProbe
		observation         *PackageObservation
		pending             bool
	)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		disk, load, zombies = runHostProbes(ctx, runner, cores, readLoadAvg)
	}()
	go func() {
		defer wg.Done()
		observation, pending = observer.Await(ctx, packageAlertBudget)
	}()
	wg.Wait()

	alerts := make([]Alert, 0)
	if disk.failed {
		alerts = append(alerts, Alert{Kind: "source", Source: "disk", State: "failed"})
	} else {
		alerts = append(alerts, disk.alerts...)
	}
	if load.failed {
		alerts = append(alerts, Alert{Kind: "source", Source: "load", State: "failed"})
	} else {
		alerts = append(alerts, load.alerts...)
	}
	if zombies.failed {
		alerts = append(alerts, Alert{Kind: "source", Source: "zombies", State: "failed"})
	} else if len(zombies.rows) > 0 {
		count := len(zombies.rows)
		alerts = append(alerts, Alert{Kind: "zombies", Count: &count, Rows: zombies.rows})
	}

	if observer.DebianToolsMissing() {
		return alerts
	}
	if observation != nil {
		normalized := NormalizePackageCandidates(observation).Candidates
		if len(normalized) > 0 {
			count := len(normalized)
			alerts = append(alerts, Alert{Kind: "updates", Count: &count, Rows: normalized})
		}
		if observation.State != "ok" {
			alerts = append(alerts, Alert{Kind: "source", Source: "packages", State: "failed"})
		}
	}
	if pending {
		alerts = append(alerts, Alert{Kind: "source", Source: "packages", State: "pending"})
	}
	return alerts
}
