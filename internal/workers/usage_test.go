package workers

import (
	"context"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/usage"
)

func TestUsageWorkerRunsCatchUpLoop(t *testing.T) {
	home := t.TempDir()
	handle, err := db.OpenInMemory(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = handle.Close() }()
	collector := usage.NewCollector(usage.CollectorOptions{
		DB: handle, JaxosHome: home, UserHome: home, XDGDataHome: home,
		Now: func() time.Time { return time.Date(2026, 12, 3, 11, 0, 0, 0, time.UTC) },
		Settings: func() (core.GeneralSettings, error) {
			return core.DefaultSettings(home), nil
		},
	})
	spec := UsageWorker(collector)
	if spec.Name != "usage" || spec.Interval != time.Minute || spec.InitialDelay != 2*time.Minute {
		t.Fatalf("spec = %+v", spec)
	}
	if err := spec.Run(context.Background()); err != nil {
		t.Fatal(err)
	}
	statuses, err := db.GetNativeSourceStatuses(context.Background(), handle.Reader())
	if err != nil {
		t.Fatal(err)
	}
	if len(statuses) != 4 {
		t.Fatalf("sources = %+v", statuses)
	}
	for _, status := range statuses {
		if status.State != "disabled" {
			t.Fatalf("source %s state = %s", status.Source, status.State)
		}
	}
}
