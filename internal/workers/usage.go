package workers

import (
	"context"
	"errors"
	"time"

	"github.com/rafachavantes/jax-os/internal/usage"
)

// UsageWorker builds the 1m native usage collector spec (2m boot delay) over
// the shared collector used by POST /api/tokens/usage/collect.
func UsageWorker(collector *usage.Collector) WorkerSpec {
	return WorkerSpec{
		Name:         "usage",
		Interval:     time.Minute,
		InitialDelay: 2 * time.Minute,
		Run: func(ctx context.Context) error {
			if collector == nil {
				return errors.New("usage worker: no collector")
			}
			_, err := collector.RunCatchUpLoop(ctx, 30*time.Second)
			return err
		},
	}
}
