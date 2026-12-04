package workers

import (
	"context"
	"log/slog"
	"runtime/debug"
	"sync"
	"time"
)

// WorkerSpec is one supervised periodic job.
type WorkerSpec struct {
	Name         string
	Interval     time.Duration
	InitialDelay time.Duration
	Run          func(context.Context) error
}

// Supervisor runs worker specs as independent goroutines with per-tick panic
// recovery and single-flight cadence.
type Supervisor struct {
	logger    *slog.Logger
	immediate bool
	specs     []WorkerSpec
	wg        sync.WaitGroup
}

func NewSupervisor(logger *slog.Logger, immediate bool, specs ...WorkerSpec) *Supervisor {
	if logger == nil {
		logger = slog.Default()
	}
	return &Supervisor{logger: logger, immediate: immediate, specs: specs}
}

// Start launches one goroutine per spec. Each worker runs its first tick after
// InitialDelay (immediately when the supervisor is in immediate mode), then one
// tick per interval measured from the end of the previous tick.
func (s *Supervisor) Start(ctx context.Context) {
	for _, spec := range s.specs {
		spec := spec
		s.wg.Add(1)
		go func() {
			defer s.wg.Done()
			s.run(ctx, spec)
		}()
	}
}

// Wait blocks until every worker goroutine exits.
func (s *Supervisor) Wait() { s.wg.Wait() }

func (s *Supervisor) run(ctx context.Context, spec WorkerSpec) {
	delay := spec.InitialDelay
	if s.immediate {
		delay = 0
	}
	timer := time.NewTimer(delay)
	defer timer.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-timer.C:
		}
		s.tick(ctx, spec)
		if ctx.Err() != nil {
			return
		}
		timer.Reset(spec.Interval)
	}
}

func (s *Supervisor) tick(ctx context.Context, spec WorkerSpec) {
	defer func() {
		if recovered := recover(); recovered != nil {
			s.logger.Error("worker tick panicked",
				"worker", spec.Name, "panic", recovered, "stack", string(debug.Stack()))
		}
	}()
	if err := spec.Run(ctx); err != nil && ctx.Err() == nil {
		s.logger.Error("worker tick failed", "worker", spec.Name, "error", err)
	}
}
