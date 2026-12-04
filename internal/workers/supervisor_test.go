package workers

import (
	"bytes"
	"context"
	"log/slog"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func discardLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil))
}

func TestSupervisorRecoversPanickingTickAndContinues(t *testing.T) {
	var mu sync.Mutex
	var logBuf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&logBuf, nil))
	var calls atomic.Int64
	ranAgain := make(chan struct{}, 1)
	var once sync.Once
	spec := WorkerSpec{Name: "panicky", Interval: 5 * time.Millisecond, Run: func(context.Context) error {
		if calls.Add(1) == 1 {
			panic("boom")
		}
		once.Do(func() { close(ranAgain) })
		return nil
	}}
	ctx, cancel := context.WithCancel(context.Background())
	sup := NewSupervisor(logger, true, spec)
	sup.Start(ctx)
	select {
	case <-ranAgain:
	case <-time.After(2 * time.Second):
		cancel()
		sup.Wait()
		t.Fatal("worker did not run again after the panic")
	}
	cancel()
	sup.Wait()
	mu.Lock()
	logged := logBuf.String()
	mu.Unlock()
	if !bytes.Contains([]byte(logged), []byte("panic")) {
		t.Fatalf("panic was not logged: %q", logged)
	}
}

func TestSupervisorNeverOverlapsTicks(t *testing.T) {
	var active atomic.Int64
	var maxActive atomic.Int64
	var ticks atomic.Int64
	spec := WorkerSpec{Name: "slow", Interval: 2 * time.Millisecond, Run: func(context.Context) error {
		current := active.Add(1)
		for {
			seen := maxActive.Load()
			if current <= seen || maxActive.CompareAndSwap(seen, current) {
				break
			}
		}
		time.Sleep(20 * time.Millisecond)
		active.Add(-1)
		ticks.Add(1)
		return nil
	}}
	ctx, cancel := context.WithCancel(context.Background())
	sup := NewSupervisor(discardLogger(), true, spec)
	sup.Start(ctx)
	deadline := time.Now().Add(2 * time.Second)
	for ticks.Load() < 3 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	cancel()
	sup.Wait()
	if got := maxActive.Load(); got != 1 {
		t.Fatalf("ticks overlapped: max concurrent = %d", got)
	}
	if ticks.Load() < 3 {
		t.Fatalf("ticks = %d", ticks.Load())
	}
}

func TestSupervisorInitialDelay(t *testing.T) {
	run := func(immediate bool) time.Duration {
		started := make(chan time.Time, 1)
		spec := WorkerSpec{Name: "delay", Interval: time.Hour, InitialDelay: 200 * time.Millisecond, Run: func(context.Context) error {
			started <- time.Now()
			return nil
		}}
		ctx, cancel := context.WithCancel(context.Background())
		sup := NewSupervisor(discardLogger(), immediate, spec)
		start := time.Now()
		sup.Start(ctx)
		select {
		case at := <-started:
			cancel()
			sup.Wait()
			return at.Sub(start)
		case <-time.After(2 * time.Second):
			cancel()
			sup.Wait()
			t.Fatal("worker never ticked")
			return 0
		}
	}
	if elapsed := run(false); elapsed < 100*time.Millisecond {
		t.Fatalf("initial delay ignored: %v", elapsed)
	}
	if elapsed := run(true); elapsed > 100*time.Millisecond {
		t.Fatalf("immediate start delayed: %v", elapsed)
	}
}

func TestSupervisorCancellationStopsWorkers(t *testing.T) {
	canceled := make(chan struct{})
	spec := WorkerSpec{Name: "blocked", Interval: time.Hour, Run: func(ctx context.Context) error {
		<-ctx.Done()
		close(canceled)
		return nil
	}}
	ctx, cancel := context.WithCancel(context.Background())
	sup := NewSupervisor(discardLogger(), true, spec)
	sup.Start(ctx)
	time.Sleep(20 * time.Millisecond)
	cancel()
	done := make(chan struct{})
	go func() { sup.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Wait did not return after cancellation")
	}
	select {
	case <-canceled:
	default:
		t.Fatal("in-flight worker was not canceled")
	}
}
