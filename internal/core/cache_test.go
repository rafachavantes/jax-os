package core

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"
)

type callResult[T any] struct {
	val T
	err error
}

func waitResult[T any](t *testing.T, ch <-chan callResult[T]) callResult[T] {
	t.Helper()
	select {
	case r := <-ch:
		return r
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for result")
		return callResult[T]{}
	}
}

func TestSingleFlightCacheCoalescesGoroutines(t *testing.T) {
	c := NewSingleFlightCache[string, int](time.Minute, 0)
	release := make(chan struct{})
	started := make(chan struct{})
	var computes atomic.Int32
	compute := func(context.Context) (int, error) {
		computes.Add(1)
		close(started)
		<-release
		return 42, nil
	}
	ready := make(chan struct{}, 8)
	results := make(chan callResult[int], 8)
	for i := 0; i < 8; i++ {
		go func() {
			ready <- struct{}{}
			v, err := c.GetOrCompute(context.Background(), "k", compute)
			results <- callResult[int]{v, err}
		}()
	}
	for i := 0; i < 8; i++ {
		<-ready
	}
	<-started
	close(release)
	for i := 0; i < 8; i++ {
		r := waitResult(t, results)
		if r.err != nil || r.val != 42 {
			t.Fatalf("got (%v,%v)", r.val, r.err)
		}
	}
	if got := computes.Load(); got != 1 {
		t.Fatalf("compute count = %d, want 1", got)
	}
}

func TestSingleFlightCacheCompletionRacingWaiter(t *testing.T) {
	c := NewSingleFlightCache[string, int](time.Minute, 0)
	release := make(chan struct{})
	started := make(chan struct{})
	var computes atomic.Int32
	compute := func(context.Context) (int, error) {
		computes.Add(1)
		close(started)
		<-release
		return 42, nil
	}
	leader := make(chan callResult[int], 1)
	go func() {
		v, err := c.GetOrCompute(context.Background(), "k", compute)
		leader <- callResult[int]{v, err}
	}()
	<-started
	waiterReady := make(chan struct{})
	waiter := make(chan callResult[int], 1)
	go func() {
		close(waiterReady)
		v, err := c.GetOrCompute(context.Background(), "k", compute)
		waiter <- callResult[int]{v, err}
	}()
	<-waiterReady
	close(release)
	for _, ch := range []<-chan callResult[int]{leader, waiter} {
		r := waitResult(t, ch)
		if r.err != nil || r.val != 42 {
			t.Fatalf("got (%v,%v)", r.val, r.err)
		}
	}
	if got := computes.Load(); got != 1 {
		t.Fatalf("compute count = %d, want 1", got)
	}
}

func TestSingleFlightCacheLeaderCancellation(t *testing.T) {
	c := NewSingleFlightCache[string, int](time.Minute, 0)
	started := make(chan struct{})
	var computes atomic.Int32
	compute := func(ctx context.Context) (int, error) {
		if computes.Add(1) == 1 {
			close(started)
			<-ctx.Done()
			return 0, ctx.Err()
		}
		return 99, nil
	}
	leaderCtx, cancel := context.WithCancel(context.Background())
	leader := make(chan callResult[int], 1)
	go func() {
		v, err := c.GetOrCompute(leaderCtx, "k", compute)
		leader <- callResult[int]{v, err}
	}()
	<-started

	waiterAttached := make(chan struct{})
	c.onWaiterJoined = func() { close(waiterAttached) }
	waiter := make(chan callResult[int], 1)
	go func() {
		v, err := c.GetOrCompute(context.Background(), "k", compute)
		waiter <- callResult[int]{v, err}
	}()
	<-waiterAttached
	c.mu.Lock()
	c.onWaiterJoined = nil
	c.mu.Unlock()
	cancel()

	lr := waitResult(t, leader)
	if !errors.Is(lr.err, context.Canceled) {
		t.Fatalf("leader err = %v", lr.err)
	}
	wr := waitResult(t, waiter)
	if wr.err != nil || wr.val != 99 {
		t.Fatalf("waiter got (%v,%v)", wr.val, wr.err)
	}
	if got := computes.Load(); got != 2 {
		t.Fatalf("compute count = %d, want 2", got)
	}
}

func TestSingleFlightCacheInvalidateFencesFlight(t *testing.T) {
	t.Run("fresh flight runs before stale completes", func(t *testing.T) {
		c := NewSingleFlightCache[string, string](time.Minute, 0)
		release := make(chan struct{})
		started := make(chan struct{})
		var computes atomic.Int32
		compute := func(context.Context) (string, error) {
			if computes.Add(1) == 1 {
				close(started)
				<-release
				return "stale", nil
			}
			return "fresh", nil
		}
		flight1 := make(chan callResult[string], 1)
		go func() {
			v, err := c.GetOrCompute(context.Background(), "k", compute)
			flight1 <- callResult[string]{v, err}
		}()
		<-started

		waiterAttached := make(chan struct{})
		c.onWaiterJoined = func() { close(waiterAttached) }
		preInvalidation := make(chan callResult[string], 1)
		go func() {
			v, err := c.GetOrCompute(context.Background(), "k", compute)
			preInvalidation <- callResult[string]{v, err}
		}()
		<-waiterAttached
		c.mu.Lock()
		c.onWaiterJoined = nil
		c.mu.Unlock()

		c.Invalidate("k")
		flight2 := make(chan callResult[string], 1)
		go func() {
			v, err := c.GetOrCompute(context.Background(), "k", compute)
			flight2 <- callResult[string]{v, err}
		}()
		fr2 := waitResult(t, flight2)
		if fr2.err != nil || fr2.val != "fresh" {
			t.Fatalf("flight2 got (%v,%v)", fr2.val, fr2.err)
		}

		close(release)
		fr1 := waitResult(t, flight1)
		if fr1.err != nil || fr1.val != "stale" {
			t.Fatalf("flight1 got (%v,%v)", fr1.val, fr1.err)
		}
		pr := waitResult(t, preInvalidation)
		if pr.err != nil || pr.val != "stale" {
			t.Fatalf("pre-invalidation waiter got (%v,%v)", pr.val, pr.err)
		}

		v, err := c.GetOrCompute(context.Background(), "k", compute)
		if err != nil || v != "fresh" {
			t.Fatalf("subsequent read got (%v,%v)", v, err)
		}
		if got := computes.Load(); got != 2 {
			t.Fatalf("stale flight repopulated or recomputed: count=%d", got)
		}
	})

	t.Run("no fresh flight means cache stays empty", func(t *testing.T) {
		c := NewSingleFlightCache[string, string](time.Minute, 0)
		release := make(chan struct{})
		started := make(chan struct{})
		var computes atomic.Int32
		compute := func(context.Context) (string, error) {
			if computes.Add(1) == 1 {
				close(started)
				<-release
				return "stale", nil
			}
			return "new", nil
		}
		flight1 := make(chan callResult[string], 1)
		go func() {
			v, err := c.GetOrCompute(context.Background(), "k", compute)
			flight1 <- callResult[string]{v, err}
		}()
		<-started
		c.Invalidate("k")
		close(release)
		fr1 := waitResult(t, flight1)
		if fr1.err != nil || fr1.val != "stale" {
			t.Fatalf("flight1 got (%v,%v)", fr1.val, fr1.err)
		}
		c.mu.Lock()
		entryCount := len(c.entries)
		c.mu.Unlock()
		if entryCount != 0 {
			t.Fatalf("stale flight repopulated cache: %d entries", entryCount)
		}
		v, err := c.GetOrCompute(context.Background(), "k", compute)
		if err != nil || v != "new" {
			t.Fatalf("subsequent read got (%v,%v)", v, err)
		}
		if got := computes.Load(); got != 2 {
			t.Fatalf("compute count = %d, want 2", got)
		}
	})
}

func TestSingleFlightCacheClearFencesFlight(t *testing.T) {
	t.Run("fresh flight runs before stale completes", func(t *testing.T) {
		c := NewSingleFlightCache[string, string](time.Minute, 0)
		release := make(chan struct{})
		started := make(chan struct{})
		var computes atomic.Int32
		compute := func(context.Context) (string, error) {
			if computes.Add(1) == 1 {
				close(started)
				<-release
				return "stale", nil
			}
			return "fresh", nil
		}
		flight1 := make(chan callResult[string], 1)
		go func() {
			v, err := c.GetOrCompute(context.Background(), "k", compute)
			flight1 <- callResult[string]{v, err}
		}()
		<-started
		waiterAttached := make(chan struct{})
		c.onWaiterJoined = func() { close(waiterAttached) }
		preClear := make(chan callResult[string], 1)
		go func() {
			v, err := c.GetOrCompute(context.Background(), "k", compute)
			preClear <- callResult[string]{v, err}
		}()
		<-waiterAttached
		c.mu.Lock()
		c.onWaiterJoined = nil
		c.mu.Unlock()
		c.Clear()

		fresh := make(chan callResult[string], 1)
		go func() {
			v, err := c.GetOrCompute(context.Background(), "k", compute)
			fresh <- callResult[string]{v, err}
		}()
		fr := waitResult(t, fresh)
		if fr.err != nil || fr.val != "fresh" {
			t.Fatalf("fresh got (%v,%v)", fr.val, fr.err)
		}

		close(release)
		fr1 := waitResult(t, flight1)
		if fr1.err != nil || fr1.val != "stale" {
			t.Fatalf("flight1 got (%v,%v)", fr1.val, fr1.err)
		}
		pr := waitResult(t, preClear)
		if pr.err != nil || pr.val != "stale" {
			t.Fatalf("pre-clear waiter got (%v,%v)", pr.val, pr.err)
		}
		v, err := c.GetOrCompute(context.Background(), "k", compute)
		if err != nil || v != "fresh" {
			t.Fatalf("subsequent read got (%v,%v)", v, err)
		}
		if got := computes.Load(); got != 2 {
			t.Fatalf("compute count = %d, want 2", got)
		}
	})

	t.Run("no fresh flight means cache stays empty", func(t *testing.T) {
		c := NewSingleFlightCache[string, string](time.Minute, 0)
		release := make(chan struct{})
		started := make(chan struct{})
		var computes atomic.Int32
		compute := func(context.Context) (string, error) {
			if computes.Add(1) == 1 {
				close(started)
				<-release
				return "stale", nil
			}
			return "new", nil
		}
		flight1 := make(chan callResult[string], 1)
		go func() {
			v, err := c.GetOrCompute(context.Background(), "k", compute)
			flight1 <- callResult[string]{v, err}
		}()
		<-started
		c.Clear()
		close(release)
		fr1 := waitResult(t, flight1)
		if fr1.err != nil || fr1.val != "stale" {
			t.Fatalf("flight1 got (%v,%v)", fr1.val, fr1.err)
		}
		c.mu.Lock()
		entries, flights, gens := len(c.entries), len(c.inFlight), len(c.keyGen)
		c.mu.Unlock()
		if entries != 0 || flights != 0 || gens != 0 {
			t.Fatalf("clear state: entries=%d flights=%d gens=%d", entries, flights, gens)
		}
		v, err := c.GetOrCompute(context.Background(), "k", compute)
		if err != nil || v != "new" {
			t.Fatalf("subsequent read got (%v,%v)", v, err)
		}
		if got := computes.Load(); got != 2 {
			t.Fatalf("compute count = %d, want 2", got)
		}
	})
}

func TestSingleFlightCacheTTL(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	c := NewSingleFlightCacheWithClock[string, int](time.Minute, 0, func() time.Time { return now })
	var computes atomic.Int32
	compute := func(context.Context) (int, error) {
		computes.Add(1)
		return int(computes.Load()), nil
	}
	if v, err := c.GetOrCompute(context.Background(), "k", compute); err != nil || v != 1 {
		t.Fatalf("first got (%v,%v)", v, err)
	}
	if v, err := c.GetOrCompute(context.Background(), "k", compute); err != nil || v != 1 {
		t.Fatalf("cached got (%v,%v)", v, err)
	}
	now = now.Add(59 * time.Second)
	if v, err := c.GetOrCompute(context.Background(), "k", compute); err != nil || v != 1 {
		t.Fatalf("within ttl got (%v,%v)", v, err)
	}
	now = now.Add(2 * time.Second)
	if v, err := c.GetOrCompute(context.Background(), "k", compute); err != nil || v != 2 {
		t.Fatalf("expired got (%v,%v)", v, err)
	}
	if got := computes.Load(); got != 2 {
		t.Fatalf("compute count = %d, want 2", got)
	}
}

func TestSingleFlightCacheDoesNotCacheErrors(t *testing.T) {
	c := NewSingleFlightCache[string, int](time.Minute, 0)
	var computes atomic.Int32
	compute := func(context.Context) (int, error) {
		if computes.Add(1) == 1 {
			return 0, errors.New("boom")
		}
		return 7, nil
	}
	if _, err := c.GetOrCompute(context.Background(), "k", compute); err == nil {
		t.Fatal("expected error")
	}
	if v, err := c.GetOrCompute(context.Background(), "k", compute); err != nil || v != 7 {
		t.Fatalf("retry got (%v,%v)", v, err)
	}
	if got := computes.Load(); got != 2 {
		t.Fatalf("compute count = %d, want 2", got)
	}
}

func TestSingleFlightCacheMaxEntries(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	c := NewSingleFlightCacheWithClock[string, int](time.Hour, 2, func() time.Time { return now })
	compute := func(context.Context) (int, error) { return 1, nil }
	for _, k := range []string{"a", "b", "c"} {
		now = now.Add(time.Second)
		if _, err := c.GetOrCompute(context.Background(), k, compute); err != nil {
			t.Fatal(err)
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.entries) != 2 {
		t.Fatalf("entries = %d, want 2", len(c.entries))
	}
	if _, ok := c.entries["a"]; ok {
		t.Fatal("oldest entry must be evicted")
	}
	if _, ok := c.entries["c"]; !ok {
		t.Fatal("newest entry must survive")
	}
}
