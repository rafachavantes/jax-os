package host

import (
	"context"
	"sync"
	"time"
)

type observedValue[T any] struct {
	OK         bool
	Value      T
	ObservedAt time.Time
	Cause      string
	LastGoodAt *time.Time
}

type goodValue[T any] struct {
	value     T
	at        time.Time
	expiresAt time.Duration
}

type pendingOp[T any] struct {
	done      chan struct{}
	startedAt time.Time
	deadline  time.Duration
	value     T
	err       error
}

type sourceState[T any] struct {
	lastGood *goodValue[T]
	pending  *pendingOp[T]
}

type sourceObserver[T any] struct {
	mu        sync.Mutex
	states    map[string]*sourceState[T]
	now       func() time.Time
	monotonic func() time.Duration
}

func newSourceObserver[T any](now func() time.Time, monotonic func() time.Duration) *sourceObserver[T] {
	return &sourceObserver[T]{states: make(map[string]*sourceState[T]), now: now, monotonic: monotonic}
}

func (o *sourceObserver[T]) lastGoodAtLocked(state *sourceState[T]) *time.Time {
	if state.lastGood == nil {
		return nil
	}
	value := state.lastGood.at
	return &value
}

func (o *sourceObserver[T]) unavailableLocked(state *sourceState[T], at time.Time, cause string) observedValue[T] {
	return observedValue[T]{ObservedAt: at, Cause: cause, LastGoodAt: o.lastGoodAtLocked(state)}
}

func (o *sourceObserver[T]) Observe(ctx context.Context, key string, ttl, budget time.Duration, load func(context.Context) (T, error)) observedValue[T] {
	o.mu.Lock()
	state := o.states[key]
	if state == nil {
		state = &sourceState[T]{}
		o.states[key] = state
	}
	startedAt := o.now()
	monoAt := o.monotonic()
	if pending := state.pending; pending != nil {
		remaining := pending.deadline - o.monotonic()
		o.mu.Unlock()
		if remaining <= 0 {
			return o.unavailableFor(key, startedAt, "deadline")
		}
		timer := time.NewTimer(remaining)
		defer timer.Stop()
		select {
		case <-pending.done:
			return o.settlePending(key, pending, startedAt)
		case <-timer.C:
			return o.unavailableFor(key, o.now(), "deadline")
		}
	}
	if state.lastGood != nil && o.monotonic() < state.lastGood.expiresAt {
		value := state.lastGood.value
		at := state.lastGood.at
		o.mu.Unlock()
		return observedValue[T]{OK: true, Value: value, ObservedAt: at}
	}
	op := &pendingOp[T]{done: make(chan struct{}), startedAt: startedAt, deadline: monoAt + budget}
	state.pending = op
	o.mu.Unlock()

	go func() {
		value, err := load(context.Background())
		o.mu.Lock()
		op.value = value
		op.err = err
		if err == nil {
			state.lastGood = &goodValue[T]{value: value, at: startedAt, expiresAt: monoAt + ttl}
		}
		if state.pending == op {
			state.pending = nil
		}
		o.mu.Unlock()
		close(op.done)
	}()

	remaining := op.deadline - o.monotonic()
	if remaining > 0 {
		timer := time.NewTimer(remaining)
		defer timer.Stop()
		select {
		case <-op.done:
			return o.settlePending(key, op, startedAt)
		case <-timer.C:
		}
	}
	return o.unavailableFor(key, o.now(), "deadline")
}

func (o *sourceObserver[T]) settlePending(key string, op *pendingOp[T], startedAt time.Time) observedValue[T] {
	o.mu.Lock()
	defer o.mu.Unlock()
	state := o.states[key]
	if op.err == nil && o.monotonic() < op.deadline {
		return observedValue[T]{OK: true, Value: op.value, ObservedAt: op.startedAt}
	}
	cause := "deadline"
	if op.err != nil && o.monotonic() < op.deadline {
		cause = "rejected"
	}
	return o.unavailableLocked(state, startedAt, cause)
}

func (o *sourceObserver[T]) unavailableFor(key string, at time.Time, cause string) observedValue[T] {
	o.mu.Lock()
	defer o.mu.Unlock()
	state := o.states[key]
	if state == nil {
		state = &sourceState[T]{}
		o.states[key] = state
	}
	return o.unavailableLocked(state, at, cause)
}

type probeFacts struct {
	resources *bool
	workloads *bool
	packages  *bool
}
