package executions

import (
	"context"
	"errors"
	"sync"
	"time"
)

// BudgetError classifies a budget refusal.
type BudgetError struct {
	Reason string // "deadline" | "timeout"
}

func (e *BudgetError) Error() string { return e.Reason }

func IsBudgetError(err error) bool {
	var budget *BudgetError
	return errors.As(err, &budget)
}

// InspectionBudget is one shared native-operation gate: a fixed in-flight
// maximum, per-operation timeouts and stop-starting-at-deadline. A timed-out
// operation keeps its slot until it actually finishes.
type InspectionBudget struct {
	limit    int
	total    time.Duration
	clock    func() time.Time
	deadline time.Time
	slots    chan struct{}
	pending  sync.WaitGroup
}

func NewInspectionBudget(limit int, total time.Duration, clock func() time.Time) *InspectionBudget {
	if clock == nil {
		clock = time.Now
	}
	if limit < 1 {
		limit = 1
	}
	return &InspectionBudget{
		limit: limit, total: total, clock: clock,
		deadline: clock().Add(total), slots: make(chan struct{}, limit),
	}
}

func (b *InspectionBudget) expired() bool { return !b.clock().Before(b.deadline) }

func (b *InspectionBudget) Expired() bool { return b.expired() }

func (b *InspectionBudget) Deadline() time.Time { return b.deadline }

func (b *InspectionBudget) RemainingMs() int64 { return b.remaining().Milliseconds() }

func (b *InspectionBudget) Check() error {
	if b.expired() {
		return &BudgetError{Reason: "deadline"}
	}
	return nil
}

func (b *InspectionBudget) remaining() time.Duration {
	left := b.deadline.Sub(b.clock())
	if left < 0 {
		return 0
	}
	return left
}

func (b *InspectionBudget) acquire(startDeadline time.Time) error {
	if b.expired() || !b.clock().Before(startDeadline) {
		return &BudgetError{Reason: "deadline"}
	}
	waitUntil := startDeadline
	if b.deadline.Before(waitUntil) {
		waitUntil = b.deadline
	}
	wait := waitUntil.Sub(b.clock())
	if wait < 0 {
		wait = 0
	}
	timer := time.NewTimer(wait)
	defer timer.Stop()
	select {
	case b.slots <- struct{}{}:
		if b.expired() || !b.clock().Before(startDeadline) {
			<-b.slots
			return &BudgetError{Reason: "deadline"}
		}
		return nil
	case <-timer.C:
		return &BudgetError{Reason: "deadline"}
	}
}

func (b *InspectionBudget) release() { <-b.slots }

type budgetResult struct {
	value any
	err   error
}

// Run executes one native operation under the budget. The slot is released only
// when the operation actually settles, even if the caller already timed out.
func (b *InspectionBudget) Run(startDeadline time.Time, timeout time.Duration, fn func() (any, error)) (any, error) {
	if err := b.acquire(startDeadline); err != nil {
		return nil, err
	}
	b.pending.Add(1)
	results := make(chan budgetResult, 1)
	go func() {
		defer b.pending.Done()
		defer b.release()
		value, err := fn()
		results <- budgetResult{value: value, err: err}
	}()
	effective := timeout
	if left := b.remaining(); effective > left {
		effective = left
	}
	if startLeft := startDeadline.Sub(b.clock()); effective > startLeft {
		effective = startLeft
	}
	if effective < 0 {
		effective = 0
	}
	timer := time.NewTimer(effective)
	defer timer.Stop()
	select {
	case result := <-results:
		return result.value, result.err
	case <-timer.C:
		return nil, &BudgetError{Reason: "timeout"}
	}
}

// Settled waits until every started native operation has actually finished.
func (b *InspectionBudget) Settled(ctx context.Context) {
	done := make(chan struct{})
	go func() {
		b.pending.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-ctx.Done():
	}
}

// BudgetLike is a scoped view over the same capacity pool.
type BudgetLike interface {
	Expired() bool
	RemainingMs() int64
	Deadline() time.Time
	Run(startDeadline time.Time, timeout time.Duration, fn func() (any, error)) (any, error)
	Check() error
}

func runBudgeted[T any](budget BudgetLike, timeout time.Duration, fn func() (T, error)) (T, error) {
	var zero T
	if budget == nil {
		return fn()
	}
	raw, err := budget.Run(budget.Deadline(), timeout, func() (any, error) {
		return fn()
	})
	if err != nil {
		return zero, err
	}
	value, _ := raw.(T)
	return value, nil
}

type scopedBudget struct {
	parent   *InspectionBudget
	deadline time.Time
}

func (b *InspectionBudget) Scope(total time.Duration) BudgetLike {
	return &scopedBudget{parent: b, deadline: b.clock().Add(total)}
}

func (s *scopedBudget) Deadline() time.Time {
	if s.parent.deadline.Before(s.deadline) {
		return s.parent.deadline
	}
	return s.deadline
}

func (s *scopedBudget) Expired() bool {
	return !s.parent.clock().Before(s.deadline) || s.parent.expired()
}

func (s *scopedBudget) RemainingMs() int64 {
	left := s.deadline.Sub(s.parent.clock())
	if parentLeft := s.parent.remaining(); parentLeft < left {
		left = parentLeft
	}
	if left < 0 {
		return 0
	}
	return left.Milliseconds()
}

func (s *scopedBudget) Run(startDeadline time.Time, timeout time.Duration, fn func() (any, error)) (any, error) {
	if s.Expired() {
		return nil, &BudgetError{Reason: "deadline"}
	}
	effectiveStart := startDeadline
	if s.deadline.Before(effectiveStart) {
		effectiveStart = s.deadline
	}
	effectiveTimeout := timeout
	if remaining := s.deadline.Sub(s.parent.clock()); effectiveTimeout > remaining {
		effectiveTimeout = remaining
	}
	return s.parent.Run(effectiveStart, effectiveTimeout, fn)
}

func (s *scopedBudget) Check() error {
	if s.Expired() {
		return &BudgetError{Reason: "deadline"}
	}
	return nil
}
