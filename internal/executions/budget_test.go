package executions

import (
	"context"
	"sync/atomic"
	"testing"
	"time"
)

func TestInspectionBudgetConcurrencyAndTimeout(t *testing.T) {
	var active int32
	var peak int32
	budget := NewInspectionBudget(2, 2*time.Second, time.Now)
	for i := 0; i < 6; i++ {
		_, _ = budget.Run(time.Now().Add(time.Second), 500*time.Millisecond, func() (any, error) {
			current := atomic.AddInt32(&active, 1)
			for {
				observed := atomic.LoadInt32(&peak)
				if current <= observed || atomic.CompareAndSwapInt32(&peak, observed, current) {
					break
				}
			}
			time.Sleep(20 * time.Millisecond)
			atomic.AddInt32(&active, -1)
			return nil, nil
		})
	}
	if peak > 2 {
		t.Fatalf("peak concurrency %d exceeded limit", peak)
	}
}

func TestInspectionBudgetKeepsSlotAfterTimeout(t *testing.T) {
	budget := NewInspectionBudget(1, time.Second, time.Now)
	_, err := budget.Run(time.Now().Add(time.Second), 10*time.Millisecond, func() (any, error) {
		time.Sleep(120 * time.Millisecond)
		return nil, nil
	})
	if !IsBudgetError(err) {
		t.Fatalf("expected timeout, got %v", err)
	}
	_, err = budget.Run(time.Now().Add(5*time.Millisecond), 5*time.Millisecond, func() (any, error) { return nil, nil })
	if !IsBudgetError(err) {
		t.Fatalf("timed-out operation must retain its slot, got %v", err)
	}
	time.Sleep(140 * time.Millisecond)
	if _, err := budget.Run(time.Now().Add(time.Second), time.Second, func() (any, error) { return "ok", nil }); err != nil {
		t.Fatalf("slot should be released after settle: %v", err)
	}
	budget.Settled(context.Background())
}

func TestInspectionBudgetScopeDeadline(t *testing.T) {
	budget := NewInspectionBudget(2, 2*time.Second, time.Now)
	scope := budget.Scope(30 * time.Millisecond)
	start := time.Now()
	_, err := scope.Run(time.Now().Add(time.Second), time.Second, func() (any, error) {
		time.Sleep(100 * time.Millisecond)
		return nil, nil
	})
	if !IsBudgetError(err) {
		t.Fatalf("expected scope timeout, got %v", err)
	}
	if time.Since(start) > 80*time.Millisecond {
		t.Fatalf("scope deadline not honored: %v", time.Since(start))
	}
	budget.Settled(context.Background())
}
