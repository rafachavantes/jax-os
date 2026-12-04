package executions

import (
	"context"
	"encoding/json"
	"sync"
	"time"
)

type inspectionPass struct {
	key           string
	response      []InspectionRow
	err           error
	responded     bool
	responseReady chan struct{}
	settled       chan struct{}
}

// Coordinator holds ONE active native pass per server context.
type Coordinator struct {
	mu     sync.Mutex
	active *inspectionPass
}

func NewCoordinator() *Coordinator { return &Coordinator{} }

func selectorKey(selectors []InspectionSelector) string {
	encoded, _ := json.Marshal(selectors)
	return string(encoded)
}

// Inspect coalesces identical concurrent selector sets and falls back to a
// database-only answer for a differing set while a native pass is active.
func (c *Coordinator) Inspect(ctx context.Context, selectors []InspectionSelector, deps Deps) ([]InspectionRow, error) {
	bounded := selectors
	if len(bounded) > MaxInspectionSelectors {
		bounded = bounded[:MaxInspectionSelectors]
	}
	if len(bounded) == 0 {
		return []InspectionRow{}, nil
	}
	key := selectorKey(bounded)
	c.mu.Lock()
	if c.active != nil {
		active := c.active
		if active.key == key && !active.responded {
			c.mu.Unlock()
			select {
			case <-active.responseReady:
				return active.response, active.err
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		c.mu.Unlock()
		return databaseOnlyRows(ctx, bounded, deps), nil
	}
	pass := &inspectionPass{key: key, responseReady: make(chan struct{}), settled: make(chan struct{})}
	c.active = pass
	c.mu.Unlock()
	now := deps.Now
	if now == nil {
		now = time.Now
	}
	budget := deps.Budget
	if budget == nil {
		budget = NewInspectionBudget(4, 2*time.Second, now)
	}
	response, err := runPass(ctx, bounded, deps, budget)
	c.mu.Lock()
	pass.response = response
	pass.err = err
	pass.responded = true
	close(pass.responseReady)
	c.mu.Unlock()
	go func() {
		budget.Settled(context.Background())
		close(pass.settled)
		c.mu.Lock()
		if c.active == pass {
			c.active = nil
		}
		c.mu.Unlock()
	}()
	return response, err
}
