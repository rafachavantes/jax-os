package executions

import (
	"context"
	"net/url"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestParseInspectionSelectors(t *testing.T) {
	u := mustParseURL(t, "/api/executions/inspection?r=proj%7C111111111111%7C5&r=other%7C222222222222%7C")
	selectors, message := ParseInspectionSelectors(u)
	if message != "" || len(selectors) != 2 {
		t.Fatalf("unexpected parse %+v %q", selectors, message)
	}
	if selectors[0].StartEventID == nil || *selectors[0].StartEventID != 5 || selectors[1].StartEventID != nil {
		t.Fatalf("unexpected selectors %+v", selectors)
	}
	if _, message := ParseInspectionSelectors(mustParseURL(t, "/api/executions/inspection?x=1")); message != "invalid selector" {
		t.Fatalf("unexpected %q", message)
	}
	if _, message := ParseInspectionSelectors(mustParseURL(t, "/api/executions/inspection?r=bad")); message != "invalid selector" {
		t.Fatalf("unexpected %q", message)
	}
	tooMany := "r=a&"
	for i := 0; i < 21; i++ {
		tooMany += "r=proj%7C111111111111%7C&"
	}
	if _, message := ParseInspectionSelectors(mustParseURL(t, "/api/executions/inspection?"+tooMany)); message != "too many selectors" {
		t.Fatalf("unexpected %q", message)
	}
}

func mustParseURL(t *testing.T, raw string) *url.URL {
	t.Helper()
	parsed, err := url.Parse("http://127.0.0.1" + raw)
	if err != nil {
		t.Fatal(err)
	}
	return parsed
}

func inspectionState(destination, runID string, startID int64) CurrentState {
	start := startID
	return CurrentState{
		Destination: destination, RunID: runID, StartEventID: &start,
		Row: &CurrentRow{Outcome: "open"},
	}
}

func TestCoordinatorRefreshNeeded(t *testing.T) {
	coordinator := NewCoordinator()
	lookup := func(_ context.Context, selectors []InspectionSelector) []CurrentState {
		out := make([]CurrentState, 0, len(selectors))
		for _, selector := range selectors {
			start := int64(99)
			out = append(out, CurrentState{Destination: selector.Destination, RunID: selector.RunID, StartEventID: &start, Row: &CurrentRow{Outcome: "open"}})
		}
		return out
	}
	selector := InspectionSelector{Destination: "proj", RunID: "111111111111", StartEventID: intPtr64(5)}
	rows, err := coordinator.Inspect(context.Background(), []InspectionSelector{selector}, Deps{
		Now: time.Now, ReposRoot: t.TempDir(), CurrentLookup: lookup,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 1 || !rows[0].RefreshNeeded {
		t.Fatalf("expected refreshNeeded, got %+v", rows)
	}
	if rows[0].Observation.Status != "not-checked" {
		t.Fatalf("refreshNeeded must suppress worker observation")
	}
}

func TestCoordinatorDatabaseOnlyFallback(t *testing.T) {
	coordinator := NewCoordinator()
	block := make(chan struct{})
	release := make(chan struct{})
	var calls int32
	lookup := func(_ context.Context, selectors []InspectionSelector) []CurrentState {
		if atomic.AddInt32(&calls, 1) == 1 {
			close(block)
			<-release
		}
		out := make([]CurrentState, 0, len(selectors))
		for _, selector := range selectors {
			out = append(out, inspectionState(selector.Destination, selector.RunID, 1))
		}
		return out
	}
	deps := Deps{Now: time.Now, ReposRoot: t.TempDir(), CurrentLookup: lookup}
	first := []InspectionSelector{{Destination: "proj", RunID: "111111111111"}}
	go func() {
		_, _ = coordinator.Inspect(context.Background(), first, deps)
	}()
	<-block
	second := []InspectionSelector{{Destination: "proj", RunID: "222222222222"}}
	rows, err := coordinator.Inspect(context.Background(), second, deps)
	if err != nil {
		t.Fatal(err)
	}
	if rows[0].ArtifactsChecked || rows[0].Observation.Status != "not-checked" {
		t.Fatalf("expected database-only fallback, got %+v", rows[0])
	}
	close(release)
}

func TestCoordinatorConcurrentSameSelectorCoalesce(t *testing.T) {
	coordinator := NewCoordinator()
	root := t.TempDir()
	lookup := func(_ context.Context, selectors []InspectionSelector) []CurrentState {
		time.Sleep(5 * time.Millisecond)
		out := make([]CurrentState, 0, len(selectors))
		for _, selector := range selectors {
			out = append(out, inspectionState(selector.Destination, selector.RunID, 1))
		}
		return out
	}
	sel := []InspectionSelector{{Destination: "proj", RunID: "111111111111", StartEventID: intPtr64(1)}}
	for round := 0; round < 8; round++ {
		var wg sync.WaitGroup
		for g := 0; g < 16; g++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				if idx%3 == 0 {
					time.Sleep(time.Duration(idx%7) * time.Millisecond)
				}
				rows, err := coordinator.Inspect(context.Background(), sel, Deps{
					Now: time.Now, ReposRoot: root, CurrentLookup: lookup,
					Tmux: func(context.Context) (string, error) { return "", nil },
				})
				if err != nil {
					t.Errorf("unexpected error: %v", err)
					return
				}
				if len(rows) != 1 || rows[0].RunID != "111111111111" {
					t.Errorf("unexpected rows: %+v", rows)
				}
			}(g)
		}
		wg.Wait()
	}
}
