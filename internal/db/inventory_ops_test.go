package db

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

func openInventoryTestDB(t *testing.T) *DbHandle {
	t.Helper()
	db, err := OpenInMemory(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func reservation(t *testing.T, db *DbHandle, operationID, reservationID, itemID, change string) {
	t.Helper()
	_, err := InsertMutation(context.Background(), db.Writer(), MutationEntry{
		"ts": "2026-01-01T00:00:00Z", "kind": InventoryKind,
		"operationId": operationID, "reservationId": reservationID,
		"itemId": itemID, "change": change, "outcome": "pending",
	}, time.Now())
	if err != nil {
		t.Fatal(err)
	}
}

func TestPrepareInventoryOperationValidation(t *testing.T) {
	db := openInventoryTestDB(t)
	ctx := context.Background()
	base := PrepareInventoryOpInput{
		ReservationID: "missing", OperationID: "op", ItemID: "item", Change: "disable", BeforeDigest: strings.Repeat("a", 64),
	}
	err := PrepareInventoryOperation(ctx, db.Writer(), base)
	var rejected *MutationRejectedError
	if !errors.As(err, &rejected) || rejected.Status != 200 {
		t.Fatalf("expected 200 missing reservation, got %v", err)
	}

	reservation(t, db, "op", "res-1", "item", "disable")
	base.ReservationID = "res-1"
	if err := PrepareInventoryOperation(ctx, db.Writer(), base); err != nil {
		t.Fatal(err)
	}
	view, err := ReadInventoryOperation(ctx, db.Reader(), "op")
	if err != nil || view == nil {
		t.Fatalf("view: %#v %v", view, err)
	}
	if view.Stage != "pending" || view.ItemID != "item" {
		t.Fatalf("view: %#v", view)
	}
	if err := PrepareInventoryOperation(ctx, db.Writer(), base); err == nil || !errors.As(err, &rejected) || rejected.Status != 409 {
		t.Fatalf("expected already-prepared 409, got %v", err)
	}

	reservation(t, db, "op-2", "res-2", "item", "enable")
	second := base
	second.ReservationID = "res-2"
	second.OperationID = "op-2"
	second.Change = "enable"
	err = PrepareInventoryOperation(ctx, db.Writer(), second)
	if err == nil || !errors.As(err, &rejected) || rejected.Status != 409 {
		t.Fatalf("expected per-item pending 409, got %v", err)
	}

	observe, err := ReadInventoryOperationPayload(ctx, db.Reader(), "op")
	if err != nil || observe["prepared"] != true {
		t.Fatalf("payload: %#v %v", observe, err)
	}
}

func TestInventoryProvenanceCapAndLifecycle(t *testing.T) {
	db := openInventoryTestDB(t)
	ctx := context.Background()
	reservation(t, db, "op", "res", "item", "disable")
	big := map[string]any{"blob": strings.Repeat("x", ProvenanceCap)}
	err := PrepareInventoryOperation(ctx, db.Writer(), PrepareInventoryOpInput{
		ReservationID: "res", OperationID: "op", ItemID: "item", Change: "disable",
		BeforeDigest: strings.Repeat("a", 64), Provenance: big,
	})
	var rejected *MutationRejectedError
	if err == nil || !errors.As(err, &rejected) || rejected.Status != 200 {
		t.Fatalf("expected provenance cap refusal, got %v", err)
	}
	if err := PrepareInventoryOperation(ctx, db.Writer(), PrepareInventoryOpInput{
		ReservationID: "res", OperationID: "op", ItemID: "item", Change: "disable",
		BeforeDigest: strings.Repeat("a", 64), Provenance: map[string]any{"selector": "item"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := RecordInventoryStage(ctx, db.Writer(), "op", "activation-pending", map[string]any{"effect": "activation-pending"}); err != nil {
		t.Fatal(err)
	}
	view, _ := ReadInventoryOperation(ctx, db.Reader(), "op")
	if view.Stage != "activation-pending" || view.Effect == nil || *view.Effect != "activation-pending" {
		t.Fatalf("stage: %#v", view)
	}
	unresolved, err := ListUnresolvedInventoryOperations(ctx, db.Reader())
	if err != nil || len(unresolved) != 1 {
		t.Fatalf("unresolved: %#v %v", unresolved, err)
	}
	if err := FinalizeInventoryOperation(ctx, db.Writer(), "op", true, "done", nil, map[string]any{"stage": "applied"}); err != nil {
		t.Fatal(err)
	}
	provenance, err := FindRestorationProvenance(ctx, db.Reader(), "item")
	if err != nil || provenance == nil {
		t.Fatalf("provenance: %#v %v", provenance, err)
	}
	view, _ = ReadInventoryOperation(ctx, db.Reader(), "op")
	if view.OK == nil || !*view.OK || view.Stage != "applied" {
		t.Fatalf("final view: %#v", view)
	}
	// idempotent on a settled row
	if err := FinalizeInventoryOperation(ctx, db.Writer(), "op", false, "failed", nil, map[string]any{"stage": "conflict"}); err != nil {
		t.Fatal(err)
	}
	view, _ = ReadInventoryOperation(ctx, db.Reader(), "op")
	if view.OK == nil || !*view.OK {
		t.Fatalf("settled row overwritten: %#v", view)
	}
	if err := FinalizeInventoryOperation(ctx, db.Writer(), "unknown", true, "done", nil, nil); err == nil {
		t.Fatal("expected 404 for unknown op")
	} else if !errors.As(err, &rejected) || rejected.Status != 404 {
		t.Fatalf("expected 404, got %v", err)
	}
}
