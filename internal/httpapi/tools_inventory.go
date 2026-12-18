package httpapi

import (
	"context"
	"errors"
	"net/http"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/inventory"
)

const inventoryBodyCap = 16 * 1024

func (s *Server) inventoryRoots() inventory.Roots {
	return inventory.DefaultRoots(s.opts.UserHome, s.opts.JaxosHome)
}

func (s *Server) restoreManagedCapabilities(ctx context.Context, data *inventory.Data) error {
	for name, bucket := range data.Executors {
		if !bucket.OK {
			continue
		}
		for i := range bucket.Items {
			item := &bucket.Items[i]
			if item.Kind != inventory.KindSkill || item.State != "disabled" {
				continue
			}
			if enable, ok := item.Capabilities["enable"]; ok && enable.Available {
				continue
			}
			provenance, err := db.FindRestorationProvenance(ctx, s.opts.DB.Reader(), item.ID)
			if err != nil {
				return err
			}
			if provenance != nil {
				item.Capabilities["enable"] = inventory.Capability{Available: true}
			}
		}
		data.Executors[name] = bucket
	}
	return nil
}

func (s *Server) joinInventoryOperations(ctx context.Context, data *inventory.Data) error {
	unresolved, err := db.ListUnresolvedInventoryOperations(ctx, s.opts.DB.Reader())
	if err != nil {
		return err
	}
	byItem := map[string]*db.InventoryOperationView{}
	order := []string{}
	for i := range unresolved {
		op := &unresolved[i]
		if op.ItemID == "" {
			continue
		}
		if _, exists := byItem[op.ItemID]; !exists {
			byItem[op.ItemID] = op
			order = append(order, op.ItemID)
		}
	}
	recovery := []inventory.Recovery{}
	for _, itemID := range order {
		op := byItem[itemID]
		binding := inventory.ItemOperation{
			OperationID: op.OperationID, Change: op.Change, Stage: op.Stage, Effect: op.Effect,
		}
		if op.Executor == nil || *op.Executor == "" {
			binding.Unavailable = true
			recovery = append(recovery, inventory.Recovery{ItemOperation: binding, ItemID: itemID})
			continue
		}
		executor := *op.Executor
		bucket, ok := data.Executors[executor]
		if !ok || !bucket.OK {
			binding.Unavailable = true
			binding.Executor = op.Executor
			recovery = append(recovery, inventory.Recovery{ItemOperation: binding, ItemID: itemID})
			continue
		}
		found := false
		for i := range bucket.Items {
			if bucket.Items[i].ID != itemID {
				continue
			}
			bindingCopy := binding
			bindingCopy.Executor = op.Executor
			bucket.Items[i].Operation = &bindingCopy
			data.Executors[executor] = bucket
			found = true
			break
		}
		if !found {
			binding.Executor = op.Executor
			recovery = append(recovery, inventory.Recovery{ItemOperation: binding, ItemID: itemID})
		}
	}
	data.Recovery = recovery
	return nil
}

func (s *Server) inventorySnapshot(ctx context.Context) (*inventory.Data, error) {
	data := inventory.Snapshot(s.inventoryRoots())
	if err := s.restoreManagedCapabilities(ctx, &data); err != nil {
		return nil, err
	}
	if err := s.joinInventoryOperations(ctx, &data); err != nil {
		return nil, err
	}
	return &data, nil
}

func (s *Server) handleToolsGet(w http.ResponseWriter, r *http.Request) {
	data, err := s.inventorySnapshot(r.Context())
	if err != nil {
		writeErr(w, http.StatusOK, err.Error())
		return
	}
	projected := inventory.ProjectTools(*data, s.opts.UserHome)
	writeOK(w, map[string]any{
		"executors": data.Executors,
		"recovery":  data.Recovery,
		"claude":    projected.Claude,
		"codex":     projected.Codex,
		"opencode":  projected.OpenCode,
		"agy":       projected.Agy,
	})
}

func (s *Server) handleInventoryGet(w http.ResponseWriter, r *http.Request) {
	if r.URL.Query().Has("operation") {
		operationID := r.URL.Query().Get("operation")
		if !inventory.CheckUUID(operationID) {
			writeErr(w, http.StatusBadRequest, "invalid operation")
			return
		}
		view, err := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
		if err != nil {
			writeErr(w, http.StatusOK, err.Error())
			return
		}
		if view == nil {
			writeErr(w, http.StatusNotFound, "operation unknown")
			return
		}
		writeOK(w, view)
		return
	}
	data, err := s.inventorySnapshot(r.Context())
	if err != nil {
		writeErr(w, http.StatusOK, err.Error())
		return
	}
	writeOK(w, *data)
}

func isInventoryChange(value string) (inventory.Change, bool) {
	for _, change := range inventory.Changes {
		if string(change) == value {
			return change, true
		}
	}
	return "", false
}

func pairFromValue(value any) (*inventory.RevisionPair, bool) {
	obj, ok := value.(map[string]any)
	if !ok {
		return nil, false
	}
	settings, ok := obj["settings"].(string)
	if !ok {
		return nil, false
	}
	sources := map[string]string{}
	if raw, ok := obj["sources"].(map[string]any); ok {
		for key, item := range raw {
			if text, ok := item.(string); ok {
				sources[key] = text
			}
		}
	}
	return &inventory.RevisionPair{Settings: settings, Sources: sources}, true
}

func pairFromPayload(payload map[string]any, key string) (*inventory.RevisionPair, bool) {
	value, ok := payload[key]
	if !ok {
		return nil, false
	}
	return pairFromValue(value)
}

func toDBPair(pair *inventory.RevisionPair) *db.InventoryRevisionPair {
	if pair == nil {
		return nil
	}
	return &db.InventoryRevisionPair{Settings: pair.Settings, Sources: pair.Sources}
}

func sameSources(a, b map[string]string) bool {
	for key, value := range a {
		if b[key] != value {
			return false
		}
	}
	for key, value := range b {
		if a[key] != value {
			return false
		}
	}
	return true
}

func previewBody(preview *inventory.PreviewData) map[string]any {
	return map[string]any{
		"itemId": preview.ItemID, "change": preview.Change, "revision": preview.Revision,
		"targets": preview.Targets, "effect": preview.Effect, "recovery": preview.Recovery,
		"requiresNewSession": preview.RequiresNewSession,
	}
}

func (s *Server) handleInventoryPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	body, message := decodeBodyMap(r, inventoryBodyCap)
	if message != "" {
		writeJSON(w, http.StatusBadRequest, core.ErrEnvelope(message))
		return
	}
	action, _ := body["action"].(string)
	roots := s.inventoryRoots()
	switch action {
	case "preview":
		if !keysOk(body, []string{"action", "itemId", "change"}) {
			inventoryInvalid(w)
			return
		}
		itemID, _ := body["itemId"].(string)
		changeText, _ := body["change"].(string)
		change, changeOK := isInventoryChange(changeText)
		if !isInventoryHex(itemID) || !changeOK {
			inventoryInvalid(w)
			return
		}
		var provenance any
		if change == inventory.ChangeEnable {
			value, err := db.FindRestorationProvenance(r.Context(), s.opts.DB.Reader(), itemID)
			if err != nil {
				writeErr(w, http.StatusOK, err.Error())
				return
			}
			provenance = value
		}
		preview, err := inventory.Preview(roots, itemID, change, provenance)
		if err != nil {
			writeErr(w, http.StatusOK, err.Error())
			return
		}
		writeOK(w, previewBody(preview))
	case "apply":
		if !keysOk(body, []string{"action", "itemId", "change", "expectedRevision", "operationId"}) {
			inventoryInvalid(w)
			return
		}
		itemID, _ := body["itemId"].(string)
		changeText, _ := body["change"].(string)
		change, changeOK := isInventoryChange(changeText)
		expectedRevision, _ := body["expectedRevision"].(string)
		operationID, _ := body["operationId"].(string)
		if !isInventoryHex(itemID) || !changeOK || !isInventoryHex(expectedRevision) || !inventory.CheckUUID(operationID) {
			inventoryInvalid(w)
			return
		}
		existing, err := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
		if err != nil {
			writeErr(w, http.StatusOK, err.Error())
			return
		}
		if existing != nil {
			writeOK(w, existing)
			return
		}
		var provenance any
		if change == inventory.ChangeEnable {
			value, err := db.FindRestorationProvenance(r.Context(), s.opts.DB.Reader(), itemID)
			if err != nil {
				writeErr(w, http.StatusOK, err.Error())
				return
			}
			provenance = value
		}
		preparation, err := inventory.Prepare(roots, itemID, change, expectedRevision, provenance, operationID)
		if err != nil {
			status := http.StatusConflict
			var rejected *db.MutationRejectedError
			if errors.As(err, &rejected) && rejected.Status != 0 {
				status = rejected.Status
			}
			writeJSON(w, status, map[string]any{"ok": false, "error": err.Error(), "effect": "not-applied"})
			return
		}
		reservationID := configedit.NewUUID()
		out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
			"ts": core.FormatTS(s.opts.Now()), "kind": db.InventoryKind,
			"operationId": operationID, "itemId": itemID, "change": string(change),
			"revision": expectedRevision, "reservationId": reservationID,
		}, func() (map[string]any, error) {
			var candidate *string
			if preparation.CandidateDigest != "" {
				value := preparation.CandidateDigest
				candidate = &value
			}
			effectiveProvenance := preparation.Provenance
			if effectiveProvenance == nil {
				effectiveProvenance = provenance
			}
			if err := db.PrepareInventoryOperation(r.Context(), s.opts.DB.Writer(), db.PrepareInventoryOpInput{
				ReservationID: reservationID, OperationID: operationID, ItemID: itemID,
				Change: string(change), BeforeDigest: preparation.BeforeDigest, CandidateDigest: candidate,
				Provenance:        effectiveProvenance,
				SettingsExpected:  toDBPair(preparation.SettingsExpected),
				SettingsCandidate: toDBPair(preparation.SettingsCandidate),
				Executor:          stringPtr(string(preparation.Executor)), Selector: stringPtr(preparation.Selector),
				Target: stringPtr(preparation.Target),
			}); err != nil {
				return nil, err
			}
			return inventory.Apply(roots, itemID, change, expectedRevision, operationID, effectiveProvenance)
		}, func(value map[string]any) map[string]any {
			return map[string]any{"effect": value["effect"]}
		}, func() map[string]any { return map[string]any{} }, s.opts.Now())
		if out.OK {
			value := out.Value
			if value == nil {
				value = map[string]any{}
			}
			effect, _ := value["effect"].(string)
			candidateDigest, _ := value["candidateDigest"].(string)
			settingsCandidate, ok := pairFromValue(value["editor_revision"])
			if !ok {
				settingsCandidate = preparation.SettingsCandidate
			}
			requiresNewSession, hasRequires := value["requiresNewSession"].(bool)
			stage := "applied"
			if effect == "activation-pending" {
				stage = "activation-pending"
			}
			extra := map[string]any{"effect": effect, "settingsCandidate": settingsCandidate}
			if candidateDigest != "" {
				extra["candidateDigest"] = candidateDigest
			} else if preparation.CandidateDigest != "" {
				extra["candidateDigest"] = preparation.CandidateDigest
			}
			if hasRequires {
				extra["requiresNewSession"] = requiresNewSession
			}
			if err := db.RecordInventoryStage(r.Context(), s.opts.DB.Writer(), operationID, stage, extra); err != nil {
				writeErr(w, http.StatusOK, err.Error())
				return
			}
			if value["provenance"] != nil {
				_ = db.AttachInventoryProvenance(r.Context(), s.opts.DB.Writer(), operationID, value["provenance"])
			}
			data := map[string]any{"operationId": operationID}
			for key, item := range value {
				data[key] = item
			}
			writeOK(w, data)
			return
		}
		effect := string(out.Effect)
		stage := "not-applied"
		switch effect {
		case "unconfirmed":
			stage = "unconfirmed"
		case "applied", "published":
			stage = "audit-pending"
		}
		_ = db.RecordInventoryStage(r.Context(), s.opts.DB.Writer(), operationID, stage, map[string]any{"effect": effect})
		status := out.Status
		if status == 0 {
			status = http.StatusInternalServerError
		}
		failure := map[string]any{
			"ok": false, "code": out.Code, "effect": out.Effect, "audit": out.Audit,
			"error": out.Error, "status": out.Status,
		}
		if out.Value != nil {
			failure["data"] = out.Value
		}
		writeJSON(w, status, failure)
	case "recheck":
		if !keysOk(body, []string{"action", "operationId"}) {
			inventoryInvalid(w)
			return
		}
		operationID, _ := body["operationId"].(string)
		if !inventory.CheckUUID(operationID) {
			inventoryInvalid(w)
			return
		}
		row, err := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
		if err != nil {
			writeErr(w, http.StatusOK, err.Error())
			return
		}
		if row == nil {
			writeErr(w, http.StatusNotFound, "operation unknown")
			return
		}
		payload, err := db.ReadInventoryOperationPayload(r.Context(), s.opts.DB.Reader(), operationID)
		if err != nil {
			writeErr(w, http.StatusOK, err.Error())
			return
		}
		if settled, _ := payload["settled"].(bool); settled {
			writeOK(w, row)
			return
		}
		before, _ := payload["beforeDigest"].(string)
		candidate, _ := payload["candidateDigest"].(string)
		settingsCandidate, _ := pairFromPayload(payload, "settingsCandidate")
		var executor *inventory.Executor
		if text, ok := payload["executor"].(string); ok && text != "" {
			value := inventory.Executor(text)
			executor = &value
		}
		current, err := inventory.Revision(roots, row.ItemID, executor)
		if err != nil {
			_ = db.RecordInventoryStage(r.Context(), s.opts.DB.Writer(), operationID, "unconfirmed", map[string]any{"effect": "unconfirmed"})
			persisted, _ := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
			if persisted != nil {
				writeOK(w, persisted)
			} else {
				writeOK(w, row)
			}
			return
		}
		if candidate != "" && current.Revision == candidate {
			if settingsCandidate != nil && current.Settings != nil && !sameSources(current.Settings.Sources, settingsCandidate.Sources) {
				_ = db.RecordInventoryStage(r.Context(), s.opts.DB.Writer(), operationID, "activation-pending", map[string]any{"effect": "activation-pending"})
				persisted, _ := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
				writeOK(w, persisted)
				return
			}
			_ = db.FinalizeInventoryOperation(r.Context(), s.opts.DB.Writer(), operationID, true, "done", nil, map[string]any{"stage": "applied"})
			persisted, _ := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
			writeOK(w, persisted)
			return
		}
		if before != "" && current.Revision == before {
			message := "native state unchanged since the attempt"
			_ = db.FinalizeInventoryOperation(r.Context(), s.opts.DB.Writer(), operationID, false, "abandoned", &message, map[string]any{"stage": "not-applied"})
			persisted, _ := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
			writeOK(w, persisted)
			return
		}
		message := "native state does not match the recorded candidate"
		_ = db.FinalizeInventoryOperation(r.Context(), s.opts.DB.Writer(), operationID, false, "failed", &message, map[string]any{"stage": "conflict"})
		persisted, _ := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
		writeOK(w, persisted)
	case "preview-reconcile":
		if !keysOk(body, []string{"action", "operationId"}) {
			inventoryInvalid(w)
			return
		}
		operationID, _ := body["operationId"].(string)
		if !inventory.CheckUUID(operationID) {
			inventoryInvalid(w)
			return
		}
		row, err := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
		if err != nil {
			writeErr(w, http.StatusOK, err.Error())
			return
		}
		if row == nil {
			writeErr(w, http.StatusNotFound, "operation unknown")
			return
		}
		if row.Stage != "activation-pending" {
			writeErr(w, http.StatusConflict, "operation is not a partial publication")
			return
		}
		payload, err := db.ReadInventoryOperationPayload(r.Context(), s.opts.DB.Reader(), operationID)
		if err != nil {
			writeErr(w, http.StatusOK, err.Error())
			return
		}
		candidate, candidateOK := pairFromPayload(payload, "settingsCandidate")
		_, recordedOK := pairFromPayload(payload, "settingsExpected")
		candidateDigest, digestOK := payload["candidateDigest"].(string)
		if !candidateOK || !recordedOK || !digestOK {
			writeErr(w, http.StatusConflict, "operation has no recorded publication revision")
			return
		}
		var executor *inventory.Executor
		if text, ok := payload["executor"].(string); ok && text != "" {
			value := inventory.Executor(text)
			executor = &value
		}
		current, err := inventory.Revision(roots, row.ItemID, executor)
		if err != nil {
			writeErr(w, http.StatusConflict, "operation source is unavailable")
			return
		}
		nativeOK := current.Revision == candidateDigest
		if candidateDigest == "absent" {
			nativeOK = current.Revision == "absent"
		}
		if !nativeOK {
			writeErr(w, http.StatusConflict, "native state changed since the operation")
			return
		}
		confirmation := inventory.ReconcileConfirmation(candidateDigest, candidate.Sources)
		writeOK(w, map[string]any{
			"operationId": operationID, "itemId": row.ItemID, "change": row.Change, "stage": row.Stage,
			"revision": confirmation, "effect": "settings-only", "settingsOnly": true, "requiresNewSession": false,
		})
	case "reconcile":
		if !keysOk(body, []string{"action", "operationId", "expectedRevision"}) {
			inventoryInvalid(w)
			return
		}
		operationID, _ := body["operationId"].(string)
		expectedRevision, _ := body["expectedRevision"].(string)
		if !inventory.CheckUUID(operationID) || !isInventoryHex(expectedRevision) {
			inventoryInvalid(w)
			return
		}
		row, err := db.ReadInventoryOperation(r.Context(), s.opts.DB.Reader(), operationID)
		if err != nil {
			writeErr(w, http.StatusOK, err.Error())
			return
		}
		if row == nil {
			writeErr(w, http.StatusNotFound, "operation unknown")
			return
		}
		if row.Stage != "activation-pending" {
			writeErr(w, http.StatusConflict, "operation is not a partial publication")
			return
		}
		payload, err := db.ReadInventoryOperationPayload(r.Context(), s.opts.DB.Reader(), operationID)
		if err != nil {
			writeErr(w, http.StatusOK, err.Error())
			return
		}
		recorded, recordedOK := pairFromPayload(payload, "settingsExpected")
		candidate, candidateOK := pairFromPayload(payload, "settingsCandidate")
		candidateDigest, digestOK := payload["candidateDigest"].(string)
		if !recordedOK || !candidateOK || !digestOK {
			writeErr(w, http.StatusConflict, "operation has no recorded publication revision")
			return
		}
		if expectedRevision != inventory.ReconcileConfirmation(candidateDigest, candidate.Sources) {
			writeErr(w, http.StatusConflict, "native state changed since the operation")
			return
		}
		expected := inventory.RevisionPair{Settings: recorded.Settings, Sources: candidate.Sources}
		data, err := inventory.Reconcile(roots, expected, operationID)
		if err != nil {
			var rejected *db.MutationRejectedError
			if errors.As(err, &rejected) && rejected.Status != 0 {
				writeErr(w, rejected.Status, err.Error())
			} else {
				writeErr(w, http.StatusOK, err.Error())
			}
			return
		}
		_ = db.RecordInventoryStage(r.Context(), s.opts.DB.Writer(), operationID, "applied", map[string]any{"effect": "published"})
		writeOK(w, data)
	default:
		inventoryInvalid(w)
	}
}

func inventoryInvalid(w http.ResponseWriter) {
	writeJSON(w, http.StatusBadRequest, core.ErrEnvelope("invalid payload"))
}

func isInventoryHex(value string) bool {
	if len(value) != 64 {
		return false
	}
	for _, r := range value {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return false
		}
	}
	return true
}

func stringPtr(value string) *string {
	if value == "" {
		return nil
	}
	return &value
}
