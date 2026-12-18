package agentsettings

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

func seedPublicationSettings(t *testing.T, paths Paths, operationID string) ([]byte, string) {
	t.Helper()
	reviewers, builders := validDraft()
	raw, revision, err := settingsDocument(reviewers, builders, operationID, nil)
	if err != nil {
		t.Fatal(err)
	}
	writeNative(t, paths.Settings, string(raw))
	return raw, revision
}

func requireNoPublicationWrites(t *testing.T, paths Paths, settingsRaw []byte) {
	t.Helper()
	got, err := os.ReadFile(paths.Settings)
	if err != nil || string(got) != string(settingsRaw) {
		t.Fatalf("settings changed: err=%v got=%q", err, got)
	}
	if _, err := os.Stat(paths.OpenCodeJSON); !os.IsNotExist(err) {
		t.Fatalf("native file should not exist: %v", err)
	}
	backups, err := filepath.Glob(paths.Settings + ".bak-*")
	if err != nil || len(backups) != 0 {
		t.Fatalf("unexpected backups: %#v %v", backups, err)
	}
}

func TestPublication(t *testing.T) {
	t.Run("publish native edit", func(t *testing.T) {
		paths := testPaths(t)
		_, seedRevision := seedPublicationSettings(t, paths, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
		pair, err := CurrentRevisionPair(paths)
		if err != nil {
			t.Fatal(err)
		}
		if pair.Settings != seedRevision {
			t.Fatalf("seed revision: got %s want %s", pair.Settings, seedRevision)
		}
		operationID := "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
		result, err := PublishOpenCodeCandidate(paths, "opencode.json", "{}\n", operationID, pair.Sources, pair.Settings)
		if err != nil {
			t.Fatal(err)
		}
		if result.Effect != "published" {
			t.Fatalf("effect: %#v", result)
		}
		persisted, err := ReadSettings(paths.Settings)
		if err != nil || persisted == nil {
			t.Fatalf("settings missing: %v", err)
		}
		if !reflect.DeepEqual(result.Settings, persisted) {
			t.Fatalf("returned settings differ from persisted: got %#v want %#v", result.Settings, persisted)
		}
		wantRevision := strings.ReplaceAll(operationID, "-", "")
		if persisted.Revision != wantRevision {
			t.Fatalf("persisted revision: got %s want %s", persisted.Revision, wantRevision)
		}
		if persisted.SourceRevisions.OpenCodeJSON != configedit.SHA256Hex([]byte("{}\n")) || persisted.SourceRevisions.OpenCodeJSONC != "absent" {
			t.Fatalf("source revisions: %#v", persisted.SourceRevisions)
		}
		wantEditorRevision := revisionOf(t, paths)
		if result.EditorRevision == nil || *result.EditorRevision != wantEditorRevision {
			t.Fatalf("editor revision: got %#v want %#v", result.EditorRevision, wantEditorRevision)
		}
		if raw, err := os.ReadFile(paths.OpenCodeJSON); err != nil || string(raw) != "{}\n" {
			t.Fatalf("native file: err=%v raw=%q", err, raw)
		}
	})

	t.Run("stale jsonc", func(t *testing.T) {
		paths := testPaths(t)
		seedRaw, _ := seedPublicationSettings(t, paths, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
		pair, err := CurrentRevisionPair(paths)
		if err != nil {
			t.Fatal(err)
		}
		pair.Sources["opencode.jsonc"] = strings.Repeat("0", 64)
		operationID := "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
		result, err := PublishOpenCodeCandidate(paths, "opencode.json", "{}\n", operationID, pair.Sources, pair.Settings)
		if err == nil || result != nil {
			t.Fatalf("expected stale refusal, result=%#v err=%v", result, err)
		}
		if code, _ := configedit.CodeOf(err); code != "agent-settings-source-changed" {
			t.Fatalf("unexpected code: %v", err)
		}
		requireNoPublicationWrites(t, paths, seedRaw)
	})

	t.Run("stale settings", func(t *testing.T) {
		paths := testPaths(t)
		seedRaw, _ := seedPublicationSettings(t, paths, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
		pair, err := CurrentRevisionPair(paths)
		if err != nil {
			t.Fatal(err)
		}
		expectedSettings := strings.Repeat("0", 32)
		if expectedSettings == pair.Settings {
			t.Fatal("stale settings must differ from current")
		}
		operationID := "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
		result, err := PublishOpenCodeCandidate(paths, "opencode.json", "{}\n", operationID, pair.Sources, expectedSettings)
		if err == nil || result != nil {
			t.Fatalf("expected stale refusal, result=%#v err=%v", result, err)
		}
		if code, _ := configedit.CodeOf(err); code != "agent-settings-source-changed" {
			t.Fatalf("unexpected code: %v", err)
		}
		requireNoPublicationWrites(t, paths, seedRaw)
	})

	for _, changed := range []string{"jsonc", "settings"} {
		t.Run("final check "+changed, func(t *testing.T) {
			paths := testPaths(t)
			claim, err := configedit.ClaimLock(paths.Lock)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = claim.Close() }()
			expected := revisionOf(t, paths)
			if changed == "jsonc" {
				writeNative(t, paths.OpenCodeJSONC, "{}\n")
			} else {
				seedPublicationSettings(t, paths, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
			}
			native := []configedit.FileCandidate{{Path: paths.OpenCodeJSON, Content: []byte("{}\n"), Cap: SourceCap}}
			result, err := publishUnderLock(paths, expected, "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb", native, nil, "")
			if code, _ := configedit.CodeOf(err); result != nil || code != "agent-settings-source-changed" {
				t.Fatalf("expected refusal after %s changed, got %#v, %v", changed, result, err)
			}
			if _, err := os.Stat(paths.OpenCodeJSON); !os.IsNotExist(err) {
				t.Fatalf("unexpected native publication: %v", err)
			}
		})
	}

	t.Run("missing settings with malformed source", func(t *testing.T) {
		paths := testPaths(t)
		malformed := "{not json"
		writeNative(t, paths.OpenCodeJSON, malformed)
		operationID := "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
		expectedSources := map[string]string{"opencode.json": "absent", "opencode.jsonc": "absent"}
		result, err := PublishOpenCodeCandidate(paths, "opencode.json", "{}\n", operationID, expectedSources, "absent")
		if err == nil || result != nil {
			t.Fatalf("expected refusal, result=%#v err=%v", result, err)
		}
		if code, _ := configedit.CodeOf(err); code != "agent-settings-source-changed" {
			t.Fatalf("unexpected code: %v", err)
		}
		if raw, readErr := os.ReadFile(paths.OpenCodeJSON); readErr != nil || string(raw) != malformed {
			t.Fatalf("malformed source changed: err=%v raw=%q", readErr, raw)
		}
	})

	t.Run("cache invalidation on publication attempts", func(t *testing.T) {
		t.Cleanup(func() { modelCatalogCache.Clear() })
		paths := testPaths(t)
		seedPublicationSettings(t, paths, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
		key := t.Name() + "-catalog"
		calls := 0
		compute := func(context.Context) (map[string]map[string]any, error) {
			calls++
			return map[string]map[string]any{}, nil
		}
		models, err := modelCatalogCache.GetOrCompute(context.Background(), key, compute)
		if err != nil || models == nil {
			t.Fatalf("prime: models=%#v err=%v", models, err)
		}
		if calls != 1 {
			t.Fatalf("prime calls: %d", calls)
		}
		models, err = modelCatalogCache.GetOrCompute(context.Background(), key, compute)
		if err != nil || models == nil {
			t.Fatalf("hit: models=%#v err=%v", models, err)
		}
		if calls != 1 {
			t.Fatalf("second call should hit: calls=%d", calls)
		}

		artifactID := "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
		writeNative(t, paths.Settings+".bak-"+artifactID, "older")
		revision := revisionOf(t, paths)
		result, err := RepublishSettings(paths, revision, artifactID)
		if err == nil || result != nil {
			t.Fatalf("expected staging failure, result=%#v err=%v", result, err)
		}
		if code, _ := configedit.CodeOf(err); code != "inventory-destination-exists" {
			t.Fatalf("unexpected code: %v", err)
		}
		models, err = modelCatalogCache.GetOrCompute(context.Background(), key, compute)
		if err != nil || models == nil {
			t.Fatalf("recompute: models=%#v err=%v", models, err)
		}
		if calls != 2 {
			t.Fatalf("cache should be invalidated after failed staging: calls=%d", calls)
		}

		stale := revision
		stale.Settings = strings.Repeat("0", 32)
		result, err = RepublishSettings(paths, stale, "cccccccc-cccc-4ccc-8ccc-cccccccccccc")
		if err == nil || result != nil {
			t.Fatalf("expected stale refusal, result=%#v err=%v", result, err)
		}
		if code, _ := configedit.CodeOf(err); code != "agent-settings-source-changed" {
			t.Fatalf("unexpected code: %v", err)
		}
		if _, err := modelCatalogCache.GetOrCompute(context.Background(), key, compute); err != nil {
			t.Fatal(err)
		}
		if calls != 2 {
			t.Fatalf("preflight refusal must leave cache warm: calls=%d", calls)
		}
	})

	t.Run("checkNativeSources", func(t *testing.T) {
		paths := testPaths(t)
		writeNative(t, paths.OpenCodeJSON, "{}\n")
		if err := os.Mkdir(paths.OpenCodeJSONC, 0o700); err != nil {
			t.Fatal(err)
		}
		err := checkNativeSources(paths, SourceRevisions{OpenCodeJSON: "stale", OpenCodeJSONC: "anything"})
		if err == nil {
			t.Fatal("expected stale refusal")
		}
		if code, _ := configedit.CodeOf(err); code != "agent-settings-source-changed" {
			t.Fatalf("unexpected code: %v", err)
		}
		err = checkNativeSources(paths, SourceRevisions{
			OpenCodeJSON:  configedit.SHA256Hex([]byte("{}\n")),
			OpenCodeJSONC: "anything",
		})
		if err == nil {
			t.Fatal("expected JSONC read error")
		}
		if code, _ := configedit.CodeOf(err); code != "agent-settings-not-file" {
			t.Fatalf("unexpected code: %v", err)
		}
	})

	t.Run("readPublishedSettings", func(t *testing.T) {
		paths := testPaths(t)
		if err := os.Mkdir(paths.OpenCodeJSON, 0o700); err != nil {
			t.Fatal(err)
		}
		result, err := readPublishedSettings(paths, "anything")
		if result != nil || err == nil {
			t.Fatalf("missing settings: result=%#v err=%v", result, err)
		}
		if code, _ := configedit.CodeOf(err); code != "activation-pending" {
			t.Fatalf("unexpected code: %v", err)
		}
		_, revision := seedPublicationSettings(t, paths, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
		result, err = readPublishedSettings(paths, "different")
		if result != nil || err == nil {
			t.Fatalf("mismatched revision: result=%#v err=%v", result, err)
		}
		if code, _ := configedit.CodeOf(err); code != "activation-pending" {
			t.Fatalf("unexpected code: %v", err)
		}
		result, err = readPublishedSettings(paths, revision)
		if result != nil || err == nil {
			t.Fatalf("source read error: result=%#v err=%v", result, err)
		}
		if code, _ := configedit.CodeOf(err); code != "agent-settings-not-file" {
			t.Fatalf("unexpected code: %v", err)
		}

		dirPaths := testPaths(t)
		if err := os.Mkdir(dirPaths.Settings, 0o700); err != nil {
			t.Fatal(err)
		}
		result, err = readPublishedSettings(dirPaths, "anything")
		if result != nil || err == nil {
			t.Fatalf("settings directory: result=%#v err=%v", result, err)
		}
		if code, _ := configedit.CodeOf(err); code != "agent-settings-not-file" {
			t.Fatalf("unexpected code: %v", err)
		}

		fresh := testPaths(t)
		seedPublicationSettings(t, fresh, "dddddddd-dddd-4ddd-8ddd-dddddddddddd")
		writeNative(t, fresh.OpenCodeJSON, "{\"a\":1}\n")
		seed, err := ReadSettings(fresh.Settings)
		if err != nil || seed == nil {
			t.Fatalf("seed settings: %v", err)
		}
		result, err = readPublishedSettings(fresh, seed.Revision)
		if err != nil || result == nil {
			t.Fatalf("readback: result=%#v err=%v", result, err)
		}
		if result.Effect != "published" || !reflect.DeepEqual(result.Settings, seed) {
			t.Fatalf("readback result: %#v", result)
		}
		if result.EditorRevision == nil || result.EditorRevision.Settings != seed.Revision {
			t.Fatalf("readback revision: %#v", result.EditorRevision)
		}
		if result.EditorRevision.Sources.OpenCodeJSON != configedit.SHA256Hex([]byte("{\"a\":1}\n")) || result.EditorRevision.Sources.OpenCodeJSONC != "absent" {
			t.Fatalf("readback tokens: %#v", result.EditorRevision.Sources)
		}
		writeNative(t, fresh.OpenCodeJSON, "{\"a\":2}\n")
		result, err = readPublishedSettings(fresh, seed.Revision)
		if err != nil || result == nil {
			t.Fatalf("second readback: result=%#v err=%v", result, err)
		}
		if !reflect.DeepEqual(result.Settings, seed) {
			t.Fatalf("second readback settings: %#v", result.Settings)
		}
		if result.EditorRevision == nil || result.EditorRevision.Settings != seed.Revision ||
			result.EditorRevision.Sources.OpenCodeJSON != configedit.SHA256Hex([]byte("{\"a\":2}\n")) ||
			result.EditorRevision.Sources.OpenCodeJSONC != "absent" {
			t.Fatalf("second readback revision: %#v", result.EditorRevision)
		}
	})
}
