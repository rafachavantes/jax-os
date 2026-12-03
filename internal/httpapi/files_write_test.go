package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"mime/multipart"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/files"
)

func shaHex(content string) string {
	sum := sha256.Sum256([]byte(content))
	return hex.EncodeToString(sum[:])
}

func postJSON(t *testing.T, env *testEnv, path string, payload map[string]any, headers map[string]string) map[string]any {
	t.Helper()
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	return decodeBody(t, env.do(t, "POST", path, string(raw), headers))
}

func mutationRows(t *testing.T, env *testEnv, kind string) []map[string]any {
	t.Helper()
	rows := []map[string]any{}
	env.write(t, func(tx *db.Tx) error {
		result, err := tx.QueryContext(context.Background(), "SELECT payload FROM mutations WHERE kind = ? ORDER BY id", kind)
		if err != nil {
			return err
		}
		defer func() { _ = result.Close() }()
		for result.Next() {
			var raw string
			if err := result.Scan(&raw); err != nil {
				return err
			}
			var payload map[string]any
			if err := json.Unmarshal([]byte(raw), &payload); err != nil {
				return err
			}
			rows = append(rows, payload)
		}
		return result.Err()
	})
	return rows
}

func TestFilesWriteRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "file.txt"), "old")
	writeRepoFile(t, filepath.Join(repos, "real.txt"), "real")
	if err := os.Symlink(filepath.Join(repos, "real.txt"), filepath.Join(repos, "link.txt")); err != nil {
		t.Fatal(err)
	}

	body := postJSON(t, env, "/api/files/write", map[string]any{
		"root": "repos", "rel": "file.txt", "content": "new", "baseHash": shaHex("old"),
	}, nil)
	if body["ok"] != true || body["hash"] != shaHex("new") {
		t.Fatalf("write = %v", body)
	}
	data, err := os.ReadFile(filepath.Join(repos, "file.txt"))
	if err != nil || string(data) != "new" {
		t.Fatalf("content = %q %v", data, err)
	}

	stale := postJSON(t, env, "/api/files/write", map[string]any{
		"root": "repos", "rel": "file.txt", "content": "again", "baseHash": shaHex("wrong"),
	}, nil)
	if stale["ok"] != false || stale["error"] != "changed on disk" || stale["effect"] != "not-applied" || stale["code"] != "mutation-rejected" {
		t.Fatalf("stale = %v", stale)
	}

	oversize := postJSON(t, env, "/api/files/write", map[string]any{
		"root": "repos", "rel": "file.txt", "content": string(bytes.Repeat([]byte("a"), files.ReadCap+1)), "baseHash": shaHex("new"),
	}, nil)
	if oversize["error"] != "invalid payload" {
		t.Fatalf("oversize = %v", oversize)
	}
	badHash := postJSON(t, env, "/api/files/write", map[string]any{
		"root": "repos", "rel": "file.txt", "content": "x", "baseHash": "nope",
	}, nil)
	if badHash["error"] != "invalid payload" {
		t.Fatalf("bad hash = %v", badHash)
	}

	symlink := postJSON(t, env, "/api/files/write", map[string]any{
		"root": "repos", "rel": "link.txt", "content": "hijack", "baseHash": shaHex("real"),
	}, nil)
	if symlink["ok"] != false || symlink["error"] != "symlink source" {
		t.Fatalf("symlink = %v", symlink)
	}
	if data, _ := os.ReadFile(filepath.Join(repos, "real.txt")); string(data) != "real" {
		t.Fatalf("real file mutated: %q", data)
	}
	if info, err := os.Lstat(filepath.Join(repos, "link.txt")); err != nil || info.Mode()&os.ModeSymlink == 0 {
		t.Fatal("symlink was replaced")
	}

	rows := mutationRows(t, env, "file-edit")
	if len(rows) != 3 {
		t.Fatalf("rows = %v", rows)
	}
	if rows[0]["rel"] != "file.txt" || rows[0]["root"] != "repos" || rows[0]["ok"] != true || rows[0]["outcome"] != "done" {
		t.Fatalf("success row = %v", rows[0])
	}
	if rows[1]["error"] != "changed on disk" || rows[2]["error"] != "symlink source" {
		t.Fatalf("failure rows = %v", rows)
	}
}

func TestFilesCreateRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	body := postJSON(t, env, "/api/files/create", map[string]any{
		"root": "repos", "relParentDir": "", "basename": "folder", "kind": "folder",
	}, nil)
	if body["ok"] != true {
		t.Fatalf("folder = %v", body)
	}
	body = postJSON(t, env, "/api/files/create", map[string]any{
		"root": "repos", "relParentDir": "folder", "basename": "file.txt", "kind": "file",
	}, nil)
	if body["ok"] != true {
		t.Fatalf("file = %v", body)
	}
	if _, err := os.Stat(filepath.Join(repos, "folder", "file.txt")); err != nil {
		t.Fatal(err)
	}
	dup := postJSON(t, env, "/api/files/create", map[string]any{
		"root": "repos", "relParentDir": "folder", "basename": "file.txt", "kind": "file",
	}, nil)
	if dup["ok"] != false || dup["error"] != "already exists" {
		t.Fatalf("dup = %v", dup)
	}
	if rows := mutationRows(t, env, "file-create"); len(rows) != 3 || rows[2]["entryKind"] != "file" {
		t.Fatalf("rows = %v", rows)
	}
}

func TestFilesRenameRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "a.txt"), "a")
	if err := os.MkdirAll(filepath.Join(repos, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	body := postJSON(t, env, "/api/files/rename", map[string]any{
		"root": "repos", "relFrom": "a.txt", "relTo": "sub/b.txt",
	}, nil)
	if body["ok"] != true {
		t.Fatalf("rename = %v", body)
	}
	if _, err := os.Stat(filepath.Join(repos, "sub", "b.txt")); err != nil {
		t.Fatal(err)
	}
	writeRepoFile(t, filepath.Join(repos, "c.txt"), "c")
	dup := postJSON(t, env, "/api/files/rename", map[string]any{
		"root": "repos", "relFrom": "c.txt", "relTo": "sub/b.txt",
	}, nil)
	if dup["error"] != "already exists" {
		t.Fatalf("dup = %v", dup)
	}
	if rows := mutationRows(t, env, "file-rename"); len(rows) != 2 || rows[0]["from"] != "a.txt" || rows[0]["to"] != "sub/b.txt" {
		t.Fatalf("rows = %v", rows)
	}
}

func TestFilesDeleteRouteSweepAndTrap(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "project", "cache", "file.txt"), "one")
	outside := filepath.Join(env.userHome, "outside")
	if err := os.MkdirAll(outside, 0o755); err != nil {
		t.Fatal(err)
	}
	staleStamp := files.CompactTimestamp(env.now.Add(-8 * 24 * time.Hour))
	staleDir := filepath.Join(repos, files.TrashDir, staleStamp)
	if err := os.MkdirAll(staleDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(staleDir, "stale.txt"), []byte("stale"), 0o644); err != nil {
		t.Fatal(err)
	}

	body := postJSON(t, env, "/api/files/delete", map[string]any{
		"root": "repos", "rel": "project/cache/file.txt",
	}, nil)
	if body["ok"] != true || body["trashRel"] != ".jax-trash/20261203T100000Z/project/cache/file.txt" {
		t.Fatalf("delete = %v", body)
	}
	if _, err := os.Stat(filepath.Join(staleDir, "stale.txt")); !os.IsNotExist(err) {
		t.Fatalf("stale entry not swept: %v", err)
	}
	if rows := mutationRows(t, env, "trash-sweep"); len(rows) != 1 || rows[0]["trashRel"] != ".jax-trash/"+staleStamp+"/stale.txt" {
		t.Fatalf("sweep rows = %v", rows)
	}

	trashedCache := filepath.Join(repos, files.TrashDir, "20261203T100000Z", "project", "cache")
	if err := os.RemoveAll(trashedCache); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, trashedCache); err != nil {
		t.Fatal(err)
	}
	writeRepoFile(t, filepath.Join(repos, "project", "cache", "file.txt"), "two")
	trapped := postJSON(t, env, "/api/files/delete", map[string]any{
		"root": "repos", "rel": "project/cache/file.txt",
	}, nil)
	if trapped["ok"] != true || trapped["trashRel"] != ".jax-trash/20261203T100000Z-1/project/cache/file.txt" {
		t.Fatalf("trap = %v", trapped)
	}
	if _, err := os.Stat(filepath.Join(outside, "file.txt")); !os.IsNotExist(err) {
		t.Fatalf("escaped into outside: %v", err)
	}

	writeRepoFile(t, filepath.Join(repos, "project", "README.md"), "readme")
	normalized := postJSON(t, env, "/api/files/delete", map[string]any{
		"root": "repos", "rel": "project/sub/../README.md",
	}, nil)
	if normalized["error"] != "invalid payload" {
		t.Fatalf("normalized = %v", normalized)
	}

	if count := mutationCount(t, env, "file-delete"); count != 2 {
		t.Fatalf("file-delete rows = %d", count)
	}
}

func TestFilesTrashRestoreRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "a.txt"), "content")
	deleted := postJSON(t, env, "/api/files/delete", map[string]any{"root": "repos", "rel": "a.txt"}, nil)
	trashRel, _ := deleted["trashRel"].(string)
	if trashRel == "" {
		t.Fatalf("delete = %v", deleted)
	}
	restored := postJSON(t, env, "/api/files/trash/restore", map[string]any{
		"root": "repos", "trashRel": trashRel,
	}, nil)
	if restored["ok"] != true || restored["restoredRel"] != "a.txt" {
		t.Fatalf("restore = %v", restored)
	}
	if data, err := os.ReadFile(filepath.Join(repos, "a.txt")); err != nil || string(data) != "content" {
		t.Fatalf("content = %q %v", data, err)
	}

	deleted = postJSON(t, env, "/api/files/delete", map[string]any{"root": "repos", "rel": "a.txt"}, nil)
	trashRel = deleted["trashRel"].(string)
	writeRepoFile(t, filepath.Join(repos, "a.txt"), "occupied")
	conflict := postJSON(t, env, "/api/files/trash/restore", map[string]any{
		"root": "repos", "trashRel": trashRel,
	}, nil)
	if conflict["error"] != "already exists" {
		t.Fatalf("conflict = %v", conflict)
	}
	if rows := mutationRows(t, env, "file-trash-restore"); len(rows) != 2 {
		t.Fatalf("rows = %v", rows)
	}
}

func uploadRequest(t *testing.T, env *testEnv, root, relParentDir, filename, content string, headers map[string]string) map[string]any {
	t.Helper()
	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)
	if err := writer.WriteField("root", root); err != nil {
		t.Fatal(err)
	}
	if err := writer.WriteField("relParentDir", relParentDir); err != nil {
		t.Fatal(err)
	}
	part, err := writer.CreateFormFile("file", filename)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := part.Write([]byte(content)); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	allHeaders := map[string]string{"Content-Type": writer.FormDataContentType()}
	for k, v := range headers {
		allHeaders[k] = v
	}
	return decodeBody(t, env.do(t, "POST", "/api/files/upload", buf.String(), allHeaders))
}

func TestFilesUploadRoute(t *testing.T) {
	env, repos := newFilesEnv(t)
	if err := os.MkdirAll(filepath.Join(repos, "up"), 0o755); err != nil {
		t.Fatal(err)
	}
	body := uploadRequest(t, env, "repos", "up", "up.txt", "payload", nil)
	if body["ok"] != true {
		t.Fatalf("upload = %v", body)
	}
	if data, err := os.ReadFile(filepath.Join(repos, "up", "up.txt")); err != nil || string(data) != "payload" {
		t.Fatalf("content = %q %v", data, err)
	}
	dup := uploadRequest(t, env, "repos", "up", "up.txt", "again", nil)
	if dup["error"] != "already exists" {
		t.Fatalf("dup = %v", dup)
	}
	badLength := uploadRequest(t, env, "repos", "up", "x.txt", "x", map[string]string{"Content-Length": "0"})
	if badLength["error"] != "invalid content length" {
		t.Fatalf("bad length = %v", badLength)
	}
	badName := uploadRequest(t, env, "repos", "up", "..", "x", nil)
	if badName["error"] != "invalid payload" {
		t.Fatalf("bad name = %v", badName)
	}
	rows := mutationRows(t, env, "file-upload")
	if len(rows) != 2 || rows[0]["basename"] != "up.txt" || rows[0]["ok"] != true {
		t.Fatalf("rows = %v", rows)
	}
	if rows[1]["error"] != "already exists" {
		t.Fatalf("duplicate row = %v", rows[1])
	}
}

func TestFilesWriteRoutesRejectCrossSite(t *testing.T) {
	env, repos := newFilesEnv(t)
	writeRepoFile(t, filepath.Join(repos, "a.txt"), "x")
	targets := []struct {
		path string
		body string
	}{
		{"/api/files/write", `{}`},
		{"/api/files/create", `{}`},
		{"/api/files/rename", `{}`},
		{"/api/files/delete", `{}`},
		{"/api/files/trash/restore", `{}`},
		{"/api/files/upload", ``},
	}
	for _, target := range targets {
		body := decodeBody(t, env.do(t, "POST", target.path, target.body, map[string]string{"Sec-Fetch-Site": "cross-site"}))
		if body["ok"] != false || body["error"] != "cross-site request blocked" {
			t.Fatalf("%s = %v", target.path, body)
		}
	}
	if count := mutationCount(t, env, "file-edit"); count != 0 {
		t.Fatalf("mutations written on rejected requests: %d", count)
	}
	if count := mutationCount(t, env, "file-upload"); count != 0 {
		t.Fatalf("upload mutation written: %d", count)
	}
}

func assertOutsideUntouched(t *testing.T, outside string) {
	t.Helper()
	entries, err := os.ReadDir(outside)
	if err != nil {
		t.Fatalf("read outside dir: %v", err)
	}
	if len(entries) != 1 || entries[0].Name() != "outside.txt" {
		names := make([]string, 0, len(entries))
		for _, entry := range entries {
			names = append(names, entry.Name())
		}
		t.Fatalf("outside dir mutated: %v", names)
	}
	data, err := os.ReadFile(filepath.Join(outside, "outside.txt"))
	if err != nil || string(data) != "untouched" {
		t.Fatalf("outside.txt = %q %v", data, err)
	}
}

func assertRefusalAudit(t *testing.T, env *testEnv, kind string, body map[string]any, wantErr string, wantAudit bool) {
	t.Helper()
	if body["ok"] != false || body["error"] != wantErr {
		t.Fatalf("body = %v, want ok=false error=%q", body, wantErr)
	}
	rows := mutationRows(t, env, kind)
	if !wantAudit {
		if len(rows) != 0 {
			t.Fatalf("unexpected %s audit rows: %v", kind, rows)
		}
		return
	}
	if body["effect"] != "not-applied" || body["code"] != "mutation-rejected" {
		t.Fatalf("audited refusal body = %v, want effect=not-applied code=mutation-rejected", body)
	}
	if len(rows) != 1 {
		t.Fatalf("audit rows for %s = %v, want 1", kind, rows)
	}
	if rows[0]["ok"] != false || rows[0]["outcome"] != "failed" || rows[0]["error"] != wantErr {
		t.Fatalf("audit row = %v, want ok=false outcome=failed error=%q", rows[0], wantErr)
	}
}

func TestFilesWriteRoutesRejectTraversal(t *testing.T) {
	cases := []struct {
		name      string
		kind      string
		wantErr   string
		wantAudit bool
		call      func(t *testing.T, env *testEnv) map[string]any
	}{
		{
			name:      "write",
			kind:      "file-edit",
			wantErr:   "outside allowlist",
			wantAudit: true,
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/write", map[string]any{
					"root": "repos", "rel": "../outside/outside.txt", "content": "mutated", "baseHash": shaHex("untouched"),
				}, nil)
			},
		},
		{
			name:      "create",
			kind:      "file-create",
			wantErr:   "outside allowlist",
			wantAudit: true,
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/create", map[string]any{
					"root": "repos", "relParentDir": "../outside", "basename": "created.txt", "kind": "file",
				}, nil)
			},
		},
		{
			name:      "rename-from",
			kind:      "file-rename",
			wantErr:   "outside allowlist",
			wantAudit: true,
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/rename", map[string]any{
					"root": "repos", "relFrom": "../outside/outside.txt", "relTo": "stolen.txt",
				}, nil)
			},
		},
		{
			name:      "rename-to",
			kind:      "file-rename",
			wantErr:   "outside allowlist",
			wantAudit: true,
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/rename", map[string]any{
					"root": "repos", "relFrom": "inside.txt", "relTo": "../outside/escaped.txt",
				}, nil)
			},
		},
		{
			name:      "delete",
			kind:      "file-delete",
			wantErr:   "invalid payload",
			wantAudit: false,
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/delete", map[string]any{
					"root": "repos", "rel": "../outside/outside.txt",
				}, nil)
			},
		},
		{
			name:      "trash-restore",
			kind:      "file-trash-restore",
			wantErr:   "invalid payload",
			wantAudit: false,
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/trash/restore", map[string]any{
					"root": "repos", "trashRel": ".jax-trash/20261203T100000Z/../../outside/outside.txt",
				}, nil)
			},
		},
		{
			name:      "upload",
			kind:      "file-upload",
			wantErr:   "outside allowlist",
			wantAudit: true,
			call: func(t *testing.T, env *testEnv) map[string]any {
				return uploadRequest(t, env, "repos", "../outside", "uploaded.txt", "mutated", nil)
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			env, repos := newFilesEnv(t)
			outside := filepath.Join(env.userHome, "outside")
			writeRepoFile(t, filepath.Join(outside, "outside.txt"), "untouched")
			writeRepoFile(t, filepath.Join(repos, "inside.txt"), "inside")

			body := tc.call(t, env)
			assertRefusalAudit(t, env, tc.kind, body, tc.wantErr, tc.wantAudit)
			assertOutsideUntouched(t, outside)
		})
	}
}

func TestFilesWriteRoutesRejectOutwardSymlink(t *testing.T) {
	cases := []struct {
		name    string
		kind    string
		wantErr string
		call    func(t *testing.T, env *testEnv) map[string]any
	}{
		{
			name:    "write-dir-symlink",
			kind:    "file-edit",
			wantErr: "outside allowlist",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/write", map[string]any{
					"root": "repos", "rel": "escape-dir/outside.txt", "content": "mutated", "baseHash": shaHex("untouched"),
				}, nil)
			},
		},
		{
			name:    "write-file-symlink",
			kind:    "file-edit",
			wantErr: "symlink source",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/write", map[string]any{
					"root": "repos", "rel": "escape-file.txt", "content": "mutated", "baseHash": shaHex("untouched"),
				}, nil)
			},
		},
		{
			name:    "create",
			kind:    "file-create",
			wantErr: "outside allowlist",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/create", map[string]any{
					"root": "repos", "relParentDir": "escape-dir", "basename": "created.txt", "kind": "file",
				}, nil)
			},
		},
		{
			name:    "rename-from",
			kind:    "file-rename",
			wantErr: "outside allowlist",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/rename", map[string]any{
					"root": "repos", "relFrom": "escape-dir/outside.txt", "relTo": "stolen.txt",
				}, nil)
			},
		},
		{
			name:    "rename-to",
			kind:    "file-rename",
			wantErr: "outside allowlist",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/rename", map[string]any{
					"root": "repos", "relFrom": "inside.txt", "relTo": "escape-dir/escaped.txt",
				}, nil)
			},
		},
		{
			name:    "delete",
			kind:    "file-delete",
			wantErr: "outside allowlist",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/delete", map[string]any{
					"root": "repos", "rel": "escape-dir/outside.txt",
				}, nil)
			},
		},
		{
			name:    "trash-restore",
			kind:    "file-trash-restore",
			wantErr: "outside allowlist",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/trash/restore", map[string]any{
					"root": "repos", "trashRel": ".jax-trash/20261203T100000Z/escape-dir/restored.txt",
				}, nil)
			},
		},
		{
			name:    "upload",
			kind:    "file-upload",
			wantErr: "outside allowlist",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return uploadRequest(t, env, "repos", "escape-dir", "uploaded.txt", "mutated", nil)
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			env, repos := newFilesEnv(t)
			outside := filepath.Join(env.userHome, "outside")
			outsideFile := filepath.Join(outside, "outside.txt")
			writeRepoFile(t, outsideFile, "untouched")
			writeRepoFile(t, filepath.Join(repos, "inside.txt"), "inside")
			writeRepoFile(t, filepath.Join(repos, files.TrashDir, "20261203T100000Z", "escape-dir", "restored.txt"), "from-trash")
			if err := os.Symlink(outside, filepath.Join(repos, "escape-dir")); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(outsideFile, filepath.Join(repos, "escape-file.txt")); err != nil {
				t.Fatal(err)
			}

			body := tc.call(t, env)
			assertRefusalAudit(t, env, tc.kind, body, tc.wantErr, true)
			assertOutsideUntouched(t, outside)
		})
	}
}

func TestFilesWriteRoutesRejectDisabledVault(t *testing.T) {
	cases := []struct {
		name string
		kind string
		call func(t *testing.T, env *testEnv) map[string]any
	}{
		{
			name: "write",
			kind: "file-edit",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/write", map[string]any{
					"root": "vault", "rel": "note.txt", "content": "mutated", "baseHash": shaHex("vault-untouched"),
				}, nil)
			},
		},
		{
			name: "create",
			kind: "file-create",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/create", map[string]any{
					"root": "vault", "relParentDir": "", "basename": "created.txt", "kind": "file",
				}, nil)
			},
		},
		{
			name: "rename",
			kind: "file-rename",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/rename", map[string]any{
					"root": "vault", "relFrom": "note.txt", "relTo": "moved.txt",
				}, nil)
			},
		},
		{
			name: "delete",
			kind: "file-delete",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/delete", map[string]any{
					"root": "vault", "rel": "note.txt",
				}, nil)
			},
		},
		{
			name: "trash-restore",
			kind: "file-trash-restore",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return postJSON(t, env, "/api/files/trash/restore", map[string]any{
					"root": "vault", "trashRel": ".jax-trash/20261203T100000Z/old.txt",
				}, nil)
			},
		},
		{
			name: "upload",
			kind: "file-upload",
			call: func(t *testing.T, env *testEnv) map[string]any {
				return uploadRequest(t, env, "vault", "", "uploaded.txt", "mutated", nil)
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			env, repos := newFilesEnv(t)
			vault := filepath.Join(env.userHome, "vault")
			writeRepoFile(t, filepath.Join(vault, "note.txt"), "vault-untouched")
			writeRepoFile(t, filepath.Join(vault, files.TrashDir, "20261203T100000Z", "old.txt"), "trashed")
			writeSettingsFile(t, env.jaxosHome, `{"reposRoot": "`+repos+`", "vaultPath": "`+vault+`", "integrations": {"vault": false}}`)

			body := tc.call(t, env)
			assertRefusalAudit(t, env, tc.kind, body, "disabled", false)

			if data, err := os.ReadFile(filepath.Join(vault, "note.txt")); err != nil || string(data) != "vault-untouched" {
				t.Fatalf("vault note mutated: %q %v", data, err)
			}
			for _, name := range []string{"created.txt", "moved.txt", "old.txt", "uploaded.txt"} {
				if _, err := os.Stat(filepath.Join(vault, name)); !os.IsNotExist(err) {
					t.Fatalf("unexpected vault file %s: %v", name, err)
				}
			}
		})
	}
}
