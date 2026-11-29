import { afterEach, describe, expect, it } from "vitest";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { zstdCompressSync } from "node:zlib";
import type Database from "better-sqlite3";
import { openDb } from "../db/index";
import { upsertNativeUsageItem } from "../db/native-usage";
import { parseCodexLine, type NativeUsageItem } from "./native-usage";
import { backfillCodexCwd } from "./native-usage-cwd-backfill";

const NOW = Date.parse("2026-11-18T12:00:00Z") / 1000;
const roots: string[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

function setup(): { db: Database.Database; root: string } {
  const base = mkdtempSync(join(tmpdir(), "cwd-backfill-"));
  roots.push(base);
  const root = join(base, "sessions");
  mkdirSync(root, { recursive: true });
  return { db: openDb(":memory:"), root };
}

function codexItem(
  identity: string,
  thread: string,
  responseId: string,
  cwd: string | null = null,
): NativeUsageItem {
  const line = JSON.stringify({
    type: "token_usage_record",
    timestamp: "2026-11-17T10:00:00.000Z",
    payload: {
      session_id: "root-1",
      thread_id: thread,
      turn_id: "turn-1",
      root_turn_id: "turn-1",
      response_id: responseId,
      usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
    },
  });
  const out = parseCodexLine(line, { fileIdentity: identity, now: NOW });
  if (!("item" in out)) throw new Error("expected an item");
  return { ...out.item, cwd };
}

let threads = 0;
function seed(db: Database.Database, identity: string, count = 1, cwd: string | null = null): void {
  // Deliberately NOT registered in native_usage_files: the registry forgets a file once
  // Codex compresses it, so the one-shot must find its candidates on the items alone.
  threads += 1;
  for (let i = 0; i < count; i += 1) {
    upsertNativeUsageItem(db, codexItem(identity, `thread-${threads}`, `resp-${i}`, cwd));
  }
}

function sessionMeta(cwd: string): string {
  return JSON.stringify({ type: "session_meta", payload: { id: "t1", cwd } });
}

function writeAt(root: string, identity: string, content: string | Buffer): string {
  const path = join(root, ...identity.split("/"));
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content);
  return path;
}

function itemsDump(db: Database.Database): string {
  return JSON.stringify(db.prepare("SELECT * FROM native_usage_items ORDER BY id").all());
}

describe("backfillCodexCwd", () => {
  it("dry run reports counts and leaves every table unchanged", async () => {
    const { db, root } = setup();
    const identity = "2026/11/01/rollout-a.jsonl";
    seed(db, identity, 2);
    writeAt(root, identity, `${sessionMeta("/home/user/repos/alpha")}\n${JSON.stringify({ type: "other" })}\n`);
    const before = itemsDump(db);
    const events = db.prepare("SELECT COUNT(*) AS n FROM workflow_events").get();
    const result = await backfillCodexCwd(db, { root, apply: false, after: null });
    expect(result).toEqual({
      mode: "dry-run",
      filesSeen: 1,
      filesWithCwd: 1,
      itemsToChange: 2,
      unreadable: 0,
      next: identity,
      remaining: 0,
    });
    expect(itemsDump(db)).toBe(before);
    expect(db.prepare("SELECT COUNT(*) AS n FROM workflow_events").get()).toEqual(events);
    db.close();
  });

  it("apply changes only the null cwd of that file and nothing else", async () => {
    const { db, root } = setup();
    const identity = "2026/11/01/rollout-a.jsonl";
    seed(db, identity, 1);
    seed(db, identity, 1, "/home/user/repos/other");
    seed(db, "2026/11/02/rollout-b.jsonl", 1, "/home/user/repos/other");
    writeAt(root, identity, `${sessionMeta("/home/user/repos/alpha")}\n`);
    const target = db.prepare(
      "SELECT id FROM native_usage_items WHERE file_identity = ? AND cwd IS NULL",
    ).get(identity) as { id: number };
    db.prepare("UPDATE native_usage_items SET project = 'alpha' WHERE id = ?").run(target.id);
    const before = db.prepare("SELECT * FROM native_usage_items ORDER BY id").all() as Record<string, unknown>[];

    const result = await backfillCodexCwd(db, { root, apply: true, after: null });
    expect(result).toMatchObject({ mode: "apply", filesSeen: 1, filesWithCwd: 1, itemsToChange: 1, unreadable: 0 });

    const after = db.prepare("SELECT * FROM native_usage_items ORDER BY id").all() as Record<string, unknown>[];
    expect(after).toHaveLength(before.length);
    for (let i = 0; i < before.length; i += 1) {
      const row = before[i];
      const changed = { ...row, cwd: after[i].cwd };
      expect(after[i]).toEqual(changed);
      if (row.id === target.id) {
        expect(after[i].cwd).toBe("/home/user/repos/alpha");
      } else {
        expect(after[i].cwd).toBe(row.cwd);
      }
    }
    expect(after.find((row) => row.id === target.id)?.project).toBe("alpha");
    db.close();
  });

  it("reads a plain file whose first line is the session meta", async () => {
    const { db, root } = setup();
    const identity = "2026/11/01/rollout-a.jsonl";
    seed(db, identity);
    writeAt(root, identity, `${sessionMeta("/home/user/repos/alpha")}\n{"type":"more"}\n{"type":"more"}\n`);
    await backfillCodexCwd(db, { root, apply: true, after: null });
    expect(db.prepare("SELECT cwd FROM native_usage_items").get()).toEqual({ cwd: "/home/user/repos/alpha" });
    db.close();
  });

  it("falls back to the .zst file and keeps the original registered identity", async () => {
    const { db, root } = setup();
    const identity = "2026/11/01/rollout-a.jsonl";
    seed(db, identity);
    writeAt(root, `${identity}.zst`, zstdCompressSync(Buffer.from(`${sessionMeta("/home/user/repos/alpha")}\n{"type":"more"}\n`)));
    const result = await backfillCodexCwd(db, { root, apply: true, after: null });
    expect(result.filesWithCwd).toBe(1);
    expect(db.prepare("SELECT file_identity, cwd FROM native_usage_items").get())
      .toEqual({ file_identity: identity, cwd: "/home/user/repos/alpha" });
    expect(db.prepare("SELECT COUNT(*) AS n FROM native_usage_items WHERE file_identity LIKE '%.zst'").get())
      .toEqual({ n: 0 });
    expect(db.prepare("SELECT COUNT(*) AS n FROM native_usage_files WHERE identity LIKE '%.zst'").get())
      .toEqual({ n: 0 });
    db.close();
  });

  it("prefers the plain file when both the plain and the compressed file exist", async () => {
    const { db, root } = setup();
    const identity = "2026/11/01/rollout-a.jsonl";
    seed(db, identity);
    writeAt(root, identity, `${sessionMeta("/home/user/repos/alpha")}\n`);
    writeAt(root, `${identity}.zst`, zstdCompressSync(Buffer.from(`${sessionMeta("/home/user/repos/beta")}\n`)));
    await backfillCodexCwd(db, { root, apply: true, after: null });
    expect(db.prepare("SELECT cwd FROM native_usage_items").get()).toEqual({ cwd: "/home/user/repos/alpha" });
    db.close();
  });

  it("counts path escapes and unreadable lines without writing", async () => {
    const { db, root } = setup();
    const outside = writeAt(root, "../outside/rollout-b.jsonl", `${sessionMeta("/home/user/repos/alpha")}\n`);
    seed(db, "../outside/rollout-b.jsonl");

    seed(db, "2026/11/01/rollout-c.jsonl");
    mkdirSync(join(root, "2026", "11", "01"), { recursive: true });
    symlinkSync(outside, join(root, "2026", "11", "01", "rollout-c.jsonl"));

    seed(db, "2026/11/01/rollout-d.jsonl");
    writeAt(root, "2026/11/01/rollout-d.jsonl", "not json\n");

    seed(db, "2026/11/01/rollout-e.jsonl");
    writeAt(root, "2026/11/01/rollout-e.jsonl", `${JSON.stringify({ type: "session_meta", payload: {} })}\n`);

    seed(db, "2026/11/01/rollout-f.jsonl");
    writeAt(root, "2026/11/01/rollout-f.jsonl", `${sessionMeta("/home/user/a\nb")}\n`);

    const before = itemsDump(db);
    const result = await backfillCodexCwd(db, { root, apply: true, after: null });
    expect(result).toMatchObject({ filesSeen: 5, filesWithCwd: 0, itemsToChange: 0, unreadable: 5 });
    expect(itemsDump(db)).toBe(before);
    db.close();
  });

  it("treats a first line over the byte cap as unreadable and returns promptly", async () => {
    const { db, root } = setup();
    const plain = "2026/11/01/rollout-plain.jsonl";
    seed(db, plain);
    writeAt(root, plain, "a".repeat(5000));
    const compressed = "2026/11/01/rollout-zst.jsonl";
    seed(db, compressed);
    writeAt(root, `${compressed}.zst`, zstdCompressSync(Buffer.from("a".repeat(5 * 1024 * 1024))));
    const result = await backfillCodexCwd(db, { root, apply: false, after: null, maxBytes: 1024 });
    expect(result).toMatchObject({ filesSeen: 2, filesWithCwd: 0, itemsToChange: 0, unreadable: 2 });
    db.close();
  });

  it("stops at the first newline even when junk follows", async () => {
    const { db, root } = setup();
    const identity = "2026/11/01/rollout-a.jsonl";
    seed(db, identity);
    const content = `${sessionMeta("/home/user/repos/alpha")}\n${"j".repeat(5 * 1024 * 1024)}`;
    writeAt(root, `${identity}.zst`, zstdCompressSync(Buffer.from(content)));
    const result = await backfillCodexCwd(db, { root, apply: true, after: null });
    expect(result).toMatchObject({ filesSeen: 1, filesWithCwd: 1, unreadable: 0 });
    expect(db.prepare("SELECT cwd FROM native_usage_items").get()).toEqual({ cwd: "/home/user/repos/alpha" });
    db.close();
  });

  it("pages past failures with a strictly increasing cursor in both modes", async () => {
    const identities = [
      "2026/11/01/rollout-1.jsonl",
      "2026/11/01/rollout-2.jsonl",
      "2026/11/01/rollout-3.jsonl",
      "2026/11/01/rollout-4.jsonl",
      "2026/11/01/rollout-5.jsonl",
    ];
    for (const apply of [false, true]) {
      const { db, root } = setup();
      for (const identity of identities) seed(db, identity);
      writeAt(root, identities[0], `${sessionMeta("/home/user/repos/alpha")}\n`);
      writeAt(root, identities[1], "not json\n");
      writeAt(root, identities[2], `${sessionMeta("/home/user/repos/beta")}\n`);
      // identities[3] is missing on disk.
      writeAt(root, identities[4], `${sessionMeta("/home/user/repos/gamma")}\n`);

      const seen: string[] = [];
      const nexts: string[] = [];
      let unreadable = 0;
      let itemsToChange = 0;
      let attempts = 0;
      let after: string | null = null;
      for (;;) {
        const result = await backfillCodexCwd(db, { root, apply, after, limit: 2 });
        attempts += 1;
        seen.push(...identities.filter((identity) => identity > (after ?? "") && identity <= (result.next ?? "")));
        if (result.next !== null) nexts.push(result.next);
        unreadable += result.unreadable;
        itemsToChange += result.itemsToChange;
        if (result.remaining === 0) break;
        after = result.next;
      }
      expect(attempts).toBe(3);
      expect(nexts).toEqual([identities[1], identities[3], identities[4]]);
      expect(seen).toEqual(identities);
      expect(unreadable).toBe(2);
      expect(itemsToChange).toBe(3);
      expect(db.prepare("SELECT COUNT(*) AS n FROM native_usage_items WHERE cwd IS NOT NULL").get())
        .toEqual({ n: apply ? 3 : 0 });
      db.close();
    }
  });

  it("returns an empty page past the last file", async () => {
    const { db, root } = setup();
    seed(db, "2026/11/01/rollout-a.jsonl");
    writeAt(root, "2026/11/01/rollout-a.jsonl", `${sessionMeta("/home/user/repos/alpha")}\n`);
    const result = await backfillCodexCwd(db, { root, apply: false, after: "zzz" });
    expect(result).toEqual({
      mode: "dry-run",
      filesSeen: 0,
      filesWithCwd: 0,
      itemsToChange: 0,
      unreadable: 0,
      next: null,
      remaining: 0,
    });
    db.close();
  });

  it("never attempts a file whose items all have a cwd", async () => {
    const { db, root } = setup();
    const identity = "2026/11/01/rollout-a.jsonl";
    seed(db, identity, 1, "/home/user/repos/alpha");
    writeAt(root, identity, `${sessionMeta("/home/user/repos/beta")}\n`);
    const result = await backfillCodexCwd(db, { root, apply: true, after: null });
    expect(result).toMatchObject({ filesSeen: 0, itemsToChange: 0, next: null, remaining: 0 });
    expect(db.prepare("SELECT cwd FROM native_usage_items").get()).toEqual({ cwd: "/home/user/repos/alpha" });
    db.close();
  });
});
