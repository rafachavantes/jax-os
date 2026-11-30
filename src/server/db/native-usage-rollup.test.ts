import Database from "better-sqlite3";
import { describe, expect, it } from "vitest";
import { MIGRATIONS, migrate, openDb } from "./index";

const NOW = Date.parse("2026-11-18T12:00:00Z") / 1000;
const DAY = 86400;

function columns(db: Database.Database, table: string): { name: string; notnull: number }[] {
  return db.prepare(`PRAGMA table_info(${table})`).all() as { name: string; notnull: number }[];
}

describe("migration 18 roll-up tables", () => {
  it("adds the two roll-up tables and the one-row state table on a fresh db", () => {
    const db = openDb(":memory:");
    expect(columns(db, "native_usage_days").map((c) => c.name)).toEqual([
      "day", "project", "agent", "model", "cost_currency", "cost_present", "items",
      "all_input", "all_output", "cache_read", "cache_write", "reasoning", "cost_sum",
      "identity_conflict",
    ]);
    expect(columns(db, "native_usage_session_days").map((c) => c.name)).toEqual([
      "day", "harness", "session_id", "child_id", "is_child", "canonical", "project",
      "agent", "model", "v1_gap_items",
    ]);
    const state = columns(db, "native_usage_rollup_state");
    expect(state.map((c) => c.name)).toEqual(["id", "full_refresh_day", "frozen_through_day"]);
    expect(state.filter((c) => c.name !== "id").every((c) => c.notnull === 0)).toBe(true);
    expect(db.prepare("SELECT COUNT(*) AS n FROM native_usage_rollup_state").get()).toEqual({ n: 0 });
    db.close();
  });

  it("upgrades a version-17 db without backfilling and leaves raw rows untouched", () => {
    const db = new Database(":memory:");
    db.pragma("journal_mode = WAL");
    for (let i = 0; i < 17; i += 1) {
      db.transaction(() => {
        db.exec(MIGRATIONS[i]);
        db.pragma(`user_version = ${i + 1}`);
      })();
    }
    expect(db.pragma("user_version", { simple: true })).toBe(17);
    db.prepare(
      `INSERT INTO native_usage_items (harness, item_id, session_id, provenance, agent, ts, updated_ts, day, all_input, all_output)
       VALUES ('claude', 'msg-1', 'sess-1', 'lead', 'Claude Code', ?, ?, '2026-11-17', 10, 5)`,
    ).run(NOW, NOW);
    const before = db.prepare("SELECT harness, item_id, session_id, day, all_input, all_output FROM native_usage_items").get();

    migrate(db);
    expect(db.pragma("user_version", { simple: true })).toBe(18);
    expect(db.prepare("SELECT COUNT(*) AS n FROM native_usage_days").get()).toEqual({ n: 0 });
    expect(db.prepare("SELECT COUNT(*) AS n FROM native_usage_session_days").get()).toEqual({ n: 0 });
    expect(db.prepare("SELECT harness, item_id, session_id, day, all_input, all_output FROM native_usage_items").get())
      .toEqual(before);
    db.close();
  });
});
