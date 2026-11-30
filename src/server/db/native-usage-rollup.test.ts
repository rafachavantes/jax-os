import Database from "better-sqlite3";
import { describe, expect, it } from "vitest";
import { MIGRATIONS, migrate, openDb } from "./index";
import { recomputeAllUsageDays, recomputeUsageRange } from "./native-usage";

const NOW = Date.parse("2026-11-18T12:00:00Z") / 1000;
const DAY = 86400;

function columns(db: Database.Database, table: string): { name: string; notnull: number }[] {
  return db.prepare(`PRAGMA table_info(${table})`).all() as { name: string; notnull: number }[];
}

let rawSeq = 0;
type RawOptions = {
  harness?: "claude" | "codex" | "opencode";
  itemId?: string;
  session?: string;
  child?: string;
  isChild?: number;
  agent?: string;
  model?: string | null;
  project?: string | null;
  day?: string;
  input?: number;
  output?: number;
  cacheRead?: number | null;
  cacheWrite?: number | null;
  reasoning?: number | null;
  cost?: number | null;
  currency?: string | null;
  projection?: string | null;
  conflict?: number;
  provenance?: string;
  ts?: number;
};

function raw(db: Database.Database, o: RawOptions = {}): void {
  rawSeq += 1;
  db.prepare(
    `INSERT INTO native_usage_items (
       harness, item_id, session_id, child_id, parent_id, is_child, provenance, agent,
       model, model_conflict, identity_conflict, ts, updated_ts, day, all_input, all_output,
       cache_read, cache_write, reasoning, cost_amount, cost_provenance, cost_currency, projection, project
     ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)`,
  ).run(
    o.harness ?? "claude",
    o.itemId ?? `raw-${rawSeq}`,
    o.session ?? "s1",
    o.child ?? "",
    o.isChild ?? 0,
    o.provenance ?? "test",
    o.agent ?? "Claude Code",
    o.model === undefined ? "m1" : o.model,
    o.conflict ?? 0,
    o.ts ?? 1,
    o.ts ?? 1,
    o.day ?? "2026-11-17",
    o.input ?? 0,
    o.output ?? 0,
    o.cacheRead ?? null,
    o.cacheWrite ?? null,
    o.reasoning ?? null,
    o.cost ?? null,
    o.currency ?? null,
    o.projection ?? null,
    o.project ?? null,
  );
}

function dayRows(db: Database.Database): unknown[] {
  return db.prepare("SELECT * FROM native_usage_days ORDER BY day, project, agent, model, cost_currency, cost_present").all();
}

function sessionRows(db: Database.Database): unknown[] {
  return db
    .prepare("SELECT * FROM native_usage_session_days ORDER BY day, harness, session_id, child_id, project, agent, model")
    .all();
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

describe("recomputeUsageRange", () => {
  it("aggregates raw rows by day and dimensions", () => {
    const db = openDb(":memory:");
    raw(db, { day: "2026-11-17", model: "m1", input: 10, output: 5, cacheRead: 3, conflict: 1 });
    raw(db, { day: "2026-11-17", model: "m1", input: 20, output: 7 });
    raw(db, { day: "2026-11-17", model: "m2", project: "alpha", input: 1, output: 2 });
    recomputeUsageRange(db, "2026-11-17", "2026-11-17");
    expect(dayRows(db)).toEqual([
      {
        day: "2026-11-17", project: "", agent: "Claude Code", model: "m1", cost_currency: "",
        cost_present: 0, items: 2, all_input: 30, all_output: 12, cache_read: 3,
        cache_write: null, reasoning: null, cost_sum: null, identity_conflict: 1,
      },
      {
        day: "2026-11-17", project: "alpha", agent: "Claude Code", model: "m2", cost_currency: "",
        cost_present: 0, items: 1, all_input: 1, all_output: 2, cache_read: null,
        cache_write: null, reasoning: null, cost_sum: null, identity_conflict: 0,
      },
    ]);
    const rawTotals = db
      .prepare("SELECT COUNT(*) AS n, SUM(all_input) AS input, SUM(all_output) AS output FROM native_usage_items")
      .get() as { n: number; input: number; output: number };
    const rolled = db
      .prepare("SELECT SUM(items) AS n, SUM(all_input) AS input, SUM(all_output) AS output FROM native_usage_days")
      .get() as { n: number; input: number; output: number };
    expect(rolled).toEqual(rawTotals);
    db.close();
  });

  it("stores NULL dimensions as empty strings and keeps the cost-present split", () => {
    const db = openDb(":memory:");
    raw(db, { model: null, project: null, cost: 2.5, currency: null });
    raw(db, { model: null, project: null, cost: null });
    recomputeUsageRange(db, "2026-11-17", "2026-11-17");
    expect(dayRows(db)).toEqual([
      expect.objectContaining({
        model: "", project: "", cost_currency: "", cost_present: 0, items: 1, cost_sum: null,
      }),
      expect.objectContaining({
        model: "", project: "", cost_currency: "", cost_present: 1, items: 1, cost_sum: 2.5,
      }),
    ]);
    db.close();
  });

  it("keeps nullable detail counters NULL when no summed row has them", () => {
    const db = openDb(":memory:");
    raw(db, { model: "m1", cacheRead: null });
    raw(db, { model: "m1", cacheRead: 4 });
    raw(db, { model: "m2", reasoning: 9 });
    recomputeUsageRange(db, "2026-11-17", "2026-11-17");
    expect(dayRows(db)).toEqual([
      expect.objectContaining({ model: "m1", cache_read: 4, cache_write: null, reasoning: null }),
      expect.objectContaining({ model: "m2", cache_read: null, cache_write: null, reasoning: 9 }),
    ]);
    db.close();
  });

  it("sums only canonical OpenCode rows", () => {
    const db = openDb(":memory:");
    raw(db, { harness: "opencode", projection: "v1", itemId: "ses-a|msg-1|v1", session: "ses-a", model: "m1", input: 9 });
    raw(db, { harness: "opencode", projection: "v2", itemId: "ses-a|msg-1|v2", session: "ses-a", model: "m2", input: 1 });
    raw(db, { harness: "opencode", projection: "v1", itemId: "ses-b|msg-1|v1", session: "ses-b", model: "m3", input: 7 });
    recomputeUsageRange(db, "2026-11-17", "2026-11-17");
    expect(dayRows(db)).toEqual([
      expect.objectContaining({ model: "m2", items: 1, all_input: 1 }),
      expect.objectContaining({ model: "m3", items: 1, all_input: 7 }),
    ]);
    db.close();
  });

  it("is idempotent and removes stale combinations", () => {
    const db = openDb(":memory:");
    raw(db, { model: "m1", input: 10 });
    recomputeUsageRange(db, "2026-11-17", "2026-11-17");
    const first = dayRows(db);
    recomputeUsageRange(db, "2026-11-17", "2026-11-17");
    expect(dayRows(db)).toEqual(first);
    db.prepare("UPDATE native_usage_items SET model = 'm9'").run();
    recomputeUsageRange(db, "2026-11-17", "2026-11-17");
    expect(dayRows(db)).toEqual([expect.objectContaining({ model: "m9", items: 1 })]);
    db.close();
  });

  it("clears days that lost all their raw rows and leaves out-of-range days alone", () => {
    const db = openDb(":memory:");
    raw(db, { day: "2026-11-15", itemId: "d2" });
    raw(db, { day: "2026-11-16", itemId: "d1" });
    raw(db, { day: "2026-11-17", itemId: "d0" });
    recomputeUsageRange(db, "2026-11-15", "2026-11-17");
    expect(dayRows(db).map((r) => (r as { day: string }).day)).toEqual(["2026-11-15", "2026-11-16", "2026-11-17"]);

    db.prepare("DELETE FROM native_usage_items WHERE day = '2026-11-16'").run();
    recomputeUsageRange(db, "2026-11-15", "2026-11-17");
    expect(dayRows(db).map((r) => (r as { day: string }).day)).toEqual(["2026-11-15", "2026-11-17"]);
    expect(sessionRows(db)).toHaveLength(2);

    const before = dayRows(db);
    recomputeUsageRange(db, "2026-11-15", "2026-11-16");
    expect(dayRows(db)).toEqual(before.filter((r) => (r as { day: string }).day !== "2026-11-16"));
    db.close();
  });

  it("treats both range bounds as inclusive and beyond-range rows as untouched", () => {
    const db = openDb(":memory:");
    for (const [index, day] of ["2026-11-14", "2026-11-15", "2026-11-16", "2026-11-17"].entries()) {
      raw(db, { day, itemId: `raw-${index}`, model: `m${index}` });
    }
    for (const day of ["2026-11-14", "2026-11-17"]) {
      db.prepare(
        `INSERT INTO native_usage_days (day, project, agent, model, cost_currency, cost_present, items, all_input, all_output)
         VALUES (?, '', 'sentinel', 'sentinel', '', 0, 999, 999, 999)`,
      ).run(day);
    }
    recomputeUsageRange(db, "2026-11-15", "2026-11-16");
    expect(dayRows(db).map((r) => (r as { day: string }).day)).toEqual([
      "2026-11-14", "2026-11-15", "2026-11-16", "2026-11-17",
    ]);
    expect(dayRows(db).filter((r) => (r as { agent: string }).agent === "sentinel").map((r) => (r as { day: string }).day))
      .toEqual(["2026-11-14", "2026-11-17"]);

    const before = dayRows(db);
    recomputeUsageRange(db, "2026-11-16", "2026-11-15");
    expect(dayRows(db)).toEqual(before);
    db.close();
  });

  it("rolls sessions up per day and model with child rows kept", () => {
    const db = openDb(":memory:");
    raw(db, { day: "2026-11-17", session: "s1", model: "m1", input: 1 });
    raw(db, { day: "2026-11-17", session: "s1", model: "m2", input: 2 });
    raw(db, { day: "2026-11-16", session: "s1", model: "m1", input: 3 });
    raw(db, { day: "2026-11-17", session: "s1", child: "agent-7", isChild: 1, model: "m1", input: 4 });
    recomputeAllUsageDays(db);
    expect(sessionRows(db)).toEqual([
      {
        day: "2026-11-16", harness: "claude", session_id: "s1", child_id: "", is_child: 0,
        canonical: 1, project: "", agent: "Claude Code", model: "m1", v1_gap_items: 0,
      },
      {
        day: "2026-11-17", harness: "claude", session_id: "s1", child_id: "", is_child: 0,
        canonical: 1, project: "", agent: "Claude Code", model: "m1", v1_gap_items: 0,
      },
      {
        day: "2026-11-17", harness: "claude", session_id: "s1", child_id: "", is_child: 0,
        canonical: 1, project: "", agent: "Claude Code", model: "m2", v1_gap_items: 0,
      },
      {
        day: "2026-11-17", harness: "claude", session_id: "s1", child_id: "agent-7", is_child: 1,
        canonical: 1, project: "", agent: "Claude Code", model: "m1", v1_gap_items: 0,
      },
    ]);
    db.close();
  });

  it("carries the mixed-projection diagnostic across days with global lookups", () => {
    const db = openDb(":memory:");
    raw(db, { harness: "opencode", agent: "OpenCode", day: "2026-11-14", session: "ses-d",
      projection: "v1", itemId: "ses-d|msg-gap|v1", model: "m1", input: 9 });
    raw(db, { harness: "opencode", agent: "OpenCode", day: "2026-11-17", session: "ses-d",
      projection: "v2", itemId: "ses-d|msg-ok|v2", model: "m2", input: 1 });
    raw(db, { harness: "opencode", agent: "OpenCode", day: "2026-11-17", session: "ses-mirror",
      projection: "v1", itemId: "ses-mirror|msg|v1", model: "m1", input: 5 });
    raw(db, { harness: "opencode", agent: "OpenCode", day: "2026-11-17", session: "ses-mirror",
      projection: "v2", itemId: "ses-mirror|msg|v2", model: "m1", input: 5 });
    recomputeAllUsageDays(db);
    expect(sessionRows(db)).toEqual([
      expect.objectContaining({
        day: "2026-11-14", session_id: "ses-d", model: "m1", canonical: 0, v1_gap_items: 1,
      }),
      expect.objectContaining({
        day: "2026-11-17", session_id: "ses-d", model: "m2", canonical: 1, v1_gap_items: 0,
      }),
      expect.objectContaining({
        day: "2026-11-17", session_id: "ses-mirror", model: "m1", canonical: 1, v1_gap_items: 0,
      }),
    ]);

    db.prepare("DELETE FROM native_usage_session_days").run();
    recomputeUsageRange(db, "2026-11-14", "2026-11-14");
    expect(sessionRows(db)).toEqual([
      expect.objectContaining({
        day: "2026-11-14", session_id: "ses-d", model: "m1", canonical: 0, v1_gap_items: 1,
      }),
    ]);
    db.close();
  });

  it("recomputeAllUsageDays covers the whole raw range and is a no-op when empty", () => {
    const db = openDb(":memory:");
    recomputeAllUsageDays(db);
    expect(dayRows(db)).toEqual([]);

    for (const [index, day] of ["2026-11-14", "2026-11-15", "2026-11-16"].entries()) {
      raw(db, { day, itemId: `raw-${index}`, model: `m${index}` });
    }
    recomputeAllUsageDays(db);
    const all = dayRows(db);
    recomputeUsageRange(db, "2026-11-14", "2026-11-16");
    expect(dayRows(db)).toEqual(all);
    expect(all).toHaveLength(3);
    db.close();
  });
});
