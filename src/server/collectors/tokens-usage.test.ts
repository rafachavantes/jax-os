import { describe, expect, it } from "vitest";
import { openDb } from "../db";
import { recomputeAllUsageDays, upsertNativeUsageItem } from "../db/native-usage";
import { parseClaudeLine, parseOpenCodeRow } from "./native-usage";
import { getTokensUsage, isRange, parseDayRange, RANGES } from "./tokens-usage";

const NOW = Date.parse("2026-11-18T12:00:00Z") / 1000;

function claudeItem(id: string, sessionId = "sess-1") {
  const out = parseClaudeLine(JSON.stringify({
    type: "assistant", sessionId, timestamp: "2026-11-17T10:00:00Z",
    message: { id, model: "claude-sonnet-5-5", usage: { input_tokens: 10, output_tokens: 5 } },
  }), { child: false, now: NOW });
  if (!("item" in out)) throw new Error(out.skip);
  return out.item;
}

function openCodeItem() {
  const out = parseOpenCodeRow({
    projection: "v2", session_id: "ses-oc", message_id: "m1", parent_session_id: null,
    model_id: "model-x", provider_id: "provider-x", agent: "build",
    created: 1_794_909_600_000, updated: 1_794_913_200_000,
    cost: 12.5, input: 100, output: 30, reasoning: 7, cache_read: 11, cache_write: 5,
  }, { now: NOW });
  if (!("item" in out)) throw new Error(out.skip);
  return out.item;
}

describe("tokens usage facade", () => {
  it("maps the range contract and rejects unknown ranges", () => {
    expect(RANGES).toEqual({ "7d": 7, "30d": 30, "90d": 90 });
    expect(isRange("7d")).toBe(true);
    expect(isRange("14d")).toBe(false);
  });

  it("reads the persisted native snapshot with agent and model filters", () => {
    const db = openDb(":memory:");
    upsertNativeUsageItem(db, claudeItem("m1"));
    upsertNativeUsageItem(db, openCodeItem());
    recomputeAllUsageDays(db);
    const all = getTokensUsage(db, { range: "30d" }, NOW);
    expect(all.totalTokens).toBe(168);
    const claude = getTokensUsage(db, { range: "30d", agent: "Claude Code" }, NOW);
    expect(claude.totalTokens).toBe(15);
    expect(claude.byAgent).toEqual([expect.objectContaining({ name: "Claude Code", tokens: 15, currency: null })]);
    const model = getTokensUsage(db, { range: "30d", model: "provider-x/model-x" }, NOW);
    expect(model.totalTokens).toBe(153);
    expect(model.costCoverage).toEqual({ measured: 0, total: 1, unknownUnit: 1 });
    expect(model.totalCost).toBeNull();
    db.close();
  });

  it("passes the project filter through to the snapshot", () => {
    const db = openDb(":memory:");
    upsertNativeUsageItem(db, claudeItem("m1"));
    upsertNativeUsageItem(db, openCodeItem());
    db.prepare("UPDATE native_usage_items SET project = 'alpha' WHERE harness = 'claude'").run();
    db.prepare("UPDATE native_usage_items SET project = 'beta' WHERE harness = 'opencode'").run();
    recomputeAllUsageDays(db);
    const filtered = getTokensUsage(db, { range: "7d", project: "alpha" }, NOW);
    expect(filtered.totalTokens).toBe(15);
    expect(filtered.byProject.map((s) => s.name)).toEqual(["alpha"]);
    expect(getTokensUsage(db, { range: "7d" }, NOW).totalTokens).toBe(168);
    db.close();
  });
});

describe("parseDayRange", () => {
  const TODAY = "2026-11-18";

  it("is null when no dates are given", () => {
    expect(parseDayRange(null, null, NOW)).toBeNull();
    expect(parseDayRange("", "", NOW)).toBeNull();
  });

  it("accepts a valid inclusive range including today", () => {
    expect(parseDayRange("2026-11-10", "2026-11-18", NOW)).toEqual({ from: "2026-11-10", to: "2026-11-18" });
    expect(parseDayRange(TODAY, TODAY, NOW)).toEqual({ from: TODAY, to: TODAY });
  });

  it("rejects every invalid form", () => {
    for (const [from, to] of [
      ["2026-11-17", null],
      [null, "2026-11-17"],
      ["2026-02-30", "2026-03-05"],
      ["2026-13-01", "2026-13-02"],
      ["2026-11-1", "2026-11-18"],
      ["20261110", "2026-11-18"],
      ["2026-11-18", "2026-11-10"],
      ["2026-11-10", "2026-11-19"],
      ["abc", "def"],
    ] as const) {
      expect(parseDayRange(from, to, NOW)).toBeUndefined();
    }
  });

  it("checks calendar validity against the injected now", () => {
    const in2028 = Date.parse("2028-03-02T00:00:00Z") / 1000;
    expect(parseDayRange("2028-02-29", "2028-03-01", in2028)).toEqual({ from: "2028-02-29", to: "2028-03-01" });
    expect(parseDayRange("2027-02-29", "2027-03-01", in2028)).toBeUndefined();
  });
});

describe("tokens usage facade custom dates", () => {
  it("reads a custom day range", () => {
    const db = openDb(":memory:");
    upsertNativeUsageItem(db, claudeItem("m1"));
    recomputeAllUsageDays(db);
    const snap = getTokensUsage(db, { from: "2026-11-17", to: "2026-11-17" }, NOW);
    expect(snap.totalTokens).toBe(15);
    expect(snap.period).toBe(1);
    expect(snap.startDay).toBe("2026-11-17");
    expect(snap.endDay).toBe("2026-11-17");
    db.close();
  });

  it("lets dates win over a range preset", () => {
    const db = openDb(":memory:");
    upsertNativeUsageItem(db, claudeItem("m1"));
    recomputeAllUsageDays(db);
    const snap = getTokensUsage(db, { range: "7d", from: "2026-11-01", to: "2026-11-05" }, NOW);
    expect(snap.totalTokens).toBe(0);
    expect(snap.startDay).toBe("2026-11-05");
    expect(snap.endDay).toBe("2026-11-05");
    expect(snap.period).toBe(1);

    const clamped = getTokensUsage(db, { from: "0001-01-01", to: "2026-11-18" }, NOW);
    expect(clamped.startDay).toBe("2026-11-17");
    expect(clamped.daily).toHaveLength(2);
    db.close();
  });

  it("keeps the preset defaults", () => {
    const db = openDb(":memory:");
    expect(getTokensUsage(db, { range: "30d" }, NOW).period).toBe(30);
    expect(getTokensUsage(db, {}, NOW).period).toBe(7);
    db.close();
  });
});
