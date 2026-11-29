import { describe, expect, it, vi } from "vitest";
import { openDb } from "../../../../../server/db";
import { setSourceStatus } from "../../../../../server/db/native-usage";
import type { CwdBackfillResult } from "../../../../../server/collectors/native-usage-cwd-backfill";
import { handleUsageCollect, type CollectDeps } from "./handler";

const NOW = Date.parse("2026-11-18T12:00:00Z") / 1000;
const SOURCES = ["claude", "codex", "opencode"] as const;

function backfillResult(over: Partial<CwdBackfillResult> = {}): CwdBackfillResult {
  return {
    mode: "dry-run",
    filesSeen: 0,
    filesWithCwd: 0,
    itemsToChange: 0,
    unreadable: 0,
    next: null,
    remaining: 0,
    ...over,
  };
}

function deps(overrides: Partial<CollectDeps> = {}): CollectDeps {
  const db = openDb(":memory:");
  return {
    db: () => db,
    pass: async () => {},
    now: Date.now,
    deadlineMs: 30_000,
    backfill: async () => backfillResult(),
    ...overrides,
  };
}

function post(headers: Record<string, string> = {}, query = ""): Request {
  return new Request(`http://127.0.0.1/api/tokens/usage/collect${query}`, {
    method: "POST",
    headers: { host: "127.0.0.1", ...headers },
  });
}

function setAll(db: ReturnType<typeof openDb>, state: "indexing" | "available"): void {
  for (const source of SOURCES) {
    setSourceStatus(db, { source, state, lastRefresh: null, progress: null, warnings: [] }, NOW);
  }
}

describe("handleUsageCollect", () => {
  it("runs passes until every source leaves indexing and reports caughtUp", async () => {
    let calls = 0;
    const pass = vi.fn(async (db) => {
      calls += 1;
      setAll(db, calls < 3 ? "indexing" : "available");
    });
    const response = await handleUsageCollect(post(), deps({ pass }));
    const body = await response.json();
    expect(response.status).toBe(200);
    expect(pass).toHaveBeenCalledTimes(3);
    expect(body).toEqual({
      ok: true,
      data: {
        passes: 3,
        caughtUp: true,
        sources: SOURCES.map((source) => ({ source, state: "available", lastRefresh: null })),
      },
    });
  });

  it("stops at the deadline with caughtUp false, and a second call starts again", async () => {
    let clock = 0;
    const now = () => (clock += 10_000);
    const pass = vi.fn(async (db) => setAll(db, "indexing"));
    const routeDeps = deps({ pass, now });
    const first = await (await handleUsageCollect(post(), routeDeps)).json();
    expect(first.data.caughtUp).toBe(false);
    expect(first.data.passes).toBe(3);
    const second = await (await handleUsageCollect(post(), routeDeps)).json();
    expect(second.data.caughtUp).toBe(false);
    expect(second.data.passes).toBe(3);
    expect(pass).toHaveBeenCalledTimes(6);
  });

  it("stops with partial progress when a pass throws", async () => {
    const pass = vi.fn(async () => {
      throw new Error("collector down");
    });
    const body = await (await handleUsageCollect(post(), deps({ pass }))).json();
    expect(pass).toHaveBeenCalledTimes(1);
    expect(body.ok).toBe(true);
    expect(body.data.passes).toBe(0);
    expect(body.data.caughtUp).toBe(false);
  });

  it("still collects when Next adds forwarding headers", async () => {
    const pass = vi.fn(async () => {});
    const response = await handleUsageCollect(
      post({ "x-forwarded-for": "127.0.0.1", "x-forwarded-host": "127.0.0.1:3100" }),
      deps({ pass }),
    );
    expect(response.status).toBe(200);
    expect(pass).toHaveBeenCalledTimes(1);
  });

  it("returns the safe envelope when the DB is unavailable", async () => {
    const pass = vi.fn(async () => {});
    const response = await handleUsageCollect(post({ host: "localhost:3100" }), deps({ pass }));
    expect(response.status).toBe(200);
    expect(pass).toHaveBeenCalledTimes(1);

    const broken = await (await handleUsageCollect(post(), deps({ db: () => { throw new Error("boom"); } }))).json();
    expect(broken).toEqual({ ok: false, error: "usage unavailable" });
  });

  it("runs the Codex cwd one-shot without a pass", async () => {
    const pass = vi.fn(async () => {});
    const fake = backfillResult({ filesSeen: 2, filesWithCwd: 1, itemsToChange: 4, next: "a.jsonl", remaining: 3 });
    const backfill = vi.fn(async () => fake);
    const body = await (await handleUsageCollect(post({}, "?codexCwd=1"), deps({ pass, backfill }))).json();
    expect(body).toEqual({ ok: true, data: fake });
    expect(backfill).toHaveBeenCalledWith(expect.anything(), { apply: false, after: null });
    expect(pass).not.toHaveBeenCalled();
  });

  it("passes apply and the after cursor through", async () => {
    const backfill = vi.fn(async () => backfillResult({ mode: "apply" as const }));
    await handleUsageCollect(post({}, "?codexCwd=1&apply=1&after=2026%2F11%2F01%2Frollout-a.jsonl"), deps({ backfill }));
    expect(backfill).toHaveBeenCalledWith(expect.anything(), {
      apply: true,
      after: "2026/11/01/rollout-a.jsonl",
    });
  });

  it("treats any apply value other than 1 as a dry run", async () => {
    for (const query of ["?codexCwd=1&apply=0", "?codexCwd=1&apply=yes"]) {
      const backfill = vi.fn(async () => backfillResult());
      await handleUsageCollect(post({}, query), deps({ backfill }));
      expect(backfill).toHaveBeenCalledWith(expect.anything(), { apply: false, after: null });
    }
  });

  it("rejects a bad after cursor without calling the one-shot", async () => {
    for (const query of ["?codexCwd=1&after=%00", `?codexCwd=1&after=${"a".repeat(600)}`]) {
      const backfill = vi.fn(async () => backfillResult());
      const response = await handleUsageCollect(post({}, query), deps({ backfill }));
      expect(response.status).toBe(400);
      expect(await response.json()).toEqual({ ok: false, error: "bad after" });
      expect(backfill).not.toHaveBeenCalled();
    }
  });

  it("returns the safe envelope when the one-shot throws", async () => {
    const backfill = vi.fn(async () => {
      throw new Error("boom");
    });
    const response = await handleUsageCollect(post({}, "?codexCwd=1"), deps({ backfill }));
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ ok: false, error: "usage unavailable" });
  });

  it("keeps the normal tick when codexCwd is absent", async () => {
    const backfill = vi.fn(async () => backfillResult());
    const pass = vi.fn(async () => {});
    await handleUsageCollect(post(), deps({ pass, backfill }));
    expect(pass).toHaveBeenCalled();
    expect(backfill).not.toHaveBeenCalled();
  });
});
