import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import type { Envelope } from "@/lib/api";
import type { HubEnvelopeData, ProjectPrefs } from "@/types/workflow";
import { HUB_QUERY_KEY, nextPrefs, postPrefsPatch } from "./prefsAction";

function hubFixture(prefs: Record<string, ProjectPrefs>): Envelope<HubEnvelopeData> {
  return { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs, settings: { archiveAfterDays: 30 } } };
}

describe("nextPrefs (mirrors setProjectPrefs' own patch semantics, src/server/db/workflows.ts)", () => {
  it("hidden:true stamps hiddenAt, hidden:false clears it, pinned never touches hiddenAt", () => {
    const now = new Date("2026-09-19T12:00:00.000Z");
    expect(nextPrefs({ pinned: false, hiddenAt: null }, { hidden: true }, now)).toEqual({ pinned: false, hiddenAt: now.toISOString() });
    expect(nextPrefs({ pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" }, { hidden: false }, now)).toEqual({ pinned: false, hiddenAt: null });
    expect(nextPrefs({ pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" }, { pinned: true }, now)).toEqual({ pinned: true, hiddenAt: "2026-01-01T00:00:00.000Z" });
  });
});

// Item 2 (optimistic hide/pin): a pure handler test proving the optimistic cache patch is
// applied BEFORE the POST resolves, and rolled back on failure — using a real QueryClient
// (no React, no jsdom), same convention as src/lib/api.test.ts.
describe("postPrefsPatch (item 2, no jsdom)", () => {
  it("patches the hub query cache before the POST resolves, then invalidates on success", async () => {
    const client = new QueryClient();
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null } }));
    let resolvePost!: (v: Envelope<ProjectPrefs>) => void;
    const post = () => new Promise<Envelope<ProjectPrefs>>((resolve) => { resolvePost = resolve; });
    const promise = postPrefsPatch(client, "p1", { pinned: true }, post);

    // Optimistic: applied before the POST settles (after cancelQueries resolves).
    await vi.waitFor(() => {
      expect(client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY))
        .toEqual(hubFixture({ p1: { pinned: true, hiddenAt: null } }));
    });

    resolvePost({ ok: true, data: { pinned: true, hiddenAt: null } });
    await promise;
    expect(client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY)).toEqual(hubFixture({ p1: { pinned: true, hiddenAt: null } }));
  });

  it("rolls back to the pre-patch snapshot on failure", async () => {
    const client = new QueryClient();
    const snapshot = hubFixture({ p1: { pinned: false, hiddenAt: null } });
    client.setQueryData(HUB_QUERY_KEY, snapshot);
    const post = async (): Promise<Envelope<ProjectPrefs>> => ({ ok: false, error: "network error" });
    const result = await postPrefsPatch(client, "p1", { hidden: true }, post);
    expect(result).toEqual({ ok: false, error: "network error" });
    expect(client.getQueryData(HUB_QUERY_KEY)).toEqual(snapshot);
  });

  it("still posts when the hub query hasn't resolved yet, without touching the (empty) cache", async () => {
    const client = new QueryClient();
    const post = async (): Promise<Envelope<ProjectPrefs>> => ({ ok: true, data: { pinned: true, hiddenAt: null } });
    const result = await postPrefsPatch(client, "p1", { pinned: true }, post);
    expect(result).toEqual({ ok: true, data: { pinned: true, hiddenAt: null } });
    expect(client.getQueryData(HUB_QUERY_KEY)).toBeUndefined();
  });
});

// --- Wave 4B Task 3: race-proof prefs reconciliation -------------------------------
import { MutationObserver } from "@tanstack/react-query";
import {
  beginHubFetch, prefsMutationOptions, reconcileHubEnvelope,
} from "./prefsAction";

function deferredProjectPrefs() {
  let resolve!: (v: Envelope<ProjectPrefs>) => void;
  const promise = new Promise<Envelope<ProjectPrefs>>((r) => { resolve = r; });
  return { promise, resolve };
}

function observer(client: QueryClient, dir: string, post: (url: string, body: unknown) => Promise<Envelope<ProjectPrefs>>) {
  return new MutationObserver(client, prefsMutationOptions(client, dir, post));
}

describe("prefsAction reconciliation (Wave 4B Task 3)", () => {
  it("uses the real hub query key ['mission','hub',null]", () => {
    expect(HUB_QUERY_KEY).toEqual(["mission", "hub", null]);
  });

  it("awaits cancelQueries before writing the optimistic cache value", async () => {
    const client = new QueryClient();
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null } }));
    let releaseCancel!: () => void;
    const original = client.cancelQueries.bind(client);
    const cancelSpy = vi.spyOn(client, "cancelQueries").mockImplementation((...args) => {
      void original(...args);
      return new Promise<void>((resolve) => { releaseCancel = resolve; });
    });
    const post = async (): Promise<Envelope<ProjectPrefs>> => ({ ok: true, data: { pinned: true, hiddenAt: null } });
    const promise = postPrefsPatch(client, "p1", { pinned: true }, post);
    expect(client.getQueryData(HUB_QUERY_KEY)).toEqual(hubFixture({ p1: { pinned: false, hiddenAt: null } }));
    releaseCancel();
    await vi.waitFor(() => {
      expect(client.getQueryData(HUB_QUERY_KEY)).toEqual(hubFixture({ p1: { pinned: true, hiddenAt: null } }));
    });
    await promise;
    expect(cancelSpy).toHaveBeenCalled();
  });

  it("error rollback preserves a concurrent dir2 edit and newer hub fields", async () => {
    const client = new QueryClient();
    const base = hubFixture({ p1: { pinned: false, hiddenAt: null }, p2: { pinned: false, hiddenAt: null } }) as Extract<Envelope<HubEnvelopeData>, { ok: true }>;
    const seeded = { ok: true as const, data: { ...base.data, settings: { archiveAfterDays: 45 } } };
    client.setQueryData(HUB_QUERY_KEY, seeded);
    const a = deferredProjectPrefs();
    const b = deferredProjectPrefs();
    const pa = observer(client, "p1", () => a.promise).mutate({ pinned: true }).catch(() => undefined);
    const pb = observer(client, "p2", () => b.promise).mutate({ hidden: true });
    b.resolve({ ok: true, data: { pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" } });
    await pb;
    a.resolve({ ok: false, error: "boom" });
    await pa;
    const result = client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY)!;
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.data.prefs.p1).toEqual({ pinned: false, hiddenAt: null });
      expect(result.data.prefs.p2).toEqual({ pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" });
      expect(result.data.settings.archiveAfterDays).toBe(45);
    }
  });

  it("project A settling while B is pending never wipes B's optimistic state", async () => {
    const client = new QueryClient();
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null }, p2: { pinned: false, hiddenAt: null } }));
    const b = deferredProjectPrefs();
    const pa = observer(client, "p1", async () => ({ ok: true, data: { pinned: true, hiddenAt: null } })).mutate({ pinned: true });
    const pb = observer(client, "p2", () => b.promise).mutate({ hidden: true });
    await pa;
    const mid = client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY)!;
    expect(mid.ok && mid.data.prefs.p2).toEqual({ pinned: false, hiddenAt: expect.any(String) });
    b.resolve({ ok: true, data: { pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" } });
    await pb;
  });

  it("two overlapping same-project failures restore the true confirmed value, never the first optimistic one", async () => {
    const client = new QueryClient();
    const original = { pinned: false, hiddenAt: null };
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: original }));
    const a = deferredProjectPrefs();
    const b = deferredProjectPrefs();
    const pa = observer(client, "p1", () => a.promise).mutate({ pinned: true }).catch(() => undefined);
    const pb = observer(client, "p1", () => b.promise).mutate({ hidden: true }).catch(() => undefined);
    a.resolve({ ok: false, error: "first" });
    await pa;
    b.resolve({ ok: false, error: "second" });
    await pb;
    expect(client.getQueryData(HUB_QUERY_KEY)).toEqual(hubFixture({ p1: original }));
  });

  it("a hub poll spanning A's success while B is pending keeps both A confirmed and B pending", async () => {
    const client = new QueryClient();
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null }, p2: { pinned: false, hiddenAt: null } }));
    const fetchGen = beginHubFetch(client); // poll started
    const b = deferredProjectPrefs();
    const pa = observer(client, "p1", async () => ({ ok: true, data: { pinned: true, hiddenAt: null } })).mutate({ pinned: true });
    const pb = observer(client, "p2", () => b.promise).mutate({ hidden: true });
    await pa;
    const reconciled = reconcileHubEnvelope(client, fetchGen, hubFixture({ p1: { pinned: false, hiddenAt: null }, p2: { pinned: false, hiddenAt: null } }) as Extract<Envelope<HubEnvelopeData>, { ok: true }>);
    expect(reconciled.data.prefs.p1).toEqual({ pinned: true, hiddenAt: null });
    expect(reconciled.data.prefs.p2).toEqual({ pinned: false, hiddenAt: expect.any(String) });
    b.resolve({ ok: true, data: { pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" } });
    await pb;
  });

  it("a stale GET arriving between two overlapping writes keeps the optimistic values", async () => {
    const client = new QueryClient();
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null }, p2: { pinned: false, hiddenAt: null } }));
    const fetchGen = beginHubFetch(client);
    const a = deferredProjectPrefs();
    const b = deferredProjectPrefs();
    const pa = observer(client, "p1", () => a.promise).mutate({ pinned: true });
    const pb = observer(client, "p2", () => b.promise).mutate({ hidden: true });
    await vi.waitFor(() => {
      const env = client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY);
      expect(env?.ok && env.data.prefs.p1.pinned).toBe(true);
      expect(env?.ok && env.data.prefs.p2.hiddenAt).not.toBeNull();
    });
    const reconciled = reconcileHubEnvelope(client, fetchGen, hubFixture({
      p1: { pinned: false, hiddenAt: null }, p2: { pinned: false, hiddenAt: null },
    }) as Extract<Envelope<HubEnvelopeData>, { ok: true }>);
    expect(reconciled.data.prefs.p1.pinned).toBe(true);
    expect(reconciled.data.prefs.p2.hiddenAt).not.toBeNull();
    a.resolve({ ok: true, data: { pinned: true, hiddenAt: null } });
    b.resolve({ ok: true, data: { pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" } });
    await Promise.all([pa, pb]);
  });

  it("two writes settling in the same turn invalidate the hub once", async () => {
    const client = new QueryClient();
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null }, p2: { pinned: false, hiddenAt: null } }));
    const invalidate = vi.spyOn(client, "invalidateQueries");
    const a = deferredProjectPrefs();
    const b = deferredProjectPrefs();
    const pa = observer(client, "p1", () => a.promise).mutate({ pinned: true }).catch(() => undefined);
    const pb = observer(client, "p2", () => b.promise).mutate({ hidden: true });
    a.resolve({ ok: true, data: { pinned: true, hiddenAt: null } });
    b.resolve({ ok: true, data: { pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" } });
    await Promise.all([pa, pb]);
    expect(invalidate).toHaveBeenCalledTimes(1);
  });
});
