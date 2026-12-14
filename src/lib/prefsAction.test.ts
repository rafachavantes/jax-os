import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import type { Envelope } from "@/lib/api";
import type { HubEnvelopeData, ProjectPrefs } from "@/types/workflow";
import { HUB_QUERY_KEY, nextPrefs, postPrefsPatch } from "./prefsAction";

function hubFixture(prefs: Record<string, ProjectPrefs>): Envelope<HubEnvelopeData> {
  return { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs } };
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
import { MutationCache, MutationObserver } from "@tanstack/react-query";
import {
  beginHubFetch, prefsMutationOptions, reconcileHubEnvelope, wrapPrefsMutation,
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
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null }, p2: { pinned: false, hiddenAt: null } }));
    const a = deferredProjectPrefs();
    const b = deferredProjectPrefs();
    const pa = observer(client, "p1", () => a.promise).mutate({ pinned: true }).catch(() => undefined);
    const pb = observer(client, "p2", () => b.promise).mutate({ hidden: true });
    b.resolve({ ok: true, data: { pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" } });
    await pb;
    await vi.waitFor(() => {
      const cur = client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY);
      expect(cur?.ok && cur.data.prefs.p1.pinned).toBe(true);
    });
    client.setQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY, (cur) =>
      cur && cur.ok ? { ok: true, data: { ...cur.data, historicalTruncated: true } } : cur,
    );
    a.resolve({ ok: false, error: "boom" });
    await pa;
    const after = client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY)!;
    expect(after.ok).toBe(true);
    if (after.ok) {
      expect(after.data.prefs.p1).toEqual({ pinned: false, hiddenAt: null });
      expect(after.data.prefs.p2).toEqual({ pinned: false, hiddenAt: "2026-01-01T00:00:00.000Z" });
      expect(after.data.historicalTruncated).toBe(true);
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

  it("serializes same-project writes so Request 2 never fires until Request 1 settles and 2nd write wins (F1)", async () => {
    const client = new QueryClient();
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null } }));
    const first = deferredProjectPrefs();
    const second = deferredProjectPrefs();
    const postedOrder: unknown[] = [];
    const post = vi.fn((_url: string, body: unknown) => {
      postedOrder.push(body);
      return postedOrder.length === 1 ? first.promise : second.promise;
    });

    const p1 = observer(client, "p1", post).mutate({ pinned: true });
    await vi.waitFor(() => expect(postedOrder).toHaveLength(1));

    // Queue 2nd write to same dir while 1st write's network call is still paused
    const p2 = observer(client, "p1", post).mutate({ pinned: false });
    await vi.waitFor(() => {
      // Optimistic UI immediately reflects the latest user intent (pinned: false)
      const env = client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY);
      expect(env?.ok && env.data.prefs.p1.pinned).toBe(false);
    });
    // Flush microtasks and prove Request 2 has NOT started while Request 1 is paused
    await Promise.resolve();
    await Promise.resolve();
    expect(postedOrder).toHaveLength(1);

    // Settle Request 1 -> only now should Request 2 fire
    first.resolve({ ok: true, data: { pinned: true, hiddenAt: null } });
    await p1;
    await vi.waitFor(() => expect(postedOrder).toHaveLength(2));
    expect(postedOrder).toEqual([
      { project: "p1", pinned: true },
      { project: "p1", pinned: false },
    ]);
    // Optimistic UI still shows the 2nd write while Request 2 is in flight
    expect(client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY))
      .toEqual(hubFixture({ p1: { pinned: false, hiddenAt: null } }));

    second.resolve({ ok: true, data: { pinned: false, hiddenAt: null } });
    await p2;
    expect(client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY))
      .toEqual(hubFixture({ p1: { pinned: false, hiddenAt: null } }));
  });

  it("also serializes same-project writes through postPrefsPatch (F1)", async () => {
    const client = new QueryClient();
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null } }));
    const first = deferredProjectPrefs();
    const second = deferredProjectPrefs();
    const postedOrder: unknown[] = [];
    const post = vi.fn((_url: string, body: unknown) => {
      postedOrder.push(body);
      return postedOrder.length === 1 ? first.promise : second.promise;
    });

    const p1 = postPrefsPatch(client, "p1", { pinned: true }, post);
    await vi.waitFor(() => expect(postedOrder).toHaveLength(1));

    const p2 = postPrefsPatch(client, "p1", { pinned: false }, post);
    await vi.waitFor(() => {
      const env = client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY);
      expect(env?.ok && env.data.prefs.p1.pinned).toBe(false);
    });
    await Promise.resolve();
    await Promise.resolve();
    expect(postedOrder).toHaveLength(1);

    first.resolve({ ok: true, data: { pinned: true, hiddenAt: null } });
    await p1;
    await vi.waitFor(() => expect(postedOrder).toHaveLength(2));

    second.resolve({ ok: true, data: { pinned: false, hiddenAt: null } });
    await p2;
    expect(postedOrder).toEqual([
      { project: "p1", pinned: true },
      { project: "p1", pinned: false },
    ]);
    expect(client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY))
      .toEqual(hubFixture({ p1: { pinned: false, hiddenAt: null } }));
  });

  it("retains confirmed baseline across a normal hub poll while a write is pending so rollback works on failure (F2)", async () => {
    const client = new QueryClient();
    const baseline = { pinned: false, hiddenAt: null };
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: baseline }));

    const pendingWrite = deferredProjectPrefs();
    const writePromise = observer(client, "p1", () => pendingWrite.promise)
      .mutate({ pinned: true })
      .catch(() => undefined);

    await vi.waitFor(() => {
      const env = client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY);
      expect(env?.ok && env.data.prefs.p1.pinned).toBe(true);
    });

    // Normal hub poll starts AFTER beginPrefsMutation (fetchGen > commitGen=0)
    const fetchGen = beginHubFetch(client);
    const pollBaseline = { pinned: false, hiddenAt: "2026-03-01T00:00:00.000Z" };
    const reconciled = reconcileHubEnvelope(
      client,
      fetchGen,
      hubFixture({ p1: pollBaseline }) as Extract<Envelope<HubEnvelopeData>, { ok: true }>,
    );
    client.setQueryData(HUB_QUERY_KEY, reconciled);
    // While pending, optimistic pinned:true stays overlaid on top of the updated poll baseline
    expect(reconciled.data.prefs.p1).toEqual({ pinned: true, hiddenAt: "2026-03-01T00:00:00.000Z" });

    // Now the pending write fails: must roll back cleanly to the confirmed poll baseline!
    pendingWrite.resolve({ ok: false, error: "server-error" });
    await writePromise;
    expect(client.getQueryData(HUB_QUERY_KEY)).toEqual(hubFixture({ p1: pollBaseline }));
  });

  it("reserves FIFO slot synchronously at submission across mixed entry points so a write blocked in cancelQueries is never overtaken (F1)", async () => {
    const client = new QueryClient();
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null } }));

    let releaseCancel1!: () => void;
    let cancelCalls = 0;
    const originalCancel = client.cancelQueries.bind(client);
    vi.spyOn(client, "cancelQueries").mockImplementation((...args) => {
      cancelCalls += 1;
      void originalCancel(...args);
      if (cancelCalls === 1) {
        return new Promise<void>((resolve) => { releaseCancel1 = resolve; });
      }
      return Promise.resolve();
    });

    const first = deferredProjectPrefs();
    const second = deferredProjectPrefs();
    const postedOrder: unknown[] = [];
    let serverState: ProjectPrefs = { pinned: false, hiddenAt: null };
    const post = vi.fn((_url: string, body: unknown) => {
      postedOrder.push(body);
      const patch = body as { pinned?: boolean };
      if (patch.pinned !== undefined) {
        serverState = { ...serverState, pinned: patch.pinned };
      }
      return postedOrder.length === 1 ? first.promise : second.promise;
    });

    // Write 1 enters via prefsMutationOptions (MutationObserver) and pauses inside cancelQueries
    const p1 = observer(client, "p1", post).mutate({ pinned: true });
    // While Write 1 is STILL blocked in cancelQueries, Write 2 enters via postPrefsPatch
    const p2 = postPrefsPatch(client, "p1", { pinned: false }, post);

    // Flush microtasks: Write 2's cancelQueries already resolved, yet it MUST wait behind Write 1
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(postedOrder).toHaveLength(0);

    // Unblock Write 1's cancelQueries -> Write 1's POST must fire FIRST
    releaseCancel1();
    await vi.waitFor(() => expect(postedOrder).toHaveLength(1));
    expect(postedOrder[0]).toEqual({ project: "p1", pinned: true });

    // Write 2 must STILL wait until Write 1 settles on the wire and in cache
    await Promise.resolve();
    await Promise.resolve();
    expect(postedOrder).toHaveLength(1);
    // Optimistic cache keeps Write 2's newer intent (pinned: false)
    expect(client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY))
      .toEqual(hubFixture({ p1: { pinned: false, hiddenAt: null } }));

    // Settle Write 1 -> Write 2's POST fires SECOND
    first.resolve({ ok: true, data: { pinned: true, hiddenAt: null } });
    await p1;
    await vi.waitFor(() => expect(postedOrder).toHaveLength(2));
    expect(postedOrder).toEqual([
      { project: "p1", pinned: true },
      { project: "p1", pinned: false },
    ]);

    second.resolve({ ok: true, data: { pinned: false, hiddenAt: null } });
    await p2;
    // Write 2's value wins on BOTH the server and the hub cache
    expect(serverState).toEqual({ pinned: false, hiddenAt: null });
    expect(client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY))
      .toEqual(hubFixture({ p1: { pinned: false, hiddenAt: null } }));
  });

  it("reserves FIFO slot synchronously in wrapped mutate BEFORE async MutationCache.onMutate runs (F1)", async () => {
    let releaseCacheOnMutate!: () => void;
    const cacheOnMutateGate = new Promise<void>((resolve) => {
      releaseCacheOnMutate = resolve;
    });
    const client = new QueryClient({
      mutationCache: new MutationCache({
        onMutate: async () => {
          await cacheOnMutateGate;
        },
      }),
    });
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null } }));

    const first = deferredProjectPrefs();
    const second = deferredProjectPrefs();
    const postedOrder: unknown[] = [];
    let serverState: ProjectPrefs = { pinned: false, hiddenAt: null };
    const post = vi.fn((_url: string, body: unknown) => {
      postedOrder.push(body);
      const patch = body as { pinned?: boolean };
      if (patch.pinned !== undefined) {
        serverState = { ...serverState, pinned: patch.pinned };
      }
      return postedOrder.length === 1 ? first.promise : second.promise;
    });

    const obs = observer(client, "p1", post);
    const wrapped = wrapPrefsMutation(client, "p1", {
      mutate: (patch, opts?) => {
        void obs.mutate(patch, opts).catch(() => undefined);
      },
      mutateAsync: (patch, opts?) => obs.mutate(patch, opts),
    });

    // Write 1 enters via wrapped mutate and pauses inside async MutationCache.onMutate
    wrapped.mutate({ pinned: true });
    // Before MutationCache.onMutate resolves, Write 2 enters via postPrefsPatch
    const p2 = postPrefsPatch(client, "p1", { pinned: false }, post);

    // Flush microtasks: Write 2 MUST wait behind Write 1's pre-reserved slot
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(postedOrder).toHaveLength(0);

    // Resolve MutationCache.onMutate -> Write 1 POSTs FIRST
    releaseCacheOnMutate();
    await vi.waitFor(() => expect(postedOrder).toHaveLength(1));
    expect(postedOrder[0]).toEqual({ project: "p1", pinned: true });

    // Write 2 must STILL wait until Write 1 settles
    await Promise.resolve();
    await Promise.resolve();
    expect(postedOrder).toHaveLength(1);
    expect(client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY))
      .toEqual(hubFixture({ p1: { pinned: false, hiddenAt: null } }));

    // Settle Write 1 -> Write 2 POSTs SECOND
    first.resolve({ ok: true, data: { pinned: true, hiddenAt: null } });
    await vi.waitFor(() => expect(postedOrder).toHaveLength(2));
    expect(postedOrder).toEqual([
      { project: "p1", pinned: true },
      { project: "p1", pinned: false },
    ]);

    second.resolve({ ok: true, data: { pinned: false, hiddenAt: null } });
    await p2;
    // Write 2 wins on BOTH the server and the hub cache
    expect(serverState).toEqual({ pinned: false, hiddenAt: null });
    expect(client.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY))
      .toEqual(hubFixture({ p1: { pinned: false, hiddenAt: null } }));
  });

  it("releases pre-reserved slot if MutationCache.onMutate rejects so later writes never deadlock (F1)", async () => {
    const client = new QueryClient({
      mutationCache: new MutationCache({
        onMutate: async () => {
          throw new Error("cache hook failed");
        },
      }),
    });
    client.setQueryData(HUB_QUERY_KEY, hubFixture({ p1: { pinned: false, hiddenAt: null } }));

    const post = vi.fn(async () => ({ ok: true as const, data: { pinned: true, hiddenAt: null } }));
    const obs = observer(client, "p1", post);
    const wrapped = wrapPrefsMutation(client, "p1", {
      mutate: (patch, opts?) => {
        void obs.mutate(patch, opts).catch(() => undefined);
      },
      mutateAsync: (patch, opts?) => obs.mutate(patch, opts),
    });

    await expect(wrapped.mutateAsync({ hidden: true })).rejects.toThrow("cache hook failed");
    const res = await postPrefsPatch(client, "p1", { pinned: true }, post);
    expect(res).toEqual({ ok: true, data: { pinned: true, hiddenAt: null } });
    expect(post).toHaveBeenCalledTimes(1);
  });
});
