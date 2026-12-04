import { MutationObserver, QueryClient, QueryObserver } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import type { Envelope } from "@/types/api";
import {
  AFK_QUERY_KEY,
  afkMutationOptions,
  beginAfkFetch,
  beginAfkMutation,
  commitAfkMutation,
  fetchAfkSettings,
  reconcileAfkFetch,
  type AfkSettings,
} from "./afkQuery";

type Post = (url: string, body: unknown) => Promise<Envelope<AfkSettings>>;

function seededClient(settings: AfkSettings = { enabled: false, forwardTypes: [] }): QueryClient {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: 0 } },
  });
  client.setQueryData(AFK_QUERY_KEY, { ok: true, data: settings });
  return client;
}

function deferred() {
  let resolve!: (value: Envelope<AfkSettings>) => void;
  const promise = new Promise<Envelope<AfkSettings>>((r) => { resolve = r; });
  return { promise, resolve };
}

function observer(client: QueryClient, post: Post) {
  return new MutationObserver(client, afkMutationOptions(client, { post }));
}

function cached(client: QueryClient): AfkSettings | undefined {
  const env = client.getQueryData<Envelope<AfkSettings>>(AFK_QUERY_KEY);
  return env?.ok ? env.data : undefined;
}

describe("afkQuery overlapping writes", () => {
  it("keeps the sibling field when enabled settles first", async () => {
    const client = seededClient();
    const enabledPost = deferred();
    const forwardPost = deferred();
    const a = observer(client, () => enabledPost.promise);
    const b = observer(client, () => forwardPost.promise);

    const pa = a.mutate({ enabled: true });
    const pb = b.mutate({ forwardTypes: ["question"] });
    await vi.waitFor(() => expect(cached(client)).toEqual({ enabled: true, forwardTypes: ["question"] }));

    enabledPost.resolve({ ok: true, data: { enabled: true, forwardTypes: [] } });
    await pa;
    expect(cached(client)).toEqual({ enabled: true, forwardTypes: ["question"] });

    forwardPost.resolve({ ok: true, data: { enabled: false, forwardTypes: ["question"] } });
    await pb;
    expect(cached(client)).toEqual({ enabled: true, forwardTypes: ["question"] });
  });

  it("keeps the sibling field when forwardTypes settles first", async () => {
    const client = seededClient();
    const enabledPost = deferred();
    const forwardPost = deferred();
    const a = observer(client, () => enabledPost.promise);
    const b = observer(client, () => forwardPost.promise);

    const pa = a.mutate({ enabled: true });
    const pb = b.mutate({ forwardTypes: ["attention-needed"] });
    await vi.waitFor(() => expect(cached(client)?.forwardTypes).toEqual(["attention-needed"]));

    forwardPost.resolve({ ok: true, data: { enabled: false, forwardTypes: ["attention-needed"] } });
    await pb;
    expect(cached(client)).toEqual({ enabled: true, forwardTypes: ["attention-needed"] });

    enabledPost.resolve({ ok: true, data: { enabled: true, forwardTypes: [] } });
    await pa;
    expect(cached(client)).toEqual({ enabled: true, forwardTypes: ["attention-needed"] });
  });

  it("a GET that started before a write committed cannot clobber it or the pending sibling", async () => {
    const client = seededClient();
    const staleFetchGen = beginAfkFetch(client);

    const ctx = await beginAfkMutation(client, { enabled: true });
    commitAfkMutation(client, { enabled: true, forwardTypes: [] }, ctx);
    await beginAfkMutation(client, { forwardTypes: ["question"] });

    const reconciled = reconcileAfkFetch(client, staleFetchGen, { enabled: false, forwardTypes: [] });
    expect(reconciled).toEqual({ enabled: true, forwardTypes: ["question"] });
  });

  it("invalidates once when two writes settle in the same turn", async () => {
    const client = seededClient();
    const a = observer(client, async () => ({ ok: true, data: { enabled: true, forwardTypes: [] } }));
    const b = observer(client, async () => ({ ok: true, data: { enabled: false, forwardTypes: ["question"] } }));
    const invalidate = vi.spyOn(client, "invalidateQueries");

    await Promise.all([a.mutate({ enabled: true }), b.mutate({ forwardTypes: ["question"] })]);
    expect(invalidate).toHaveBeenCalledTimes(1);
  });

  it("a structured {ok:false} failure rolls back only its own field and keeps the sibling pending", async () => {
    const client = seededClient({ enabled: false, forwardTypes: [] });
    const forwardPost = deferred();
    const enabledPost = deferred();
    const enabled = observer(client, () => enabledPost.promise);
    const forward = observer(client, () => forwardPost.promise);

    const pa = enabled.mutate({ enabled: true }).catch(() => undefined);
    const pb = forward.mutate({ forwardTypes: ["question"] });
    await vi.waitFor(() => expect(cached(client)).toEqual({ enabled: true, forwardTypes: ["question"] }));

    enabledPost.resolve({ ok: false, error: "nope" });
    await pa;
    expect(cached(client)).toEqual({ enabled: false, forwardTypes: ["question"] });

    forwardPost.resolve({ ok: true, data: { enabled: false, forwardTypes: ["question"] } });
    await pb;
    expect(cached(client)).toEqual({ enabled: false, forwardTypes: ["question"] });
  });
});

describe("fetchAfkSettings", () => {
  it("returns the reconciled envelope and reconciles before the cache boundary", async () => {
    const client = seededClient();
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ ok: true, data: { enabled: false, forwardTypes: [] } }),
    }));
    try {
      const env = await fetchAfkSettings(client);
      expect(env).toEqual({ ok: true, data: { enabled: false, forwardTypes: [] } });
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("throws on structured {ok:false} poll failure so TanStack retains cached optimistic fields and merges settlement cleanly (F5)", async () => {
    const client = seededClient({ enabled: false, forwardTypes: [] });
    const enabledPost = deferred();
    const mut = observer(client, () => enabledPost.promise);

    const pendingWrite = mut.mutate({ enabled: true });
    await vi.waitFor(() => expect(cached(client)).toEqual({ enabled: true, forwardTypes: [] }));

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ ok: false, error: "unavailable" }),
    });
    vi.stubGlobal("fetch", fetchMock);
    const queryObs = new QueryObserver(client, {
      queryKey: AFK_QUERY_KEY,
      queryFn: ({ signal }) => fetchAfkSettings(client, signal),
      retry: false,
    });
    const unsub = queryObs.subscribe(() => {});
    try {
      await queryObs.refetch();
      expect(queryObs.getCurrentResult().isError).toBe(true);
      expect(queryObs.getCurrentResult().error?.message).toBe("unavailable");
      // Cached optimistic fields stay intact instead of being replaced with {ok:false}
      expect(cached(client)).toEqual({ enabled: true, forwardTypes: [] });

      // Now settle the deferred write (stub fetch to succeed for any post-settle invalidation)
      fetchMock.mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => ({ ok: true, data: { enabled: true, forwardTypes: ["question"] } }),
      });
      enabledPost.resolve({ ok: true, data: { enabled: true, forwardTypes: ["question"] } });
      await pendingWrite;
      expect(cached(client)?.enabled).toBe(true);
    } finally {
      unsub();
      client.clear();
      vi.unstubAllGlobals();
    }
  });
});

describe("general settings query options (no 10s polling)", () => {
  it("has no refetchInterval and treats a cached {ok:false} envelope as stale so mount refetches", async () => {
    const { generalSettingsQueryOptions } = await import("./settingsQuery");
    const options = generalSettingsQueryOptions();
    expect("refetchInterval" in options).toBe(false);
    expect(options.refetchOnReconnect).toBe("always");

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ ok: true, data: { ownerName: "x" } }),
    });
    vi.stubGlobal("fetch", fetchMock);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } });
    client.setQueryData(options.queryKey, { ok: false, error: "settings-malformed" });
    const obs = new QueryObserver(client, { ...options, retry: false, gcTime: 0 } as never);
    const unsub = obs.subscribe(() => {});
    try {
      await vi.waitFor(() => expect(fetchMock).toHaveBeenCalled());
    } finally {
      unsub();
      vi.unstubAllGlobals();
    }
  });
});
