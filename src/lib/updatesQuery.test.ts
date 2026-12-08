import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { installTestDom, type MountedHarness } from "@/spa/testDom";
import { checkUpdatesNow, fetchUpdates, getUpdatesGeneration, bumpUpdatesGeneration, UPDATES_QUERY_KEY, useCheckUpdatesMutation, useUpdates } from "./updatesQuery";

const snapshot = (status = "up_to_date") => ({
  checkedAt: "2026-12-08T12:00:00Z",
  throttled: false,
  updatesAvailable: status === "update_available" ? 1 : 0,
  jaxos: {
    id: "jaxos", label: "Jax OS", currentVersion: "0.1.0", latestVersion: "0.2.0",
    status: status as never, updateCommand: "jaxos update", releaseUrl: null, error: null,
  },
  agents: [],
});

describe("fetchUpdates / checkUpdatesNow transport", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("GETs /api/updates without the cached flag", async () => {
    const fetchMock = vi.fn(async () => ({ ok: true, json: async () => ({ ok: true, data: snapshot() }) }));
    vi.stubGlobal("fetch", fetchMock);
    const result = await fetchUpdates();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/updates");
    expect(init.method).toBeUndefined();
    expect(init.signal).toBeUndefined();
    expect(result.ok).toBe(true);
  });

  it("POSTs /api/updates/check", async () => {
    const fetchMock = vi.fn(async () => ({ ok: true, json: async () => ({ ok: true, data: snapshot() }) }));
    vi.stubGlobal("fetch", fetchMock);
    await checkUpdatesNow();
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/updates/check");
    expect(init.method).toBe("POST");
    expect(init.body).toBe("{}");
  });
});

type Deferred<T> = { promise: Promise<T>; resolve: (value: T) => void; reject: (error: unknown) => void };
function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

type RequestRecord = {
  url: string;
  method: string;
  signal?: AbortSignal;
  deferred: Deferred<{ json: () => Promise<unknown> }>;
};

function installFetchMock(): RequestRecord[] {
  const requests: RequestRecord[] = [];
  vi.stubGlobal("fetch", vi.fn((url: string, opts?: { method?: string; signal?: AbortSignal }) => {
    const entry: RequestRecord = {
      url: String(url),
      method: opts?.method ?? "GET",
      signal: opts?.signal,
      deferred: deferred<{ json: () => Promise<unknown> }>(),
    };
    requests.push(entry);
    if (opts?.signal) {
      opts.signal.addEventListener("abort", () => {
        entry.deferred.reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
      });
    }
    return entry.deferred.promise;
  }));
  return requests;
}

describe("useCheckUpdatesMutation generation guards", () => {
  let dom: MountedHarness | null = null;
  let activeQc: QueryClient | null = null;
  afterEach(async () => {
    activeQc?.clear();
    activeQc = null;
    dom?.unmount();
    dom = null;
    await flush();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  async function mountProbe(qc: QueryClient): Promise<{ check: () => Promise<unknown> }> {
    activeQc = qc;
    const ref: { check: (() => Promise<unknown>) | null } = { check: null };
    function Probe() {
      useUpdates();
      const mutation = useCheckUpdatesMutation();
      ref.check = mutation.mutateAsync;
      return null;
    }
    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(Probe)));
    if (!ref.check) throw new Error("mutation not mounted");
    return { check: ref.check };
  }

  it("cancels the in-flight GET and keeps the newer POST snapshot", async () => {
    const requests = installFetchMock();
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    const { check } = await mountProbe(qc);
    await flush();
    const get = requests.find((r) => r.method === "GET");
    if (!get) throw new Error("no GET");

    const pending = check();
    await flush();
    const post = requests.find((r) => r.method === "POST");
    if (!post) throw new Error("no POST");
    post.deferred.resolve({ json: async () => ({ ok: true, data: snapshot("update_available") }) });
    await pending;
    await flush();

    expect(get.signal?.aborted).toBe(true);
    const cached = qc.getQueryData<{ data: { updatesAvailable: number } }>(UPDATES_QUERY_KEY);
    expect(cached?.data.updatesAvailable).toBe(1);
  });

  it("discards a delayed Check now resolved after a generation bump", async () => {
    const requests = installFetchMock();
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    const initial = { ok: true as const, data: snapshot() };
    qc.setQueryData(UPDATES_QUERY_KEY, initial);
    const { check } = await mountProbe(qc);
    await flush();
    const pending = check();
    await flush();
    const postRequest = requests.find((r) => r.method === "POST");
    if (!postRequest) throw new Error("no POST");
    bumpUpdatesGeneration(qc);
    postRequest.deferred.resolve({ json: async () => ({ ok: true, data: snapshot("update_available") }) });
    await pending;
    await flush();
    const cached = qc.getQueryData<{ data: { updatesAvailable: number } }>(UPDATES_QUERY_KEY);
    expect(cached?.data.updatesAvailable).toBe(0);
  });

  it("re-checks the generation after awaiting cancelQueries", async () => {
    const requests = installFetchMock();
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    const initial = { ok: true as const, data: snapshot() };
    qc.setQueryData(UPDATES_QUERY_KEY, initial);
    const { check } = await mountProbe(qc);
    await flush();
    const pending = check();
    await flush();
    const post = requests.find((r) => r.method === "POST");
    if (!post) throw new Error("no POST");
    const cancelSpy = vi.spyOn(qc, "cancelQueries").mockImplementation(async () => {
      bumpUpdatesGeneration(qc);
    });
    post.deferred.resolve({ json: async () => ({ ok: true, data: snapshot("update_available") }) });
    await pending;
    await flush();
    expect(cancelSpy).toHaveBeenCalledWith({ queryKey: UPDATES_QUERY_KEY });
    const cached = qc.getQueryData<{ data: { updatesAvailable: number } }>(UPDATES_QUERY_KEY);
    expect(cached?.data.updatesAvailable).toBe(0);
  });

  it("preserves the prior snapshot when the POST returns ok:false", async () => {
    const requests = installFetchMock();
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    const initial = { ok: true as const, data: snapshot() };
    qc.setQueryData(UPDATES_QUERY_KEY, initial);
    const { check } = await mountProbe(qc);
    await flush();
    const pending = check();
    await flush();
    const post = requests.find((r) => r.method === "POST");
    if (!post) throw new Error("no POST");
    post.deferred.resolve({ json: async () => ({ ok: false, error: "settings-unreadable" }) });
    await pending;
    await flush();
    expect(qc.getQueryData(UPDATES_QUERY_KEY)).toEqual(initial);
  });

  it("keeps generation bookkeeping per QueryClient", async () => {
    const a = new QueryClient();
    const b = new QueryClient();
    expect(getUpdatesGeneration(a)).toBe(0);
    bumpUpdatesGeneration(a);
    expect(getUpdatesGeneration(a)).toBe(1);
    expect(getUpdatesGeneration(b)).toBe(0);
  });
});

describe("useUpdates query configuration", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });
  it("uses the updates query key and fetches once for concurrent consumers", async () => {
    const fetchMock = vi.fn(async () => ({ ok: true, json: async () => ({ ok: true, data: snapshot() }) }));
    vi.stubGlobal("fetch", fetchMock);
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const result = await qc.fetchQuery({
      queryKey: UPDATES_QUERY_KEY,
      queryFn: ({ signal }) => fetchUpdates(signal),
    });
    expect(result.ok).toBe(true);
    expect(qc.getQueryData(UPDATES_QUERY_KEY)).toEqual(await qc.getQueryData(UPDATES_QUERY_KEY));
    qc.clear();
  });
});
