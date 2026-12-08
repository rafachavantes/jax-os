import { afterEach, describe, expect, it, vi } from "vitest";
import { agentsOf, postGeneralSettings, vaultUsable } from "./settingsQuery";

describe("postGeneralSettings", () => {
  it("PUTs the given patch to /api/settings and resolves the JSON envelope", async () => {
    const fetchMock = vi.fn(async () => ({ json: async () => ({ ok: true, data: { ownerName: "Owner" } }) }));
    const result = await postGeneralSettings({ ownerName: "Owner" }, fetchMock as unknown as typeof fetch);
    expect(fetchMock).toHaveBeenCalledWith("/api/settings", {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ownerName: "Owner" }),
    });
    expect(result).toEqual({ ok: true, data: { ownerName: "Owner" } });
  });

  it("resolves {ok:false} on a rejected fetch instead of throwing", async () => {
    const fetchMock = vi.fn(async () => { throw new Error("network down"); });
    const result = await postGeneralSettings({ ownerName: "Owner" }, fetchMock as unknown as typeof fetch);
    expect(result.ok).toBe(false);
  });
});

describe("vaultUsable (diff review e52d9e6dc555 F2)", () => {
  it("false when the flag is off", () => {
    expect(vaultUsable({ ok: true, data: { vaultPath: "/x", integrations: { vault: false } } } as never)).toBe(false);
  });
  it("false when the flag is on but vaultPath is null", () => {
    expect(vaultUsable({ ok: true, data: { vaultPath: null, integrations: { vault: true } } } as never)).toBe(false);
  });
  it("true when the flag is on and vaultPath is set", () => {
    expect(vaultUsable({ ok: true, data: { vaultPath: "/x", integrations: { vault: true } } } as never)).toBe(true);
  });
  it("false when settings hasn't loaded or failed", () => {
    expect(vaultUsable(undefined)).toBe(false);
    expect(vaultUsable({ ok: false, error: "x" })).toBe(false);
  });
});

describe("agentsOf (fail OPEN)", () => {
  it("returns the saved agents when the result is ok", () => {
    const r = { ok: true, data: { integrations: { agents: { claude: false, codex: true, opencode: false, agy: false } } } } as never;
    expect(agentsOf(r)).toEqual({ claude: false, codex: true, opencode: false, agy: false });
  });
  it("is all on while loading, when not ok, or for a payload with no integrations (never hide on unknown)", () => {
    const on = { claude: true, codex: true, opencode: true, agy: true };
    expect(agentsOf(undefined)).toEqual(on);
    expect(agentsOf({ ok: false, error: "settings-malformed" })).toEqual(on);
    expect(agentsOf({ ok: true, data: { editor_revision: "x" } } as never)).toEqual(on);
  });
});

// ---- Save-cache discipline (Task 4) ----
import { createElement } from "react";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { installTestDom, type MountedHarness } from "@/spa/testDom";
import { SETTINGS_QUERY_KEY, useGeneralSettings, useUpdateGeneralSettingsMutation } from "./settingsQuery";

type Deferred<T> = { promise: Promise<T>; resolve: (value: T) => void };
function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res) => { resolve = res; });
  return { promise, resolve };
}
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

const settingsResult = (ownerName: string, subscriptions: { claude: boolean; codex: boolean; opencodeGo: boolean; agy: boolean }) => ({
  ok: true as const,
  data: {
    ownerName, locale: "en-US" as const, reposRoot: "/home/x/repos", vaultPath: null,
    monitoredUnits: { user: [], system: [] },
    integrations: {
      linear: false, ttyd: false, webhook: false,
      agents: { claude: true, codex: false, opencode: false, agy: false },
      subscriptions, classifier: false, github: false, vault: false,
    },
    webhookConfigured: false,
    credentialsConfigured: { claude: false, codex: false, opencodeGo: false, agy: false },
    envFileState: "missing" as const,
  },
});

describe("useUpdateGeneralSettingsMutation — ordering, cancellation and convergence", () => {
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

  async function mountUpdatesProbe(qc: QueryClient): Promise<{ mutate: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"] }> {
    activeQc = qc;
    const ref: { mutate: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"] | null } = { mutate: null };
    function Probe() {
      useGeneralSettings();
      const mutation = useUpdateGeneralSettingsMutation();
      ref.mutate = mutation.mutateAsync;
      return null;
    }
    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(Probe)));
    if (!ref.mutate) throw new Error("mutation not mounted");
    return { mutate: ref.mutate };
  }

  it("never lets a stale out-of-order response overwrite the newer save and converges on the authoritative refetch", async () => {
    const requests: { url: string; method: string; deferred: Deferred<{ json: () => Promise<unknown> }> }[] = [];
    vi.stubGlobal("fetch", vi.fn((url: string, opts?: { method?: string }) => {
      const entry = { url: String(url), method: opts?.method ?? "GET", deferred: deferred<{ json: () => Promise<unknown> }>() };
      requests.push(entry);
      return entry.deferred.promise;
    }));
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    const initial = settingsResult("Initial", { claude: true, codex: false, opencodeGo: false, agy: false }) as never;
    qc.setQueryData(SETTINGS_QUERY_KEY, initial);
    const cancelSpy = vi.spyOn(qc, "cancelQueries");
    const { mutate } = await mountUpdatesProbe(qc);
    await flush();

    const first = mutate({ ownerName: "First" });
    const second = mutate({ integrations: { subscriptions: { claude: false } } });
    await flush();
    expect(requests.filter((r) => r.method === "PUT")).toHaveLength(2);
    // Resolve the NEWER save first, then the older one.
    const puts = requests.filter((r) => r.method === "PUT");
    const newer = settingsResult("Newer", { claude: false, codex: false, opencodeGo: false, agy: false }) as never;
    puts[1].deferred.resolve({ json: async () => newer });
    await flush();
    expect((qc.getQueryData(SETTINGS_QUERY_KEY) as { data: { ownerName: string } }).data.ownerName).toBe("Newer");
    expect(cancelSpy).toHaveBeenCalledWith({ queryKey: ["tokens", "subscriptions"] });

    const older = settingsResult("Older", { claude: true, codex: false, opencodeGo: false, agy: false }) as never;
    puts[0].deferred.resolve({ json: async () => older });
    await flush();
    // Still the newer save until the authoritative refetch lands.
    expect((qc.getQueryData(SETTINGS_QUERY_KEY) as { data: { ownerName: string } }).data.ownerName).toBe("Newer");

    const authoritative = settingsResult("Authoritative", { claude: false, codex: true, opencodeGo: false, agy: false }) as never;
    const get = requests.find((r) => r.method === "GET" && r !== undefined);
    if (get) {
      get.deferred.resolve({ json: async () => authoritative });
      await flush();
      expect((qc.getQueryData(SETTINGS_QUERY_KEY) as { data: { ownerName: string } }).data.ownerName).toBe("Authoritative");
    }
    await first;
    await second;
  });

  it("does not cancel the subscriptions query when a save leaves the effective meters unchanged", async () => {
    const requests: { url: string; method: string; deferred: Deferred<{ json: () => Promise<unknown> }> }[] = [];
    vi.stubGlobal("fetch", vi.fn((url: string, opts?: { method?: string }) => {
      const entry = { url: String(url), method: opts?.method ?? "GET", deferred: deferred<{ json: () => Promise<unknown> }>() };
      requests.push(entry);
      return entry.deferred.promise;
    }));
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    const initial = settingsResult("Initial", { claude: true, codex: false, opencodeGo: false, agy: false }) as never;
    qc.setQueryData(SETTINGS_QUERY_KEY, initial);
    const cancelSpy = vi.spyOn(qc, "cancelQueries");
    const { mutate } = await mountUpdatesProbe(qc);
    await flush();
    const save = mutate({ ownerName: "Renamed" });
    await flush();
    const put = requests.find((r) => r.method === "PUT");
    if (!put) throw new Error("no PUT");
    put.deferred.resolve({ json: async () => settingsResult("Renamed", { claude: true, codex: false, opencodeGo: false, agy: false }) });
    await save;
    await flush();
    expect(cancelSpy).not.toHaveBeenCalledWith({ queryKey: ["tokens", "subscriptions"] });
  });

  it("F8: shares write sequencing and in-flight burst state across TWO separate hook instances on one QueryClient", async () => {
    const requests: { url: string; method: string; deferred: Deferred<{ json: () => Promise<unknown> }> }[] = [];
    vi.stubGlobal("fetch", vi.fn((url: string, opts?: { method?: string }) => {
      const entry = { url: String(url), method: opts?.method ?? "GET", deferred: deferred<{ json: () => Promise<unknown> }>() };
      requests.push(entry);
      return entry.deferred.promise;
    }));
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    activeQc = qc;
    qc.setQueryData(SETTINGS_QUERY_KEY, settingsResult("Initial", { claude: true, codex: false, opencodeGo: false, agy: false }) as never);

    let mutateA!: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"];
    let mutateB!: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"];
    function ProbeA() {
      useGeneralSettings();
      mutateA = useUpdateGeneralSettingsMutation().mutateAsync;
      return null;
    }
    function ProbeB() {
      mutateB = useUpdateGeneralSettingsMutation().mutateAsync;
      return null;
    }
    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(ProbeA), createElement(ProbeB)));
    await flush();

    // Instance A initiates the older save; Instance B initiates the newer save.
    const first = mutateA({ ownerName: "FromA" });
    const second = mutateB({ ownerName: "FromB" });
    await flush();
    const puts = requests.filter((r) => r.method === "PUT");
    expect(puts).toHaveLength(2);

    // Resolve B (newer) first, then A (older): A must NOT overwrite B in the shared cache,
    // and authoritative GET refetch must only run once BOTH instances have settled.
    puts[1].deferred.resolve({ json: async () => settingsResult("FromB", { claude: true, codex: false, opencodeGo: false, agy: false }) });
    await flush();
    expect((qc.getQueryData(SETTINGS_QUERY_KEY) as { data: { ownerName: string } }).data.ownerName).toBe("FromB");
    expect(requests.filter((r) => r.method === "GET")).toHaveLength(0);

    puts[0].deferred.resolve({ json: async () => settingsResult("FromA", { claude: true, codex: false, opencodeGo: false, agy: false }) });
    await flush();
    expect((qc.getQueryData(SETTINGS_QUERY_KEY) as { data: { ownerName: string } }).data.ownerName).toBe("FromB");
    expect(requests.filter((r) => r.method === "GET")).toHaveLength(1);

    requests.find((r) => r.method === "GET")!.deferred.resolve({
      json: async () => settingsResult("Converged", { claude: true, codex: false, opencodeGo: false, agy: false }),
    });
    await flush();
    expect((qc.getQueryData(SETTINGS_QUERY_KEY) as { data: { ownerName: string } }).data.ownerName).toBe("Converged");
    await first;
    await second;
  });

  it("F8: cancels an actual in-flight ['tokens', 'subscriptions'] fetch before invalidation runs", async () => {
    type FetchReq = {
      url: string;
      method: string;
      signal?: AbortSignal;
      deferred: Deferred<{ json: () => Promise<unknown> }>;
    };
    const requests: FetchReq[] = [];
    vi.stubGlobal("fetch", vi.fn((url: string, opts?: { method?: string; signal?: AbortSignal }) => {
      const entry: FetchReq = {
        url: String(url),
        method: opts?.method ?? "GET",
        signal: opts?.signal,
        deferred: deferred<{ json: () => Promise<unknown> }>(),
      };
      requests.push(entry);
      return entry.deferred.promise;
    }));
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    activeQc = qc;
    qc.setQueryData(SETTINGS_QUERY_KEY, settingsResult("Initial", { claude: true, codex: false, opencodeGo: false, agy: false }) as never);

    let mutate!: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"];
    function Probe() {
      useGeneralSettings();
      useQuery({
        queryKey: ["tokens", "subscriptions"],
        queryFn: async ({ signal }) => {
          const res = await fetch("/api/tokens/subscriptions", { signal });
          return res.json();
        },
      });
      mutate = useUpdateGeneralSettingsMutation().mutateAsync;
      return null;
    }
    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(Probe)));
    await flush();

    // Verify a real in-flight subscriptions fetch is open and not yet aborted.
    const initialSubFetch = requests.find((r) => r.url === "/api/tokens/subscriptions");
    expect(initialSubFetch).toBeTruthy();
    expect(initialSubFetch!.signal?.aborted).toBe(false);

    // Save a change to effective subscriptions.
    const save = mutate({ integrations: { subscriptions: { claude: false, codex: true } } });
    await flush();
    const put = requests.find((r) => r.method === "PUT");
    expect(put).toBeTruthy();
    put!.deferred.resolve({
      json: async () => settingsResult("Updated", { claude: false, codex: true, opencodeGo: false, agy: false }),
    });
    await save;
    await flush();

    // The pre-save in-flight subscriptions fetch MUST be aborted, and a fresh refetch triggered by invalidation.
    expect(initialSubFetch!.signal?.aborted).toBe(true);
    const subFetches = requests.filter((r) => r.url === "/api/tokens/subscriptions");
    expect(subFetches.length).toBeGreaterThanOrEqual(2);

    // Even if the canceled pre-save fetch resolves late with stale data, it must not overwrite the cache.
    initialSubFetch!.deferred.resolve({ json: async () => ({ ok: true, stale: true }) });
    subFetches[subFetches.length - 1].deferred.resolve({ json: async () => ({ ok: true, stale: false }) });
    const settingsGet = requests.find((r) => r.url === "/api/settings" && r.method === "GET");
    settingsGet?.deferred.resolve({
      json: async () => settingsResult("Updated", { claude: false, codex: true, opencodeGo: false, agy: false }),
    });
    await flush();
    expect(qc.getQueryData(["tokens", "subscriptions"])).toEqual({ ok: true, stale: false });
  });

  it("F3: an older out-of-order response never cancels a subscriptions fetch started by a newer response", async () => {
    type FetchReq = {
      url: string;
      method: string;
      signal?: AbortSignal;
      deferred: Deferred<{ json: () => Promise<unknown> }>;
    };
    const requests: FetchReq[] = [];
    vi.stubGlobal("fetch", vi.fn((url: string, opts?: { method?: string; signal?: AbortSignal }) => {
      const entry: FetchReq = {
        url: String(url),
        method: opts?.method ?? "GET",
        signal: opts?.signal,
        deferred: deferred<{ json: () => Promise<unknown> }>(),
      };
      requests.push(entry);
      return entry.deferred.promise;
    }));
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    activeQc = qc;
    const allOff = { claude: false, codex: false, opencodeGo: false, agy: false };
    const claudeOn = { claude: true, codex: false, opencodeGo: false, agy: false };
    qc.setQueryData(SETTINGS_QUERY_KEY, settingsResult("Initial", allOff) as never);

    let mutate!: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"];
    function Probe() {
      const settings = useGeneralSettings();
      const anySubEnabled = settings.data?.ok
        ? Object.values(settings.data.data.integrations.subscriptions ?? allOff).some(Boolean)
        : false;
      useQuery({
        queryKey: ["tokens", "subscriptions"],
        enabled: anySubEnabled,
        queryFn: async ({ signal }) => {
          const res = await fetch("/api/tokens/subscriptions", { signal });
          return res.json();
        },
      });
      mutate = useUpdateGeneralSettingsMutation().mutateAsync;
      return null;
    }
    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(Probe)));
    await flush();

    // All meters off initially -> no subscriptions fetch yet.
    expect(requests.filter((r) => r.url === "/api/tokens/subscriptions")).toHaveLength(0);

    // Save 1 enables Claude; Save 2 changes ownerName.
    const save1 = mutate({ integrations: { subscriptions: { claude: true } } });
    const save2 = mutate({ ownerName: "Renamed" });
    await flush();
    const puts = requests.filter((r) => r.method === "PUT");
    expect(puts).toHaveLength(2);

    // Resolve Save 2 (newer) FIRST: server already merged Save 1's claude:true + Save 2's ownerName.
    // Publishing Save 2 exposes enabled Claude and starts the subscriptions fetch.
    puts[1].deferred.resolve({ json: async () => settingsResult("Renamed", claudeOn) });
    await flush();
    const subFetchesAfterSave2 = requests.filter((r) => r.url === "/api/tokens/subscriptions");
    expect(subFetchesAfterSave2).toHaveLength(1);
    const subFetchFromSave2 = subFetchesAfterSave2[0];
    expect(subFetchFromSave2.signal?.aborted).toBe(false);

    // Now resolve Save 1 (older, out-of-order): MUST NOT cancel Save 2's subscriptions fetch!
    const cancelSpy = vi.spyOn(qc, "cancelQueries");
    puts[0].deferred.resolve({ json: async () => settingsResult("Initial", claudeOn) });
    await save1;
    await save2;
    await flush();

    expect(cancelSpy).not.toHaveBeenCalledWith({ queryKey: ["tokens", "subscriptions"] });
    expect(subFetchFromSave2.signal?.aborted).toBe(false);
    expect((qc.getQueryData(SETTINGS_QUERY_KEY) as { data: { ownerName: string } }).data.ownerName).toBe("Renamed");

    // Burst-end reconciliation still settles both queries cleanly.
    const settingsGet = requests.find((r) => r.url === "/api/settings" && r.method === "GET");
    expect(settingsGet).toBeTruthy();
    settingsGet!.deferred.resolve({ json: async () => settingsResult("Renamed", claudeOn) });
    subFetchFromSave2.deferred.resolve({ json: async () => ({ ok: true, providers: ["anthropic"] }) });
    await flush();
    const finalSubFetches = requests.filter((r) => r.url === "/api/tokens/subscriptions");
    for (const req of finalSubFetches.slice(1)) {
      req.deferred.resolve({ json: async () => ({ ok: true, providers: ["anthropic"] }) });
    }
    await flush();

    expect(qc.getQueryData(["tokens", "subscriptions"])).toEqual({ ok: true, providers: ["anthropic"] });
    expect((qc.getQueryData(SETTINGS_QUERY_KEY) as { data: { ownerName: string } }).data.ownerName).toBe("Renamed");
  });
});

// ---- Updates generation coupling (Task 7) ----
import { UPDATES_QUERY_KEY, getUpdatesGeneration, useCheckUpdatesMutation } from "./updatesQuery";

const settingsWithAgents = (agents: { claude: boolean; codex: boolean; opencode: boolean; agy: boolean }) => {
  const base = settingsResult("Owner", { claude: true, codex: false, opencodeGo: false, agy: false });
  return { ...base, data: { ...base.data, integrations: { ...base.data.integrations, agents } } };
};

describe("useUpdateGeneralSettingsMutation — updates cache coupling", () => {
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

  async function mountUpdatesProbe(qc: QueryClient): Promise<{ mutate: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"] }> {
    activeQc = qc;
    const ref: { mutate: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"] | null } = { mutate: null };
    function Probe() {
      useGeneralSettings();
      ref.mutate = useUpdateGeneralSettingsMutation().mutateAsync;
      return null;
    }
    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(Probe)));
    if (!ref.mutate) throw new Error("mutation not mounted");
    return { mutate: ref.mutate };
  }

  it("an agent-toggle save bumps the updates generation and cancels/invalidates on burst settle", async () => {
    const requests: { url: string; method: string; deferred: Deferred<{ json: () => Promise<unknown> }> }[] = [];
    vi.stubGlobal("fetch", vi.fn((url: string, opts?: { method?: string }) => {
      const entry = { url: String(url), method: opts?.method ?? "GET", deferred: deferred<{ json: () => Promise<unknown> }>() };
      requests.push(entry);
      return entry.deferred.promise;
    }));
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    activeQc = qc;
    qc.setQueryData(SETTINGS_QUERY_KEY, settingsWithAgents({ claude: true, codex: true, opencode: true, agy: true }) as never);
    const generationBefore = getUpdatesGeneration(qc);
    const cancelSpy = vi.spyOn(qc, "cancelQueries");
    const invalidateSpy = vi.spyOn(qc, "invalidateQueries");
    const { mutate } = await mountUpdatesProbe(qc);
    await flush();

    const save = mutate({ integrations: { agents: { claude: false } } });
    await flush();
    const put = requests.find((r) => r.method === "PUT");
    if (!put) throw new Error("no PUT");
    put.deferred.resolve({ json: async () => settingsWithAgents({ claude: false, codex: true, opencode: true, agy: true }) });
    await save;
    await flush();
    await flush();

    expect(getUpdatesGeneration(qc)).toBeGreaterThan(generationBefore);
    expect(cancelSpy).toHaveBeenCalledWith({ queryKey: UPDATES_QUERY_KEY });
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: UPDATES_QUERY_KEY });
  });

  it("settles a delayed pre-save updates GET to idle before invalidating, even when the latest save fails", async () => {
    const requests: { url: string; method: string; deferred: Deferred<{ json: () => Promise<unknown> }> }[] = [];
    vi.stubGlobal("fetch", vi.fn((url: string, opts?: { method?: string }) => {
      const entry = { url: String(url), method: opts?.method ?? "GET", deferred: deferred<{ json: () => Promise<unknown> }>() };
      requests.push(entry);
      return entry.deferred.promise;
    }));
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    activeQc = qc;
    qc.setQueryData(SETTINGS_QUERY_KEY, settingsWithAgents({ claude: true, codex: true, opencode: true, agy: true }) as never);

    let resolveUpdates!: (value: unknown) => void;
    let updatesAborted = false;
    const updatesPromise = qc.fetchQuery({
      queryKey: UPDATES_QUERY_KEY,
      queryFn: ({ signal }) => new Promise((resolve, reject) => {
        resolveUpdates = resolve;
        signal.addEventListener("abort", () => {
          updatesAborted = true;
          reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
        });
      }),
    });
    updatesPromise.catch(() => {});

    const { mutate } = await mountUpdatesProbe(qc);
    await flush();
    const first = mutate({ integrations: { agents: { claude: false } } });
    const second = mutate({ ownerName: "Overlap" });
    await flush();
    const puts = requests.filter((r) => r.method === "PUT");
    expect(puts).toHaveLength(2);
    puts[0].deferred.resolve({ json: async () => settingsWithAgents({ claude: false, codex: true, opencode: true, agy: true }) });
    await flush();
    puts[1].deferred.resolve({ json: async () => ({ ok: false, error: "settings-malformed" }) });
    await first;
    await second;
    await flush();
    await flush();

    expect(updatesAborted).toBe(true);
    if (resolveUpdates) resolveUpdates({ ok: true, data: { updatesAvailable: 9 } });
    await flush();
    expect(qc.getQueryData(UPDATES_QUERY_KEY)).toBeUndefined();
  });

  it("discards a Check now started before an agent-toggle save", async () => {
    const requests: { url: string; method: string; deferred: Deferred<{ json: () => Promise<unknown> }> }[] = [];
    vi.stubGlobal("fetch", vi.fn((url: string, opts?: { method?: string }) => {
      const entry = { url: String(url), method: opts?.method ?? "GET", deferred: deferred<{ json: () => Promise<unknown> }>() };
      requests.push(entry);
      return entry.deferred.promise;
    }));
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    activeQc = qc;
    qc.setQueryData(SETTINGS_QUERY_KEY, settingsWithAgents({ claude: true, codex: true, opencode: true, agy: true }) as never);
    const priorUpdates = { ok: true as const, data: { checkedAt: "x", throttled: false, updatesAvailable: 0, jaxos: {} as never, agents: [] } };
    qc.setQueryData(UPDATES_QUERY_KEY, priorUpdates);

    let check!: () => Promise<unknown>;
    let save!: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"];
    function Probe() {
      useGeneralSettings();
      save = useUpdateGeneralSettingsMutation().mutateAsync;
      check = useCheckUpdatesMutation().mutateAsync;
      return null;
    }
    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(Probe)));
    await flush();

    const pendingCheck = check();
    await flush();
    const savePending = save({ integrations: { agents: { claude: false } } });
    await flush();
    const put = requests.find((r) => r.method === "PUT");
    if (!put) throw new Error("no PUT");
    put.deferred.resolve({ json: async () => settingsWithAgents({ claude: false, codex: true, opencode: true, agy: true }) });
    await savePending;
    await flush();
    const post = requests.find((r) => r.method === "POST");
    if (!post) throw new Error("no POST");
    post.deferred.resolve({ json: async () => ({ ok: true, data: { ...priorUpdates.data, updatesAvailable: 2 } }) });
    await pendingCheck;
    await flush();
    expect((qc.getQueryData(UPDATES_QUERY_KEY) as typeof priorUpdates).data.updatesAvailable).toBe(0);
  });
});
