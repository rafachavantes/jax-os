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
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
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
  afterEach(() => { dom?.unmount(); dom = null; vi.unstubAllGlobals(); vi.restoreAllMocks(); });

  async function mountProbe(qc: QueryClient): Promise<{ mutate: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"] }> {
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
    const { mutate } = await mountProbe(qc);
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
    const { mutate } = await mountProbe(qc);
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
});
