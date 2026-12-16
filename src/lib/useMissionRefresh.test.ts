import { QueryClient, QueryObserver } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Envelope } from "@/lib/api";
import { fetchEnvelope } from "@/lib/api";
import type { HubEnvelopeData } from "@/types/workflow";
import { HUB_QUERY_KEY } from "./prefsAction";
import {
  MISSION_WAKE_BACKOFF_MS,
  createMissionRefresh,
  missionChangesUrl,
  type MissionRefreshController,
} from "./useMissionRefresh";

function jsonResponse(body: unknown, ok = true, status = ok ? 200 : 500) {
  return { ok, status, json: async () => body } as unknown as Response;
}

type FetchCall = {
  url: string;
  init?: RequestInit;
  resolve: (body: unknown, opts?: { ok?: boolean; status?: number }) => void;
  reject: (error: unknown) => void;
  signal?: AbortSignal | null;
};

function deferredFetch() {
  const calls: FetchCall[] = [];
  const fetchMock = vi.fn((input: string | URL | Request, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    return new Promise<Response>((resolve, reject) => {
      calls.push({
        url,
        init,
        signal: init?.signal,
        resolve: (body, opts) => resolve(jsonResponse(body, opts?.ok ?? true, opts?.status ?? (opts?.ok === false ? 500 : 200))),
        reject,
      });
    });
  });
  return { calls, fetchMock };
}

type OkHub = Extract<Envelope<HubEnvelopeData>, { ok: true }>;

function hubEnvelope(_tag: string): OkHub {
  return {
    ok: true,
    data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} },
  };
}

type Listener = () => void;
class FakeTarget {
  listeners = new Map<string, Listener[]>();
  addEventListener(type: string, fn: Listener) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }
  removeEventListener(type: string, fn: Listener) {
    this.listeners.set(type, (this.listeners.get(type) ?? []).filter((entry) => entry !== fn));
  }
  dispatch(type: string) {
    for (const fn of [...(this.listeners.get(type) ?? [])]) fn();
  }
}

const flush = async () => {
  await vi.advanceTimersByTimeAsync(0);
  await Promise.resolve();
  await vi.advanceTimersByTimeAsync(0);
};

async function until(predicate: () => boolean, label: string) {
  for (let i = 0; i < 50; i++) {
    if (predicate()) return;
    await flush();
  }
  throw new Error(`timed out waiting for ${label}`);
}

function callsTo(calls: FetchCall[], prefix: string) {
  return calls.filter((call) => call.url === prefix || call.url.startsWith(`${prefix}?`));
}

function hubCalls(calls: FetchCall[]) {
  return calls.filter((call) => call.url === "/api/mission/hub");
}

function changesCalls(calls: FetchCall[]) {
  return calls.filter((call) => call.url.startsWith("/api/mission/changes"));
}

describe("missionChangesUrl", () => {
  it("escapes the revision cursor", () => {
    expect(missionChangesUrl()).toBe("/api/mission/changes");
    expect(missionChangesUrl("a b&c=d")).toBe("/api/mission/changes?since=a%20b%26c%3Dd");
  });
});

describe("mission refresh controller", () => {
  let client: QueryClient;
  let observer: QueryObserver<OkHub, Error, OkHub, OkHub, readonly ["mission", "hub", null]>;
  let unsubscribe: () => void;
  let controller: MissionRefreshController | null;
  let detach: (() => void) | null;
  let win: FakeTarget;
  let doc: FakeTarget & { visibilityState: string };
  let calls: FetchCall[];
  let fetchMock: ReturnType<typeof deferredFetch>["fetchMock"];

  beforeEach(() => {
    vi.useFakeTimers();
    const deferred = deferredFetch();
    calls = deferred.calls;
    fetchMock = deferred.fetchMock;
    vi.stubGlobal("fetch", fetchMock);
    win = new FakeTarget();
    doc = Object.assign(new FakeTarget(), { visibilityState: "visible" });
    vi.stubGlobal("window", win);
    vi.stubGlobal("document", doc);
    client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity } } });
    client.setQueryData(HUB_QUERY_KEY, hubEnvelope("seed"));
    observer = new QueryObserver(client, {
      queryKey: HUB_QUERY_KEY,
      queryFn: ({ signal }) => fetchEnvelope<HubEnvelopeData>("/api/mission/hub", signal),
      staleTime: 60_000,
      retry: false,
    });
    unsubscribe = observer.subscribe(() => {});
    controller = null;
    detach = null;
  });

  afterEach(async () => {
    detach?.();
    unsubscribe?.();
    controller?.stop();
    await vi.advanceTimersByTimeAsync(0);
    client.clear();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  async function startController() {
    controller = createMissionRefresh(client);
    detach = controller.start();
    await until(() => callsTo(calls, "/api/mission/changes").length >= 1, "initial revision request");
    const initial = changesCalls(calls).at(-1)!;
    if (initial.url !== "/api/mission/changes") throw new Error(`unexpected initial URL ${initial.url}`);
    initial.resolve({ ok: true, data: "rev-a" });
    await until(() => hubCalls(calls).length === 1 && calls.some((call) => call.url.includes("since=rev-a")), "hub refresh and matching wait");
    hubCalls(calls)[0].resolve({ ok: true, data: hubEnvelope("one").data });
    await flush();
  }

  it("acquires the initial revision, refreshes the hub, then waits with that revision", async () => {
    controller = createMissionRefresh(client);
    detach = controller.start();
    await until(() => callsTo(calls, "/api/mission/changes").length === 1, "revision request");
    expect(changesCalls(calls)[0].url).toBe("/api/mission/changes");
    expect(hubCalls(calls)).toHaveLength(0);
    changesCalls(calls)[0].resolve({ ok: true, data: "rev a&b" });
    await until(() => hubCalls(calls).length === 1, "hub refresh");
    const hubCall = hubCalls(calls)[0];
    expect(hubCall.url).toBe("/api/mission/hub");
    await until(() => changesCalls(calls).some((call) => call.url === missionChangesUrl("rev a&b")), "wait armed");
    expect(changesCalls(calls).map((call) => call.url)).toEqual([
      "/api/mission/changes",
      "/api/mission/changes?since=rev%20a%26b",
    ]);
    expect(hubCall.signal?.aborted).toBe(false);
  });

  it("keeps waiting with the same revision after an unchanged timeout without touching the hub", async () => {
    await startController();
    const beforeHub = hubCalls(calls).length;
    const waitsBefore = changesCalls(calls).length;
    const timeoutWait = changesCalls(calls).at(-1)!;
    timeoutWait.resolve({ ok: true, data: "rev-a" });
    await until(() => changesCalls(calls).length === waitsBefore + 1, "next wait");
    expect(hubCalls(calls).length).toBe(beforeHub);
    expect(changesCalls(calls).at(-1)!.url).toBe(missionChangesUrl("rev-a"));
  });

  it("refreshes the hub and re-arms with the new revision when the wait returns a changed revision", async () => {
    await startController();
    const changedWait = changesCalls(calls).at(-1)!;
    changedWait.resolve({ ok: true, data: "rev-b" });
    await until(() => hubCalls(calls).length === 2, "targeted hub refresh");
    hubCalls(calls)[1].resolve({ ok: true, data: hubEnvelope("two").data });
    await until(() => changesCalls(calls).some((call) => call.url === missionChangesUrl("rev-b")), "wait re-armed");
    expect(changesCalls(calls).at(-1)!.url).toBe(missionChangesUrl("rev-b"));
    expect(calls.filter((call) => call.url.includes("mission/projects"))).toHaveLength(0);
  });

  it("lets the newest revision supersede a held older hub read and ignores the older response settling last", async () => {
    controller = createMissionRefresh(client);
    detach = controller.start();
    await until(() => changesCalls(calls).length === 1, "revision request");
    changesCalls(calls)[0].resolve({ ok: true, data: "rev-a" });
    await until(() => hubCalls(calls).length === 1 && changesCalls(calls).length === 2, "first hub read and wait");
    const oldHubRead = hubCalls(calls)[0];
    const oldWait = changesCalls(calls)[1];

    oldWait.resolve({ ok: true, data: "rev-b" });
    await until(() => hubCalls(calls).length === 2, "superseding hub read");
    expect(oldHubRead.signal?.aborted).toBe(true);
    const current = () => observer.getCurrentResult();
    expect(current().data).toEqual(hubEnvelope("seed"));
    const freshHubRead = hubCalls(calls)[1];
    freshHubRead.resolve({ ok: true, data: hubEnvelope("fresh-b").data });
    await until(() => {
      const data = current().data;
      return data?.ok === true && data.data.tmuxSource === "ok";
    }, "fresh hub applied");
    const fresh = current().data;
    expect(fresh).toEqual(hubEnvelope("fresh-b"));

    oldHubRead.resolve({ ok: true, data: hubEnvelope("stale-a").data });
    await flush();
    await flush();
    expect(current().data).toBe(fresh);
    expect(current().data).toEqual(hubEnvelope("fresh-b"));
  });

  it("coalesces a focus return that fires both visibilitychange and focus into one hub GET", async () => {
    await startController();
    doc.visibilityState = "hidden";
    doc.dispatch("visibilitychange");
    await flush();
    const hiddenWait = changesCalls(calls).at(-1)!;
    expect(hiddenWait.signal?.aborted).toBe(true);
    const hubBefore = hubCalls(calls).length;

    doc.visibilityState = "visible";
    doc.dispatch("visibilitychange");
    win.dispatch("focus");
    await until(() => changesCalls(calls).length === 3, "visible period revision");
    const freshRevision = changesCalls(calls)[2];
    expect(freshRevision.url).toBe("/api/mission/changes");
    freshRevision.resolve({ ok: true, data: "rev-c" });
    await until(() => hubCalls(calls).length === hubBefore + 1 && changesCalls(calls).some((call) => call.url === missionChangesUrl("rev-c")), "single refreshed hub read and wait");
    expect(hubCalls(calls).length).toBe(hubBefore + 1);
  });

  it("refreshes on window focus even without a visibility change, coalescing duplicate triggers and unrelated keys", async () => {
    await startController();
    const otherCalls: FetchCall[] = [];
    const otherObserver = new QueryObserver(client, {
      queryKey: ["mission", "projects", null],
      queryFn: () => new Promise<Envelope<unknown>>((resolve) => {
        otherCalls.push({ resolve: (body) => resolve(body as Envelope<unknown>), reject: () => {}, url: "other" });
      }),
      staleTime: 60_000,
      retry: false,
    });
    client.setQueryData(["mission", "projects", null], { ok: true, data: [] });
    const unsubOther = otherObserver.subscribe(() => {});
    try {
      const hubBefore = hubCalls(calls).length;
      const waitsBefore = changesCalls(calls).length;
      win.dispatch("focus");
      await until(() => hubCalls(calls).length === hubBefore + 1, "focus hub refresh");
      const held = hubCalls(calls).at(-1)!;
      win.dispatch("focus");
      win.dispatch("online");
      controller!.homeEnter();
      await flush();
      expect(hubCalls(calls).length).toBe(hubBefore + 1);
      expect(changesCalls(calls).length).toBe(waitsBefore);
      expect(otherCalls).toHaveLength(0);
      held.resolve({ ok: true, data: hubEnvelope("focused").data });
      await flush();
    } finally {
      unsubOther();
    }
  });

  it("refreshes once on return to Home without replacing the active wait", async () => {
    await startController();
    const hubBefore = hubCalls(calls).length;
    const waitsBefore = changesCalls(calls).length;
    controller!.homeEnter();
    await until(() => hubCalls(calls).length === hubBefore + 1, "home hub refresh");
    expect(changesCalls(calls).length).toBe(waitsBefore);
    hubCalls(calls).at(-1)!.resolve({ ok: true, data: hubEnvelope("home").data });
    await flush();
  });

  it("stops the wait on hide and unmount, ignores late responses, and has no active wait while hidden", async () => {
    await startController();
    const lateWait = changesCalls(calls).at(-1)!;
    const hubBefore = hubCalls(calls).length;
    doc.visibilityState = "hidden";
    doc.dispatch("visibilitychange");
    await flush();
    expect(lateWait.signal?.aborted).toBe(true);
    lateWait.resolve({ ok: true, data: "rev-late" });
    win.dispatch("focus");
    controller!.homeEnter();
    await flush();
    expect(hubCalls(calls).length).toBe(hubBefore);
    expect(changesCalls(calls).length).toBe(2);

    doc.visibilityState = "visible";
    doc.dispatch("visibilitychange");
    await until(() => changesCalls(calls).length === 3, "resumed visible lifetime");
    detach!();
    detach = null;
    const resumeWait = changesCalls(calls)[2];
    resumeWait.resolve({ ok: true, data: "rev-d" });
    await flush();
    expect(hubCalls(calls).length).toBe(hubBefore);
    expect(changesCalls(calls).length).toBe(3);
  });

  it("starts no wait on a hidden tab and refreshes only when it becomes visible", async () => {
    doc.visibilityState = "hidden";
    controller = createMissionRefresh(client);
    detach = controller.start();
    await flush();
    expect(changesCalls(calls)).toHaveLength(0);
    win.dispatch("focus");
    controller.homeEnter();
    await flush();
    expect(changesCalls(calls)).toHaveLength(0);
    expect(hubCalls(calls)).toHaveLength(0);

    doc.visibilityState = "visible";
    doc.dispatch("visibilitychange");
    await until(() => changesCalls(calls).length === 1, "visible revision request");
    changesCalls(calls)[0].resolve({ ok: true, data: "rev-v" });
    await until(() => hubCalls(calls).length === 1 && changesCalls(calls).length === 2, "visible hub refresh and wait");
  });

  it.each([
    ["503", (call: FetchCall) => call.resolve({ ok: false, error: "too many waiters" }, { ok: false, status: 503 })],
    ["network failure", (call: FetchCall) => call.reject(new Error("offline"))],
  ])("backs off 10 seconds after a %s and retries, with the regular hub poll still available", async (_label, fail) => {
    await startController();
    const waitCall = changesCalls(calls).at(-1)!;
    fail(waitCall);
    await flush();
    expect(changesCalls(calls).length).toBe(2);
    // The wake failure never disables the shared hub query: the regular poll still runs.
    const hubBefore = hubCalls(calls).length;
    expect(client.getQueryCache().find({ queryKey: HUB_QUERY_KEY, exact: true })?.getObserversCount()).toBeGreaterThan(0);
    void observer.refetch();
    await until(() => hubCalls(calls).length === hubBefore + 1, "regular hub poll after wake failure");
    hubCalls(calls).at(-1)!.resolve({ ok: true, data: hubEnvelope("poll").data });
    await flush();

    await vi.advanceTimersByTimeAsync(MISSION_WAKE_BACKOFF_MS - 1);
    expect(changesCalls(calls).length).toBe(2);
    await vi.advanceTimersByTimeAsync(1);
    await until(() => changesCalls(calls).length === 3, "retry after backoff");
    expect(changesCalls(calls).at(-1)!.url).toBe("/api/mission/changes");
  });

  it("aborts the backoff timer when hidden so a failed wait never retries in the background", async () => {
    await startController();
    changesCalls(calls).at(-1)!.resolve({ ok: false, error: "unavailable" }, { ok: false, status: 503 });
    await flush();
    expect(changesCalls(calls).length).toBe(2);
    doc.visibilityState = "hidden";
    doc.dispatch("visibilitychange");
    await vi.advanceTimersByTimeAsync(MISSION_WAKE_BACKOFF_MS * 2);
    await flush();
    expect(changesCalls(calls).length).toBe(2);
  });
});
