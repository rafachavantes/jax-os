import { createElement } from "react";
import { QueryClient, QueryClientProvider, QueryObserver } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { installTestDom } from "@/spa/testDom";

const navHarness = vi.hoisted(() => ({
  search: "kind=tmux&session=alpha&from=home",
  push: vi.fn(),
  replace: vi.fn(),
}));

vi.mock("react-router", () => ({
  useNavigate: () => (href: string, opts?: { replace?: boolean }) => {
    if (opts?.replace) navHarness.replace(href);
    else navHarness.push(href);
  },
  useSearchParams: () => [new URLSearchParams(navHarness.search)],
  useLocation: () => ({ pathname: "/tmux" }),
  Link: ({ to, children, ...rest }: { to: string; children?: unknown } & Record<string, unknown>) =>
    createElement("a", { href: to, ...rest }, children as never),
}));
vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));

import TmuxPage, { targetQueryConfig, targetQueryKey } from "./page";

function clientWithStaleDefault(): QueryClient {
  return new QueryClient({
    defaultOptions: { queries: { staleTime: 5_000, retry: false, gcTime: Infinity } },
  });
}

function jsonResponse(body: unknown) {
  return {
    ok: true,
    status: 200,
    json: async () => body,
  } as unknown as Response;
}

function targetOk(roUrl: string, target = "$1:@0.%1", incarnation = "100:1700000001") {
  return {
    ok: true,
    data: {
      selector: { kind: "tmux" as const, session: "alpha" },
      roUrl,
      sessionName: "alpha",
      observedAt: "2026-12-04T12:00:00.000Z",
      runtime: "claude" as const,
      expected: { target, incarnation },
    },
  };
}

describe("/tmux target query lifetime", () => {
  it("keys solely on selector + validation token (recording expected never forks the key)", () => {
    const first = targetQueryKey("tmux|alpha", 7);
    const second = targetQueryKey("tmux|alpha", 7);
    expect(first).toEqual(["tmux", "target", "tmux|alpha", 7]);
    expect(first).toEqual(second);
    expect(targetQueryKey("tmux|alpha", 8)).not.toEqual(first);
    expect(targetQueryConfig("tmux|alpha", 7)).toMatchObject({ staleTime: 0, refetchOnMount: "always", retry: false });
  });

  it("issues exactly one target request on an empty-cache focused mount", async () => {
    const client = clientWithStaleDefault();
    const queryFn = vi.fn().mockResolvedValue({ lifetime: { token: 1, selector: "s", expected: "" }, result: { ok: false } });
    const observer = new QueryObserver(client, {
      ...targetQueryConfig("tmux|alpha", 1),
      queryFn,
      retry: false,
    });
    const unsub = observer.subscribe(() => {});
    try {
      await vi.waitFor(() => expect(observer.getCurrentResult().status).toBe("success"));
      expect(queryFn).toHaveBeenCalledTimes(1);
    } finally {
      unsub();
    }
  });

  it("quick remount with a fresh cached result still validates again", async () => {
    const client = clientWithStaleDefault();
    const queryFn = vi.fn().mockResolvedValue({ lifetime: { token: 1, selector: "s", expected: "" }, result: { ok: false } });
    const options = { ...targetQueryConfig("tmux|alpha", 1), queryFn, retry: false };

    const first = new QueryObserver(client, options);
    const unsubFirst = first.subscribe(() => {});
    await vi.waitFor(() => expect(first.getCurrentResult().status).toBe("success"));
    expect(queryFn).toHaveBeenCalledTimes(1);
    unsubFirst();

    const second = new QueryObserver(client, options);
    const unsubSecond = second.subscribe(() => {});
    try {
      await vi.waitFor(() => expect(queryFn).toHaveBeenCalledTimes(2));
    } finally {
      unsubSecond();
    }
  });
});

describe("mounted TmuxPage focused validation & remount lifecycle (F7)", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("mounts with exactly 1 target fetch (no double-fetch after recording expected), sends expected on next poll, and stays detached on remount until deferred response resolves", async () => {
    navHarness.search = "kind=tmux&session=alpha&from=home";
    const dom = installTestDom();
    const client = clientWithStaleDefault();
    const targetUrls: string[] = [];
    let deferredSecondMount: { promise: Promise<Response>; resolve: (r: Response) => void } | null = null;

    const fetchMock = vi.fn((input: string | URL | Request) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/tmux/target")) {
        targetUrls.push(url);
        if (deferredSecondMount) return deferredSecondMount.promise;
        return Promise.resolve(jsonResponse(targetOk("https://ttyd.test/ro?arg=alpha-1", "$1:@0.%1", "100:1700000001")));
      }
      if (url.startsWith("/api/tmux/config")) {
        return Promise.resolve(jsonResponse({ ok: true, data: { configured: true, roBase: "https://ttyd.test/ro", rwBase: "https://ttyd.test/rw" } }));
      }
      if (url.startsWith("/api/mission/agents") || url.startsWith("/api/tmux/agents")) {
        return Promise.resolve(jsonResponse({ ok: true, data: [] }));
      }
      return Promise.resolve(jsonResponse({ ok: true, data: [] }));
    });
    vi.stubGlobal("fetch", fetchMock);

    try {
      // (a) Mount focused session with empty cache
      await dom.mountAsync(createElement(QueryClientProvider, { client }, createElement(TmuxPage)));
      await vi.waitFor(() => {
        const iframes = dom.findByTag("iframe");
        expect(iframes).toHaveLength(1);
        expect(iframes[0].getAttribute("src")).toBe("https://ttyd.test/ro?arg=alpha-1");
      });

      // Give React / TanStack Query extra ticks to ensure recording `expected` did NOT trigger a 2nd fetch
      await new Promise((r) => setTimeout(r, 30));
      expect(targetUrls).toHaveLength(1);
      expect(targetUrls[0]).toBe("/api/tmux/target?kind=tmux&session=alpha");

      // Subsequent poll sends the recorded `expected` query params
      await client.refetchQueries({ queryKey: ["tmux", "target"] });
      await vi.waitFor(() => expect(targetUrls).toHaveLength(2));
      const secondParams = new URLSearchParams(targetUrls[1].split("?")[1]);
      expect(secondParams.get("expectedTarget")).toBe("$1:@0.%1");
      expect(secondParams.get("expectedIncarnation")).toBe("100:1700000001");

      // (b) Unmount and immediately remount with the SAME QueryClient (fresh cached result),
      // holding the new /api/tmux/target promise unresolved.
      dom.unmount();
      let resolveDeferred!: (r: Response) => void;
      deferredSecondMount = {
        promise: new Promise<Response>((resolve) => { resolveDeferred = resolve; }),
        resolve: (r: Response) => resolveDeferred(r),
      };

      await dom.mountAsync(createElement(QueryClientProvider, { client }, createElement(TmuxPage)));
      await vi.waitFor(() => expect(targetUrls).toHaveLength(3));
      // Terminal must stay detached while deferred validation is pending (never attach to cached mount-1 response!)
      expect(dom.findByTag("iframe")).toHaveLength(0);

      // Resolve deferred response -> terminal now attaches to the fresh RO URL
      deferredSecondMount.resolve(jsonResponse(targetOk("https://ttyd.test/ro?arg=alpha-2", "$1:@0.%1", "100:1700000002")));
      await vi.waitFor(() => {
        const iframes = dom.findByTag("iframe");
        expect(iframes).toHaveLength(1);
        expect(iframes[0].getAttribute("src")).toBe("https://ttyd.test/ro?arg=alpha-2");
      });

      // Flush effects and prove recording `expected` after remount does NOT trigger a duplicate 4th request
      await new Promise((r) => setTimeout(r, 30));
      expect(targetUrls).toHaveLength(3);
    } finally {
      dom.unmount();
      client.clear();
    }
  });
});
