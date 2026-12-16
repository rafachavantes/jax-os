import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { act, createElement, useEffect } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter, useNavigate } from "react-router";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { installTestDom } from "@/spa/testDom";
import { describe, expect, it, vi } from "vitest";

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));
vi.mock("./files/FilesWorkspaceProvider", () => ({
  useFilesEditWorkspace: () => ({ dirty: false }),
  UnsavedFilesNotice: () => null,
}));
vi.mock("./Sidebar", () => ({ Sidebar: () => null }));
vi.mock("./Topbar", () => ({ Topbar: () => null }));

import { Shell } from "./Shell";

describe("Shell", () => {
  it("refreshes the shared hub when returning to Home", async () => {
    const dom = installTestDom();
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const navigateRef: { current: ReturnType<typeof useNavigate> | null } = { current: null };
    const PROJECTS = { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } };
    const HUB = { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} } };
    const fetchMock = vi.fn((url: string, init?: RequestInit) => {
      if (url.startsWith("/api/mission/changes?")) {
        return new Promise<Response>((_resolve, reject) => init?.signal?.addEventListener("abort", () => reject(new Error("aborted"))));
      }
      if (url === "/api/mission/changes") {
        return Promise.resolve({ ok: true, status: 200, json: async () => ({ ok: true, data: "revision-a" }) } as Response);
      }
      if (url === "/api/mission/projects") {
        return Promise.resolve({ ok: true, status: 200, json: async () => PROJECTS } as Response);
      }
      if (url === "/api/mission/hub") {
        return Promise.resolve({ ok: true, status: 200, json: async () => HUB } as Response);
      }
      return Promise.resolve({ ok: true, status: 200, json: async () => ({ ok: true, data: {} }) } as Response);
    });
    vi.stubGlobal("fetch", fetchMock);
    function Probe() {
      const navigate = useNavigate();
      useEffect(() => { navigateRef.current = navigate; }, [navigate]);
      return null;
    }
    const hubCalls = () => fetchMock.mock.calls.filter(([url]) => url === "/api/mission/hub").length;
    await dom.mountAsync(createElement(QueryClientProvider, { client: queryClient }, createElement(
      MemoryRouter,
      { initialEntries: ["/tmux"] },
      createElement(Shell, { initialSidebar: "expanded", initialTheme: "dark", children: createElement(Probe) }),
    )));
    // Let the real shell owner's initial revision check and hub refresh settle before counting.
    await vi.waitFor(() => {
      expect(fetchMock.mock.calls.some(([url]) => url === "/api/mission/changes")).toBe(true);
      expect(fetchMock.mock.calls.some(([url]) => url?.startsWith("/api/mission/changes?since="))).toBe(true);
      expect(hubCalls()).toBeGreaterThan(0);
      expect(queryClient.isFetching()).toBe(0);
    });
    const initialHubCalls = hubCalls();
    await act(async () => { navigateRef.current?.("/"); await Promise.resolve(); });
    await vi.waitFor(() => {
      expect(hubCalls()).toBe(initialHubCalls + 1);
    });
    dom.unmount();
    queryClient.clear();
    vi.unstubAllGlobals();
  });

  it("provides a skip link to a focusable main landmark", () => {
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } });
    queryClient.setQueryData(["mission", "projects", null], { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } });
    queryClient.setQueryData(["mission", "hub", null], { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} } });
    const html = renderToStaticMarkup(
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(
          MemoryRouter,
          { initialEntries: ["/"] },
          createElement(Shell, { initialSidebar: "expanded", initialTheme: "dark", children: null }),
        ),
      ),
    );
    expect(html).toContain('href="#main-content"');
    expect(html).toContain("skipToContent");
    expect(html).toContain('id="main-content"');
    expect(html).toContain('tabindex="-1"');
    expect(html).toContain("<main");
  });

  it("no longer imports the combined useFilesWorkspace hook (spec §3 — must use the narrow edit hook)", () => {
    const src = readFileSync(fileURLToPath(new URL("./Shell.tsx", import.meta.url)), "utf8");
    expect(src).not.toMatch(/\buseFilesWorkspace\b/);
    expect(src).toContain("useFilesEditWorkspace");
  });
});
