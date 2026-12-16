import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { act, createElement, useEffect } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter, useNavigate } from "react-router";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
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
    const fetchMock = vi.fn((url: string, init?: RequestInit) => {
      if (url.startsWith("/api/mission/changes?")) {
        return new Promise<Response>((_resolve, reject) => init?.signal?.addEventListener("abort", () => reject(new Error("aborted"))));
      }
      const body = url === "/api/mission/changes" ? { ok: true, data: "revision-a" } : { ok: true, data: {} };
      return Promise.resolve({ ok: true, status: 200, json: async () => body } as Response);
    });
    vi.stubGlobal("fetch", fetchMock);
    function Probe() {
      useQuery({ queryKey: ["mission", "hub", null], queryFn: async () => (await fetch("/api/mission/hub")).json() });
      const navigate = useNavigate();
      useEffect(() => { navigateRef.current = navigate; }, [navigate]);
      return null;
    }
    await dom.mountAsync(createElement(QueryClientProvider, { client: queryClient }, createElement(
      MemoryRouter,
      { initialEntries: ["/tmux"] },
      createElement(Shell, { initialSidebar: "expanded", initialTheme: "dark", children: createElement(Probe) }),
    )));
    const initialHubCalls = fetchMock.mock.calls.filter(([url]) => url === "/api/mission/hub").length;
    expect(initialHubCalls).toBeGreaterThan(0);
    await act(async () => { navigateRef.current?.("/"); await Promise.resolve(); });
    expect(fetchMock.mock.calls.filter(([url]) => url === "/api/mission/hub")).toHaveLength(initialHubCalls + 1);
    dom.unmount();
    queryClient.clear();
    vi.unstubAllGlobals();
  });

  it("provides a skip link to a focusable main landmark", () => {
    const html = renderToStaticMarkup(
      createElement(
        MemoryRouter,
        { initialEntries: ["/"] },
        createElement(Shell, { initialSidebar: "expanded", initialTheme: "dark", children: null }),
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
