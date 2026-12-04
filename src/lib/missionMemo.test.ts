import { act, createElement, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { installTestDom } from "@/spa/testDom";
import { SETTINGS_QUERY_KEY } from "@/lib/settingsQuery";
import { missionQueryKey } from "@/lib/useMission";

const spyHarness = vi.hoisted(() => ({
  buildMissionCalls: [] as unknown[][],
  tmuxSearch: "kind=tmux&session=alpha&from=home",
}));

vi.mock("@/lib/mission", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/mission")>();
  return {
    ...actual,
    buildMission: (...args: Parameters<typeof actual.buildMission>) => {
      spyHarness.buildMissionCalls.push(args);
      return actual.buildMission(...args);
    },
  };
});

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(spyHarness.tmuxSearch),
  usePathname: () => "/",
}));

vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children?: unknown }) =>
    createElement("a", { href, ...rest }, children as never),
}));

// Lightweight child stubs so mounted HomeCockpit / Topbar exercise their REAL hooks,
// queries, useMemo deps and UI state updates without unrelated child polling.
vi.mock("@/components/mission/MissionBlock", () => ({ MissionBlock: () => null }));
vi.mock("@/components/mission/ServerPanel", () => ({ ServerPanel: () => null }));
vi.mock("@/components/mission/InboxStrip", () => ({ InboxStrip: () => null }));
vi.mock("@/components/mission/EventTicker", () => ({ EventTicker: () => null }));
vi.mock("@/components/mission/AfkToggle", () => ({ AfkToggle: () => null }));
vi.mock("@/components/MobileNav", () => ({ MobileNav: () => null }));
vi.mock("@/components/LanguageSelector", () => ({ LanguageSelector: () => null }));
vi.mock("@/components/ThemeToggle", () => ({ ThemeToggle: () => null }));
vi.mock("@/components/mission/ProjectsColumn", () => ({
  ProjectsColumn: ({
    filter,
    expandedDir,
    onToggleFilter,
    onToggleExpand,
  }: {
    filter?: string | null;
    expandedDir: string | null;
    onToggleFilter?: (b: "working") => void;
    onToggleExpand: (dir: string) => void;
  }) =>
    createElement(
      "div",
      { "data-testid": "projects-col", "data-filter": filter ?? "", "data-expanded": expandedDir ?? "" },
      createElement("button", { type: "button", "data-testid": "toggle-filter", onClick: () => onToggleFilter?.("working") }, "filter"),
      createElement("button", { type: "button", "data-testid": "toggle-expand", onClick: () => onToggleExpand("p1") }, "expand"),
    ),
}));

import MissionPage from "@/app/page";
import TmuxPage from "@/app/tmux/page";
import { Topbar } from "@/components/Topbar";

function jsonResponse(body: unknown, ok = true, status = ok ? 200 : 500) {
  return { ok, status, json: async () => body } as unknown as Response;
}

const PROJECTS_PAYLOAD = {
  ok: true,
  data: { reposRoot: "/home/rafa/repos", projects: [], skipped: 0 },
};
const HUB_PAYLOAD = {
  ok: true,
  data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {}, settings: { archiveAfterDays: 30 } },
};
const SETTINGS_GITHUB_ON = {
  ok: true,
  data: {
    ownerName: "Rafa",
    locale: "en-US",
    integrations: { github: true, linear: false, telegram: false },
  },
};
const SETTINGS_GITHUB_OFF = {
  ok: true,
  data: {
    ownerName: "Rafa",
    locale: "en-US",
    integrations: { github: false, linear: false, telegram: false },
  },
};

describe("buildMission memoization (real mounted renders, F8)", () => {
  afterEach(() => {
    spyHarness.buildMissionCalls.length = 0;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("does not recompute buildMission on unrelated UI state updates while cockpit prefs are unavailable, and recomputes when githubEnabled toggles", async () => {
    const dom = installTestDom();
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false, staleTime: 60_000, gcTime: Infinity } },
    });

    vi.stubGlobal("fetch", vi.fn((input: string | URL | Request) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/mission/cockpit-prefs")) {
        return Promise.resolve(jsonResponse({ ok: false, error: "prefs down" }, false, 500));
      }
      if (url.startsWith("/api/mission/projects")) return Promise.resolve(jsonResponse(PROJECTS_PAYLOAD));
      if (url.startsWith("/api/mission/hub")) return Promise.resolve(jsonResponse(HUB_PAYLOAD));
      if (url.startsWith("/api/mission/activity")) return Promise.resolve(jsonResponse({ ok: true, data: [] }));
      if (url.startsWith("/api/mission/worktrees")) return Promise.resolve(jsonResponse({ ok: true, data: {} }));
      if (url.startsWith("/api/kanban/project-counts")) return Promise.resolve(jsonResponse({ ok: true, data: {} }));
      if (url.startsWith("/api/settings")) return Promise.resolve(jsonResponse(SETTINGS_GITHUB_ON));
      return Promise.resolve(jsonResponse({ ok: true, data: {} }));
    }));

    try {
      await dom.mountAsync(createElement(QueryClientProvider, { client }, createElement(MissionPage)));

      // Wait until cockpit-prefs fails (preferencesUnavailable === true) and projects/hub/settings have landed
      await vi.waitFor(() => {
        const lastCall = spyHarness.buildMissionCalls[spyHarness.buildMissionCalls.length - 1];
        expect(lastCall?.[0]).toEqual(PROJECTS_PAYLOAD);
        expect(lastCall?.[1]).toEqual(HUB_PAYLOAD);
        expect(lastCall?.[2]).toEqual({ ok: false, error: "preferences unavailable" });
        expect(lastCall?.[5]).toBe(true);
      });

      const countBeforeUiUpdates = spyHarness.buildMissionCalls.length;

      // Trigger unrelated UI state updates (filter toggle + card expand)
      const filterBtn = dom.findByTestId("toggle-filter");
      const expandBtn = dom.findByTestId("toggle-expand");
      expect(filterBtn).not.toBeNull();
      expect(expandBtn).not.toBeNull();

      dom.click(filterBtn!);
      expect(dom.findByTestId("projects-col")?.getAttribute("data-filter")).toBe("working");
      dom.click(expandBtn!);
      expect(dom.findByTestId("projects-col")?.getAttribute("data-expanded")).toBe("p1");

      // Unrelated UI state changes must NOT recompute buildMission even while preferencesUnavailable is true
      expect(spyHarness.buildMissionCalls.length).toBe(countBeforeUiUpdates);

      // Toggling githubEnabled in the settings query cache MUST recompute buildMission
      act(() => {
        client.setQueryData(SETTINGS_QUERY_KEY, SETTINGS_GITHUB_OFF);
      });

      await vi.waitFor(() => {
        expect(spyHarness.buildMissionCalls.length).toBe(countBeforeUiUpdates + 1);
      });
      const latest = spyHarness.buildMissionCalls[spyHarness.buildMissionCalls.length - 1];
      expect(latest?.[5]).toBe(false);
    } finally {
      dom.unmount();
      client.clear();
    }
  });

  it("renders TmuxPage in detail view cleanly with zero buildMission calls", async () => {
    spyHarness.tmuxSearch = "kind=tmux&session=alpha&from=home";
    spyHarness.buildMissionCalls.length = 0;
    const dom = installTestDom();
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false, staleTime: 60_000, gcTime: Infinity } },
    });

    vi.stubGlobal("fetch", vi.fn((input: string | URL | Request) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/tmux/target")) {
        return Promise.resolve(jsonResponse({
          ok: true,
          data: {
            selector: { kind: "tmux", session: "alpha" },
            roUrl: "https://ttyd.test/ro?arg=alpha",
            sessionName: "alpha",
            observedAt: "2026-12-04T12:00:00.000Z",
            runtime: "claude",
            expected: { target: "$1:@0.%1", incarnation: "100:1700000001" },
          },
        }));
      }
      if (url.startsWith("/api/tmux/config")) {
        return Promise.resolve(jsonResponse({ ok: true, data: { configured: true, roBase: "https://ttyd.test/ro", rwBase: "https://ttyd.test/rw" } }));
      }
      return Promise.resolve(jsonResponse({ ok: true, data: [] }));
    }));

    try {
      await dom.mountAsync(createElement(QueryClientProvider, { client }, createElement(TmuxPage)));
      await vi.waitFor(() => {
        expect(dom.findByTestId("focused-view")).not.toBeNull();
        expect(dom.findByTag("iframe")).toHaveLength(1);
      });
      expect(spyHarness.buildMissionCalls.length).toBe(0);
    } finally {
      dom.unmount();
      client.clear();
    }
  });

  it("memoizes buildMission inside mounted Topbar across unrelated rerenders when projects/hub data and dataUpdatedAt are unchanged (F5)", async () => {
    spyHarness.buildMissionCalls.length = 0;
    const dom = installTestDom();
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false, staleTime: 60_000, gcTime: Infinity } },
    });
    client.setQueryData(missionQueryKey("projects"), PROJECTS_PAYLOAD);
    client.setQueryData(missionQueryKey("hub"), HUB_PAYLOAD);
    client.setQueryData(["tokens", "subscriptions"], { ok: true, data: {} });
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(jsonResponse({ ok: true, data: {} }))));

    function TopbarHarness() {
      const [sidebar, setSidebar] = useState<"expanded" | "hidden">("expanded");
      return createElement(
        "div",
        null,
        createElement(Topbar, {
          initialTheme: "dark",
          sidebar,
          onToggleSidebar: () => setSidebar((prev) => (prev === "expanded" ? "hidden" : "expanded")),
        }),
        createElement(
          "button",
          {
            type: "button",
            "data-testid": "toggle-sidebar-prop",
            onClick: () => setSidebar((prev) => (prev === "expanded" ? "hidden" : "expanded")),
          },
          "toggle",
        ),
      );
    }

    const findExpandBtn = () =>
      dom.findAll((el) => el.tagName === "BUTTON" && el.getAttribute("aria-label") === "expand");

    try {
      await dom.mountAsync(createElement(QueryClientProvider, { client }, createElement(TopbarHarness)));
      expect(spyHarness.buildMissionCalls).toHaveLength(1);
      expect(findExpandBtn()).toHaveLength(0);

      // Trigger unrelated prop/state rerender on Topbar (sidebar: expanded -> hidden)
      const toggleBtn = dom.findByTestId("toggle-sidebar-prop");
      expect(toggleBtn).not.toBeNull();
      dom.click(toggleBtn!);
      expect(findExpandBtn()).toHaveLength(1);
      expect(spyHarness.buildMissionCalls).toHaveLength(1);

      // Toggle back (sidebar: hidden -> expanded)
      dom.click(toggleBtn!);
      expect(findExpandBtn()).toHaveLength(0);
      expect(spyHarness.buildMissionCalls).toHaveLength(1);
    } finally {
      dom.unmount();
      client.clear();
    }
  });
});
