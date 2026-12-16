import { act, createElement, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { installTestDom } from "@/spa/testDom";
import { SETTINGS_QUERY_KEY } from "@/lib/settingsQuery";
import { useCockpitSnapshot } from "@/lib/cockpitPrefsQuery";
import { missionQueryKey } from "@/lib/useMission";
import { MissionBoardProvider, useMissionBoard } from "@/features/mission/MissionBoardProvider";

const spyHarness = vi.hoisted(() => ({
  buildMissionCalls: [] as unknown[][],
  buildMissionBaseCalls: [] as unknown[][],
  withMissionOverlaysCalls: [] as unknown[][],
  tmuxSearch: "kind=tmux&session=alpha&from=home",
}));

vi.mock("@/features/mission/buildModel", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/features/mission/buildModel")>();
  return {
    ...actual,
    buildMissionBase: (...args: Parameters<typeof actual.buildMissionBase>) => {
      spyHarness.buildMissionBaseCalls.push(args);
      return actual.buildMissionBase(...args);
    },
  };
});

vi.mock("@/features/mission/overlays", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/features/mission/overlays")>();
  return {
    ...actual,
    withMissionOverlays: (...args: Parameters<typeof actual.withMissionOverlays>) => {
      spyHarness.withMissionOverlaysCalls.push(args);
      return actual.withMissionOverlays(...args);
    },
  };
});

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

vi.mock("react-router", () => ({
  useNavigate: () => vi.fn(),
  useSearchParams: () => [new URLSearchParams(spyHarness.tmuxSearch)],
  useLocation: () => ({ pathname: "/" }),
  Link: ({ to, children, ...rest }: { to: string; children?: unknown } & Record<string, unknown>) =>
    createElement("a", { href: to, ...rest }, children as never),
}));

const cardAttrs = (mission?: { model?: { cards?: { dir: string; pr?: unknown; retainedWorktrees?: number | null }[] } }) =>
  JSON.stringify(mission?.model?.cards?.map((c) => ({
    dir: c.dir, pr: c.pr ?? null, retainedWorktrees: c.retainedWorktrees ?? null,
  })) ?? []);

// Lightweight child stubs so mounted Home / Topbar exercise their REAL hooks, queries,
// useMemo deps and UI state updates without unrelated child polling.
vi.mock("@/components/mission/MissionBlock", () => ({ MissionBlock: () => null }));
vi.mock("@/components/mission/ServerPanel", () => ({ ServerPanel: () => null }));
vi.mock("@/components/mission/InboxStrip", () => ({
  InboxStrip: ({ mission }: { mission?: { model?: { cards?: { dir: string; pr?: unknown; retainedWorktrees?: number | null }[] } } }) =>
    createElement("div", { "data-testid": "inbox-strip", "data-cards": cardAttrs(mission) }),
}));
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
    mission,
    bucketSummary,
  }: {
    filter?: string | null;
    expandedDir: string | null;
    onToggleFilter?: (b: "working") => void;
    onToggleExpand: (dir: string) => void;
    mission?: { model?: { cards?: { dir: string; pr?: unknown; retainedWorktrees?: number | null }[] } };
    bucketSummary?: { counts?: Record<string, number> | null } | null;
  }) =>
    createElement(
      "div",
      {
        "data-testid": "projects-col",
        "data-filter": filter ?? "",
        "data-expanded": expandedDir ?? "",
        "data-cards": cardAttrs(mission),
        "data-counts": JSON.stringify(bucketSummary?.counts ?? null),
      },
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

const NOW_ISO = "2026-12-04T12:00:00.000Z";
const PROJECTS_PAYLOAD = {
  ok: true,
  data: {
    reposRoot: "/home/rafa/repos",
    skipped: 0,
    projects: [{
      dir: "p1", name: "p1", stage: "build", branch: "main", builder: "claude-code",
      gate: null, legacyGateField: false, now: "", residuals: [],
      updated: NOW_ISO, statusMtime: NOW_ISO, archived: false,
    }],
  },
};
const HUB_PAYLOAD = {
  ok: true,
  data: {
    byProject: {
      p1: {
        panes: [{
          pane: "%1", tmuxIncarnation: "1:1", session: "s1", role: "lead", live: true, working: true,
          capsule: null, pendingQuestion: null, lastEventTs: NOW_ISO, subagentCount: 0, runtime: "claude",
        }],
        codexSessions: [], codexUntracked: false, pendingQuestion: null, freshnessCount: 0,
        newestEventTs: null, timeline: [], activeRuns: [], lastRun: null, heartbeat: [], lastAction: null,
      },
    },
    historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {},
  },
};
const WORKING_COUNTS = JSON.stringify({ "needs-you": 0, stuck: 0, working: 1, idle: 0 });
const SETTINGS_GITHUB_ON = {
  ok: true,
  data: {
    ownerName: "Rafa",
    locale: "en-US",
    integrations: {
      github: true, linear: false, telegram: false,
      agents: { claude: true, codex: true, opencode: false, agy: false },
    },
  },
};
const SETTINGS_GITHUB_OFF = {
  ok: true,
  data: {
    ownerName: "Rafa",
    locale: "en-US",
    integrations: {
      github: false, linear: false, telegram: false,
      agents: { claude: true, codex: true, opencode: false, agy: false },
    },
  },
};

function BoardProbe() {
  const { base, summary, dataStamp, projectsIsError, hubIsError } = useMissionBoard();
  const cockpit = useCockpitSnapshot();
  return createElement("div", {
    "data-testid": "board-probe",
    "data-ready": base.readiness.kind,
    "data-stamp": String(dataStamp),
    "data-counts": JSON.stringify(summary.counts),
    "data-errors": `${projectsIsError}:${hubIsError}`,
    "data-cockpit-revision": cockpit.data?.data?.revision,
  });
}

function SharedHarness() {
  const [sidebar, setSidebar] = useState<"expanded" | "hidden">("expanded");
  return createElement(
    "div",
    null,
    createElement(Topbar, {
      initialTheme: "dark",
      sidebar,
      onToggleSidebar: () => setSidebar((prev) => (prev === "expanded" ? "hidden" : "expanded")),
    }),
    createElement(MissionPage),
    createElement(BoardProbe),
    createElement("button", {
      type: "button",
      "data-testid": "toggle-sidebar-prop",
      onClick: () => setSidebar((prev) => (prev === "expanded" ? "hidden" : "expanded")),
    }, "toggle"),
  );
}

describe("shared mission board state (real mounted Home + Topbar under one provider)", () => {
  afterEach(() => {
    spyHarness.buildMissionCalls.length = 0;
    spyHarness.buildMissionBaseCalls.length = 0;
    spyHarness.withMissionOverlaysCalls.length = 0;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("computes one shared base projection and updates Home metadata without another base calculation", async () => {
    const dom = installTestDom();
    const t = Date.now();
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false, staleTime: 60_000, gcTime: Infinity } },
    });
    vi.stubGlobal("fetch", vi.fn((input: string | URL | Request) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("/api/settings")) return Promise.resolve(jsonResponse(SETTINGS_GITHUB_ON));
      if (url.startsWith("/api/mission/cockpit-prefs")) {
        return Promise.resolve(jsonResponse({ ok: true, data: { revision: 1, layout: null, prScope: "mine" } }));
      }
      if (url.startsWith("/api/kanban/project-counts")) return Promise.resolve(jsonResponse({ ok: true, data: {} }));
      if (url.startsWith("/api/mission/prs")) {
        return Promise.resolve(jsonResponse({ ok: true, data: { p1: { ok: true, prs: [], truncated: false } } }));
      }
      if (url.startsWith("/api/mission/worktrees")) return Promise.resolve(jsonResponse({ ok: true, data: {} }));
      if (url.startsWith("/api/mission/activity")) return Promise.resolve(jsonResponse({ ok: true, data: [] }));
      return Promise.resolve(jsonResponse({ ok: true, data: {} }));
    }));

    client.setQueryData(missionQueryKey("projects"), PROJECTS_PAYLOAD, { updatedAt: t });
    client.setQueryData(missionQueryKey("hub"), HUB_PAYLOAD, { updatedAt: t });
    client.setQueryData(missionQueryKey("prs", "scope=mine"), { ok: true, data: { p1: { ok: true, prs: [], truncated: false } } }, { updatedAt: t });
    client.setQueryData(missionQueryKey("worktrees"), { ok: true, data: {} }, { updatedAt: t });
    client.setQueryData(["mission", "cockpit-prefs"], { ok: true, data: { revision: 1, layout: null, prScope: "mine" } }, { updatedAt: t });
    client.setQueryData(["kanban", "project-counts"], { ok: true, data: {} }, { updatedAt: t });
    client.setQueryData(SETTINGS_QUERY_KEY, SETTINGS_GITHUB_ON, { updatedAt: t });

    try {
      await dom.mountAsync(createElement(QueryClientProvider, { client }, createElement(
        MissionBoardProvider,
        null,
        createElement(SharedHarness),
      )));

      await vi.waitFor(() => {
        expect(dom.findByTestId("board-probe")?.getAttribute("data-ready")).toBe("ready");
        expect(dom.findByTestId("board-probe")?.getAttribute("data-stamp")).toBe(String(t));
        expect(dom.findByTestId("board-probe")?.getAttribute("data-counts")).toBe(WORKING_COUNTS);
      });
      expect(spyHarness.buildMissionBaseCalls).toHaveLength(1);
      expect(spyHarness.buildMissionCalls).toHaveLength(0);
      expect(dom.container.textContent).toContain("1 states.working");
      expect(dom.findByTestId("projects-col")?.getAttribute("data-counts")).toBe(WORKING_COUNTS);
      expect(dom.findByTestId("projects-col")?.getAttribute("data-cards")).toContain('"status":"ok"');
      expect(dom.findByTestId("inbox-strip")?.getAttribute("data-cards")).toContain('"status":"loading"');

      const prQuery = client.getQueryCache().find({ queryKey: missionQueryKey("prs", "scope=mine") });
      await act(async () => {
        prQuery?.setState({ data: undefined, status: "error", error: new Error("PRs unavailable"), errorUpdatedAt: t + 1 });
      });
      await vi.waitFor(() => {
        expect(dom.findByTestId("projects-col")?.getAttribute("data-cards")).toContain('"status":"error"');
      });
      spyHarness.withMissionOverlaysCalls.length = 0;
      await act(async () => {
        client.setQueryData(["mission", "cockpit-prefs"], { ok: true, data: { revision: 2, layout: null, prScope: "mine" } });
      });
      await vi.waitFor(() => {
        expect(dom.findByTestId("board-probe")?.getAttribute("data-cockpit-revision")).toBe("2");
      });
      expect(spyHarness.withMissionOverlaysCalls).toHaveLength(0);

      // A structurally equal hub success with a newer timestamp is one new base projection.
      spyHarness.buildMissionBaseCalls.length = 0;
      await act(async () => {
        client.setQueryData(missionQueryKey("hub"), JSON.parse(JSON.stringify(HUB_PAYLOAD)), { updatedAt: t + 1 });
      });
      await vi.waitFor(() => {
        expect(dom.findByTestId("board-probe")?.getAttribute("data-stamp")).toBe(String(t + 1));
        expect(spyHarness.buildMissionBaseCalls).toHaveLength(1);
      });
      expect(dom.container.textContent).toContain("1 states.working");
      expect(dom.findByTestId("projects-col")?.getAttribute("data-counts")).toBe(WORKING_COUNTS);

      // A structurally equal projects success at the next timestamp is one more base projection.
      spyHarness.buildMissionBaseCalls.length = 0;
      await act(async () => {
        client.setQueryData(missionQueryKey("projects"), JSON.parse(JSON.stringify(PROJECTS_PAYLOAD)), { updatedAt: t + 2 });
      });
      await vi.waitFor(() => {
        expect(dom.findByTestId("board-probe")?.getAttribute("data-stamp")).toBe(String(t + 2));
        expect(spyHarness.buildMissionBaseCalls).toHaveLength(1);
      });
      expect(dom.container.textContent).toContain("1 states.working");
      expect(dom.findByTestId("projects-col")?.getAttribute("data-counts")).toBe(WORKING_COUNTS);

      // Optional PR data updates Home's decorated mission with zero base projections.
      spyHarness.buildMissionBaseCalls.length = 0;
      spyHarness.withMissionOverlaysCalls.length = 0;
      await act(async () => {
        client.setQueryData(missionQueryKey("prs", "scope=mine"), {
          ok: true, data: { p1: { ok: true, prs: [], truncated: true } },
        }, { updatedAt: t + 3 });
      });
      await vi.waitFor(() => {
        expect(dom.findByTestId("projects-col")?.getAttribute("data-cards")).toContain('"truncated":true');
      });
      expect(spyHarness.buildMissionBaseCalls).toHaveLength(0);
      expect(spyHarness.withMissionOverlaysCalls.length).toBeGreaterThan(0);
      expect(dom.findByTestId("inbox-strip")?.getAttribute("data-cards")).not.toContain('"truncated":true');

      // Optional worktree data updates Home's decorated mission with zero base projections.
      spyHarness.buildMissionBaseCalls.length = 0;
      await act(async () => {
        client.setQueryData(missionQueryKey("worktrees"), {
          ok: true, data: { p1: { ok: true, count: 3, oldestAgeDays: 1 } },
        }, { updatedAt: t + 4 });
      });
      await vi.waitFor(() => {
        expect(dom.findByTestId("projects-col")?.getAttribute("data-cards")).toContain('"retainedWorktrees":3');
      });
      expect(spyHarness.buildMissionBaseCalls).toHaveLength(0);
      expect(dom.findByTestId("inbox-strip")?.getAttribute("data-cards")).not.toContain('"retainedWorktrees":3');

      // GitHub disabled changes card presentation without another base projection.
      spyHarness.buildMissionBaseCalls.length = 0;
      await act(async () => {
        client.setQueryData(SETTINGS_QUERY_KEY, SETTINGS_GITHUB_OFF, { updatedAt: t + 5 });
      });
      await vi.waitFor(() => {
        expect(dom.findByTestId("projects-col")?.getAttribute("data-cards")).toContain('"status":"disabled"');
      });
      expect(spyHarness.buildMissionBaseCalls).toHaveLength(0);

      // Parent prop changes and Home filter/expand interactions cause zero base projections.
      spyHarness.buildMissionBaseCalls.length = 0;
      const toggleProp = dom.findByTestId("toggle-sidebar-prop");
      expect(toggleProp).not.toBeNull();
      dom.click(toggleProp!);
      expect(dom.findAll((el) => el.tagName === "BUTTON" && el.getAttribute("aria-label") === "expand")).toHaveLength(1);
      expect(spyHarness.buildMissionBaseCalls).toHaveLength(0);

      const filterBtn = dom.findByTestId("toggle-filter");
      const expandBtn = dom.findByTestId("toggle-expand");
      expect(filterBtn).not.toBeNull();
      expect(expandBtn).not.toBeNull();
      dom.click(filterBtn!);
      expect(dom.findByTestId("projects-col")?.getAttribute("data-filter")).toBe("working");
      dom.click(expandBtn!);
      expect(dom.findByTestId("projects-col")?.getAttribute("data-expanded")).toBe("p1");
      expect(spyHarness.buildMissionBaseCalls).toHaveLength(0);
    } finally {
      dom.unmount();
      client.clear();
    }
  });

  it("renders TmuxPage in detail view cleanly with zero local mission joins and disabled mosaic queries", async () => {
    spyHarness.tmuxSearch = "kind=tmux&session=alpha&from=home";
    spyHarness.buildMissionCalls.length = 0;
    spyHarness.buildMissionBaseCalls.length = 0;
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
      expect(spyHarness.buildMissionBaseCalls.length).toBe(0);
    } finally {
      dom.unmount();
      client.clear();
    }
  });
});
