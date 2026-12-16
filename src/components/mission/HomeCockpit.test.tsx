import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { installTestDom } from "@/spa/testDom";

const harness = vi.hoisted(() => ({
  results: new Map<string, { data: unknown; isError: boolean; error?: unknown; dataUpdatedAt?: number; errorUpdatedAt?: number }>(),
  calls: [] as { key: string; enabled?: boolean }[],
}));

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string, values?: Record<string, unknown>) =>
    values && typeof values.count === "number" ? `${key}:${values.count}` : key,
  useLocale: () => "en-US",
}));
vi.mock("@tanstack/react-query", () => ({
  useMutation: () => ({ mutate: vi.fn(), mutateAsync: vi.fn(), isPending: false, isError: false, error: null }),

  useQueryClient: () => ({ getQueryData: () => undefined, setQueryData: vi.fn(), cancelQueries: vi.fn().mockResolvedValue(undefined), invalidateQueries: vi.fn().mockResolvedValue(undefined), removeQueries: vi.fn() }),
  useQuery: (opts: { queryKey: unknown[]; enabled?: boolean }) => {
    const key = opts.queryKey.join(":");
    harness.calls.push({ key, enabled: opts.enabled });
    const entry = harness.results.get(key);
    return entry
      ? { dataUpdatedAt: 0, errorUpdatedAt: 0, error: undefined, ...entry }
      : { data: undefined, isError: false, error: undefined, dataUpdatedAt: 0, errorUpdatedAt: 0 };
  },
}));

import MissionPage, { HOME_SNAPSHOT_KEY, homeViewClickPlan, homeViewHref, parseHomeView, readHomeLocation } from "@/app/page";
import { MissionBoardProvider } from "@/features/mission/MissionBoardProvider";
import {
  mkActivity, mkHubProject, mkPane, mkProject, mkSeat, mkSplit, runSummary, U,
} from "@/lib/multiSessionFixtures";

const PROJECT = {
  dir: "Alpha", name: "Alpha", stage: "build", gate: null, legacyGateField: false,
  builder: "claude-code", branch: "main", updated: "2026-11-18T10:00:00.000Z", now: "working",
  residuals: [], statusMtime: "2026-11-18T10:00:00.000Z", archived: false,
};
const HUB = {
  byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok",
  // Pinned: an idle project with no session or run would otherwise collapse off the board.
  prefs: { Alpha: { pinned: true, hiddenAt: null } },
};
const COCKPIT = { ok: true, data: { revision: 1, layout: null, prScope: "mine" } };

function seed(over: Record<string, { data: unknown; isError: boolean; error?: unknown; dataUpdatedAt?: number; errorUpdatedAt?: number }> = {}) {
  harness.results.clear();
  harness.calls.length = 0;
  const base: Record<string, { data: unknown; isError: boolean; error?: unknown; dataUpdatedAt?: number; errorUpdatedAt?: number }> = {
    "mission:cockpit-prefs": { data: COCKPIT, isError: false },
    "mission:projects:": { data: { ok: true, data: { projects: [PROJECT], skipped: 0, reposRoot: "/repos" } }, isError: false },
    "mission:hub:": { data: { ok: true, data: HUB }, isError: false },
    "mission:activity:": { data: { ok: true, data: [] }, isError: false },
    "mission:worktrees:": { data: { ok: true, data: {} }, isError: false },
    "mission:alerts": { data: { ok: true, data: [] }, isError: false },
    "mission:alerts:null": { data: { ok: true, data: [] }, isError: false },
    "health:latest": { data: { ok: true, data: { latest: null } }, isError: false },
    "mission-block:current": { data: { ok: true, data: null }, isError: false },
  };
  for (const [key, value] of Object.entries({ ...base, ...over })) harness.results.set(key, value);
}

const renderPage = () => createElement(MissionBoardProvider, null, createElement(MissionPage));
const render = () => renderToStaticMarkup(renderPage());

beforeEach(() => {
  seed();
});

describe("Home cockpit hierarchy (M2 plan Task 5, spec AC1/AC2/AC10)", () => {  it("keeps the duplicate permanent count row out and renders the compact Projects controls", () => {
    const html = render();
    expect(html).toContain("projects-controls");
    expect(html).toContain("server-strip");
    expect(html).not.toContain("pitHint");
  });

  it("puts navigation and filters in the card toolbar and server resources last", () => {
    seed({ "mission:prs:scope=mine": { data: { ok: true, data: { Alpha: { ok: true, prs: [], truncated: false } } }, isError: false } });
    const html = render();
    const controls = html.slice(html.indexOf('data-testid="projects-controls"'), html.indexOf('class="project-grid"'));
    expect(controls).toContain('aria-label="label"');
    expect(controls).toContain("controls.filter");
    expect(controls).toContain("controls.mine");
    expect(controls).toContain("controls.display");
    expect(html.indexOf('data-testid="server-strip"')).toBeGreaterThan(html.indexOf('href="/audit"'));
  });

  it("local cards, attention and resources render while the PR query is still unresolved", () => {
    // No "mission:prs:scope=mine" entry: the query is in flight/delayed.
    const html = render();
    expect(html).toContain("Alpha");
    expect(html).toContain("server-strip");
    expect(html).toContain("home-projects");
    expect(html).toContain("home-activity");
    expect(harness.calls.some((c) => c.key === "mission:prs:scope=mine")).toBe(true);
  });

  it("preferences unavailable: no PR request is issued and the board carries the explicit unavailable state", () => {
    seed({ "mission:cockpit-prefs": { data: undefined, isError: true } });
    const html = render();
    expect(harness.calls.filter((c) => c.key.startsWith("mission:prs:")).every((c) => c.enabled === false)).toBe(true);
    expect(html).toContain("controls.unavailable");
    expect(html).toContain('data-width="third"');
  });

  it("Mine/All scope comes from the preference snapshot and keys the PR query", () => {
    seed({ "mission:cockpit-prefs": { data: { ok: true, data: { revision: 2, layout: null, prScope: "all" } }, isError: false } });
    render();
    expect(harness.calls.some((c) => c.key === "mission:prs:scope=all")).toBe(true);
  });

  it("?view stores the Activity selection while preserving other URL parameters, and both surfaces stay mounted", () => {
    expect(parseHomeView("view=activity&foo=1")).toBe("activity");
    expect(parseHomeView("foo=1")).toBe("projects");
    expect(homeViewHref("/", "view=activity&foo=1", "projects")).toBe("/?view=projects&foo=1");
    expect(homeViewHref("/", "", "activity")).toBe("/?view=activity");
    const html = render();
    expect(html).toContain("view=projects");
    expect(html).toContain("view=activity");
    expect(html).toContain("home-projects");
    expect(html).toContain("home-activity");
    expect(html).toMatch(/home-projects"[^>]*class="flex/);
    expect(html).toMatch(/home-activity"[^>]*class="hidden"/);
  });

  it("the mission block is collapsible (details) so progress is reachable without a large permanent area", () => {
    seed({
      "mission-block:current": { data: { ok: true, data: {
        id: 1, name: "M", goal: "g", statusLine: "s", state: "active",
        startedAt: "2026-11-18T00:00:00.000Z", endedAt: null, autonomous: false,
        milestones: [{ title: "m1", state: "done" }],
      } }, isError: false },
    });
    const html = render();
    expect(html).toContain("<details");
    expect(html).toContain("m1");
  });
});

// M2 plan F1 (RED): a real buildMission over a project with five live unresolved questions —
// validated holders on the visible card — must keep the same counted attention title, the
// bounded preview and the full-set control while the PR source is pending, failed as a whole, or
// failed for that one project. PRs no longer determine attention membership.
const questionPayload = (eventId: number) => ({
  questions: [{ question: `Pergunta ${eventId}?`, options: [{ label: "sim" }] }],
});
const livePane = (eventId: number) => ({
  pane: `%${eventId}`, tmuxIncarnation: `${eventId}:1`, session: "s1", role: "lead",
  live: true, working: false, capsule: null,
  pendingQuestion: { eventId, pane: `%${eventId}`, tmuxIncarnation: `${eventId}:1`, payload: questionPayload(eventId) },
  lastEventTs: "2026-11-18T10:00:00.000Z", subagentCount: 0, runtime: "claude",
});
const HUB_WITH_REQUESTS = {
  ...HUB,
  byProject: {
    Alpha: {
      panes: [1, 2, 3, 4, 5].map(livePane), codexSessions: [], codexUntracked: false,
      pendingQuestion: null, freshnessCount: 0, newestEventTs: null, timeline: [],
      activeRuns: [], lastRun: null, heartbeat: [], lastAction: null,
    },
  },
};

function expectCountedAttention(html: string) {
  // The count-bearing title (mock renders `title:<count>`), never the empty/neutral fallbacks.
  expect(html).toContain("title:5");
  expect(html).not.toContain("titleEmpty");
  expect(html).not.toContain("titleUnknown");
  // Bounded preview: first three requests + the full-set control; the rest stay behind it.
  expect(html).toContain("Pergunta 1?");
  expect(html).toContain("Pergunta 3?");
  expect(html).not.toContain("Pergunta 4?");
  expect(html).toContain("showAll:5");
}

describe("Home cockpit — attention count independent of PR readiness (M2 plan F1)", () => {
  it("keeps the counted attention title while the PR query is still pending", () => {
    seed({ "mission:hub:": { data: { ok: true, data: HUB_WITH_REQUESTS }, isError: false } });
    expectCountedAttention(render());
  });

  it("keeps the counted attention title while the PR envelope failed", () => {
    seed({
      "mission:hub:": { data: { ok: true, data: HUB_WITH_REQUESTS }, isError: false },
      "mission:prs:scope=mine": { data: { ok: false, error: "gh down" }, isError: false },
    });
    expectCountedAttention(render());
  });

  it("keeps the counted attention title while one project's own PR fetch failed", () => {
    seed({
      "mission:hub:": { data: { ok: true, data: HUB_WITH_REQUESTS }, isError: false },
      "mission:prs:scope=mine": { data: { ok: true, data: { Alpha: { ok: false, error: "gh down" } } }, isError: false },
    });
    expectCountedAttention(render());
  });

  it("a genuine hub failure still shows the attention source warning, never a confident empty title", () => {
    seed({ "mission:hub:": { data: { ok: false, error: "hub down" }, isError: false } });
    const html = render();
    expect(html).toContain("titleUnknown");
    expect(html).not.toContain("titleEmpty");
  });
});

const plainClick = (over: Partial<{ button: number; metaKey: boolean; ctrlKey: boolean; shiftKey: boolean; altKey: boolean }> = {}) => ({
  button: 0, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false, ...over,
});

describe("Home view navigation keeps the mounted board (M2 plan Task 2)", () => {
  it("an ordinary primary click intercepts and pushes the meaningful view URL, preserving other parameters", () => {
    expect(homeViewClickPlan("projects", "activity", plainClick(), "/", "?view=projects&foo=1"))
      .toEqual({ intercept: true, push: true, href: "/?view=activity&foo=1" });
  });

  it("clicking the selected view is swallowed without a duplicate history entry", () => {
    expect(homeViewClickPlan("projects", "projects", plainClick(), "/", ""))
      .toEqual({ intercept: true, push: false, href: "/?view=projects" });
    expect(homeViewClickPlan("activity", "activity", plainClick(), "/", "?view=activity"))
      .toEqual({ intercept: true, push: false, href: "/?view=activity" });
  });

  it.each([
    ["middle button", { button: 1 }],
    ["meta", { metaKey: true }],
    ["ctrl", { ctrlKey: true }],
    ["shift", { shiftKey: true }],
    ["alt", { altKey: true }],
  ])("a %s click keeps the browser's own navigation", (_label, over) => {
    expect(homeViewClickPlan("projects", "activity", plainClick(over), "/", ""))
      .toMatchObject({ intercept: false, push: false });
  });

  it("mount and popstate read the view from the actual location, not a stale search", () => {
    expect(readHomeLocation({ pathname: "/", search: "?view=activity&foo=1" }))
      .toEqual({ view: "activity", location: { path: "/", search: "?view=activity&foo=1" } });
    expect(readHomeLocation({ pathname: "/", search: "" }).view).toBe("projects");
  });
});

describe("Home cockpit — hub readiness and initial error transitions", () => {
  // On cold-load hub failure (`!hubReady`) Alpha's prefs fall back to pinned:false and, with no
  // open tmux pane or active run, the card defaults to "autoHidden" — 0 visible cards, so the
  // board exits skeleton with `emptyActive`, the autoHidden disclosure bar, titleUnknown, and the
  // inbox.unavailable warning; it renders data-card-dir="Alpha" only once the hub recovers.
  const PROJECTS_FRESH = {
    data: { ok: true, data: { projects: [PROJECT], skipped: 0, reposRoot: "/repos" } },
    isError: false,
    dataUpdatedAt: Date.parse("2026-11-19T00:00:00.000Z"),
  };

  // Seed environment:resources so ServerPanel does not keep its own tmpPending animate-pulse
  // placeholder while these tests assert ProjectsColumn/InboxStrip skeleton settlement.
  const ENV_SETTLED = { data: { ok: true, data: { tmp: null, stale: false } }, isError: false };
  // A settled PR source keeps CardMetadata's own pr-loading placeholder out of the page: these
  // tests assert skeleton settlement, not PR state.
  const PRS_SETTLED = { data: { ok: true, data: { Alpha: { ok: true, prs: [], truncated: false } } }, isError: false };

  it("initial hub query failure (data undefined, isError true) exits skeleton and renders cards with warning", () => {
    seed({
      "mission:projects:": PROJECTS_FRESH,
      "mission:hub:": { data: undefined, isError: true, error: new Error("hub down"), dataUpdatedAt: 0 },
      "mission:prs:scope=mine": PRS_SETTLED,
      "environment:resources": ENV_SETTLED,
    });
    const html = render();
    expect(html).not.toContain("animate-pulse");
    expect(html).not.toContain('data-card-dir="Alpha"');
    expect(html).toContain("emptyActive");
    expect(html).toContain("autoHiddenBar");
    expect(html).toContain("titleUnknown");
    expect(html).toContain("inbox.unavailable");
  });

  it("in-place loading -> isError transition on mounted MissionPage recomputes mission and exits skeleton", () => {
    seed({
      "mission:projects:": PROJECTS_FRESH,
      "mission:hub:": { data: undefined, isError: false, error: undefined, dataUpdatedAt: 0 },
      "mission:prs:scope=mine": PRS_SETTLED,
      "environment:resources": ENV_SETTLED,
    });
    const dom = installTestDom();
    try {
      dom.mount(renderPage());
      expect(dom.findAll((el) => el.className.includes("animate-pulse")).length).toBeGreaterThan(0);
      expect(dom.findAll((el) => el.getAttribute("data-card-dir") === "Alpha")).toHaveLength(0);

      harness.results.set("mission:hub:", {
        data: undefined,
        isError: true,
        error: new Error("hub down"),
        dataUpdatedAt: 0,
      });
      dom.rerender(renderPage());

      expect(dom.findAll((el) => el.className.includes("animate-pulse"))).toHaveLength(0);
      expect(dom.findAll((el) => el.getAttribute("data-card-dir") === "Alpha")).toHaveLength(0);
      expect(dom.container.textContent).toContain("emptyActive");
      expect(dom.container.textContent).toContain("titleUnknown");
    } finally {
      dom.unmount();
      vi.unstubAllGlobals();
    }
  });

  it("stays out of skeleton during refetch retry after initial failure and renders live hub data on recovery", () => {
    seed({
      "mission:projects:": PROJECTS_FRESH,
      "mission:hub:": {
        data: undefined,
        isError: true,
        error: new Error("hub down"),
        dataUpdatedAt: 0,
        errorUpdatedAt: 1000,
      },
      "mission:prs:scope=mine": PRS_SETTLED,
      "environment:resources": ENV_SETTLED,
    });
    const dom = installTestDom();
    try {
      dom.mount(renderPage());
      expect(dom.findAll((el) => el.className.includes("animate-pulse"))).toHaveLength(0);
      expect(dom.findAll((el) => el.getAttribute("data-card-dir") === "Alpha")).toHaveLength(0);
      expect(dom.container.textContent).toContain("emptyActive");
      expect(dom.container.textContent).toContain("titleUnknown");

      harness.results.set("mission:hub:", {
        data: undefined,
        isError: false,
        error: null,
        dataUpdatedAt: 0,
        errorUpdatedAt: 1000,
      });
      dom.rerender(renderPage());

      expect(dom.findAll((el) => el.className.includes("animate-pulse"))).toHaveLength(0);
      expect(dom.findAll((el) => el.getAttribute("data-card-dir") === "Alpha")).toHaveLength(0);
      expect(dom.container.textContent).toContain("emptyActive");
      expect(dom.container.textContent).toContain("titleUnknown");

      harness.results.set("mission:hub:", {
        data: { ok: true, data: HUB_WITH_REQUESTS },
        isError: false,
        error: null,
        dataUpdatedAt: Date.parse("2026-11-19T00:00:10.000Z"),
        errorUpdatedAt: 1000,
      });
      dom.rerender(renderPage());

      expect(dom.findAll((el) => el.className.includes("animate-pulse"))).toHaveLength(0);
      expect(dom.findAll((el) => el.getAttribute("data-card-dir") === "Alpha")).toHaveLength(1);
      expect(dom.container.textContent).toContain("title:5");
      expect(dom.container.textContent).toContain("Pergunta 1?");
      expect(dom.container.textContent).not.toContain("titleUnknown");
    } finally {
      dom.unmount();
      vi.unstubAllGlobals();
    }
  });
});

describe("Home cockpit — optional PR metadata and scope isolation (MOA-576)", () => {
  const PROJECTS_FRESH = {
    data: { ok: true, data: { projects: [PROJECT], skipped: 0, reposRoot: "/repos" } },
    isError: false,
    dataUpdatedAt: 1000,
  };
  const HUB_REQUESTS = {
    data: { ok: true, data: HUB_WITH_REQUESTS },
    isError: false,
    dataUpdatedAt: 1000,
  };
  const prPayload = () => ({ ok: true, data: { Alpha: { ok: true, prs: [], truncated: false } } });

  it("keeps the first card set, known inbox and counts across pending/missing/failed/recovered PR metadata and a later refresh failure", async () => {
    seed({
      "mission:projects:": PROJECTS_FRESH,
      "mission:hub:": HUB_REQUESTS,
      "mission:cockpit-prefs": { data: COCKPIT, isError: false },
    });
    const dom = installTestDom();
    try {
      await dom.mountAsync(renderPage());
      const cardDirs = () => dom.findAll((el) => el.getAttribute("data-card-dir") !== null).map((el) => el.getAttribute("data-card-dir"));
      const assertStable = (stale = false) => {
        expect(cardDirs()).toEqual(["Alpha"]);
        expect(dom.container.textContent).toContain("title:5");
        expect(dom.container.textContent).toContain("1 states.needs-you");
        expect(dom.container.textContent).toContain("0 states.working");
        if (stale) expect(dom.container.textContent).toContain("inbox.unavailable");
        else expect(dom.container.textContent).not.toContain("inbox.unavailable");
      };

      assertStable(); // PR query pending: no optional metadata yet

      harness.results.set("mission:prs:scope=mine", { data: { ok: true, data: {} }, isError: false });
      dom.rerender(renderPage());
      assertStable(); // missing project entry -> pr unknown

      harness.results.set("mission:prs:scope=mine", { data: { ok: false, error: "gh down" }, isError: false });
      dom.rerender(renderPage());
      assertStable(); // initial failed envelope -> pr error stays on the card

      harness.results.set("mission:prs:scope=mine", { data: prPayload(), isError: false });
      dom.rerender(renderPage());
      assertStable(); // recovery does not reopen the board or change counts

      harness.results.set("mission:prs:scope=mine", {
        data: prPayload(), isError: true, error: new Error("gh down"), errorUpdatedAt: 2000,
      });
      dom.rerender(renderPage());
      assertStable(true); // later refresh failure retains cached scoped data + stale warning
    } finally {
      dom.unmount();
      vi.unstubAllGlobals();
    }
  });

  it("keeps mine PR data out of an all scope switch with no all result", async () => {
    const minePr = {
      number: 12, title: "t", isDraft: false, url: "https://x", ciState: "green", mergeReady: false,
      author: "a", reviewDecision: "unknown/not reported", mergeStateStatus: "unknown",
      updatedAt: "2026-11-18T10:00:00.000Z",
    };
    seed({
      "mission:cockpit-prefs": { data: { ok: true, data: { revision: 1, layout: null, prScope: "mine" } }, isError: false },
      "mission:prs:scope=mine": { data: { ok: true, data: { Alpha: { ok: true, prs: [minePr], truncated: false } } }, isError: false },
    });
    const dom = installTestDom();
    try {
      await dom.mountAsync(renderPage());
      expect(harness.calls.some((c) => c.key === "mission:prs:scope=mine")).toBe(true);
      expect(dom.container.textContent).toContain("PR #12");

      harness.results.set("mission:cockpit-prefs", {
        data: { ok: true, data: { revision: 2, layout: null, prScope: "all" } }, isError: false,
      });
      dom.rerender(renderPage());
      expect(harness.calls.some((c) => c.key === "mission:prs:scope=all")).toBe(true);
      expect(dom.container.textContent).not.toContain("PR #12");
    } finally {
      dom.unmount();
      vi.unstubAllGlobals();
    }
  });

  it("restores the saved filter with a delayed PR and never restores scroll again on an optional-only update", async () => {
    seed({
      "mission:projects:": PROJECTS_FRESH,
      "mission:hub:": HUB_REQUESTS,
    });
    const dom = installTestDom();
    const scrollTo = vi.fn();
    const main = dom.document.createElement("div");
    main.id = "main-content";
    Object.assign(main, { scrollHeight: 1000, clientHeight: 200, scrollTop: 0, scrollTo });
    dom.document.body.appendChild(main);
    (dom.window as unknown as { sessionStorage: unknown }).sessionStorage = dom.storage;
    dom.storage.data.set(HOME_SNAPSHOT_KEY, JSON.stringify({
      view: "projects", filter: "working", expandedKey: null, scrollTop: 120,
    }));
    vi.stubGlobal("requestAnimationFrame", vi.fn((cb: FrameRequestCallback) => { cb(0); return 1; }));
    vi.stubGlobal("cancelAnimationFrame", vi.fn());
    try {
      await dom.mountAsync(renderPage());
      await vi.waitFor(() => {
        expect(scrollTo).toHaveBeenCalledTimes(1);
      });
      expect(scrollTo).toHaveBeenCalledWith({ top: 120 });
      expect(dom.container.textContent).toContain("controls.filter");
      expect(dom.container.textContent).toContain("states.working");
      expect(dom.container.textContent).toContain("controls.filterClear");

      harness.results.set("mission:prs:scope=mine", { data: prPayload(), isError: false });
      dom.rerender(renderPage());
      expect(scrollTo).toHaveBeenCalledTimes(1);
    } finally {
      dom.unmount();
      vi.unstubAllGlobals();
    }
  });
});

describe("Home cockpit — mixed grouped membership counts (MOA-576)", () => {
  it("keeps hidden/archived/auto-hidden excluded and counts grouped, lone, Codex and active-run cards", () => {
    const A = U("a");
    const B = U("b");
    const C = U("c");
    const THREAD = U("d");
    const hiddenAt = "2026-11-13T00:00:00.000Z";
    const projects = [
      mkProject({ dir: "vis" }),
      mkProject({ dir: "grp" }),
      mkProject({ dir: "codex" }),
      mkProject({ dir: "run" }),
      mkProject({ dir: "unlinked" }),
      mkProject({ dir: "lone" }),
      mkProject({ dir: "hidden" }),
      mkProject({ dir: "archived", archived: true }),
      mkProject({ dir: "auto" }),
    ];
    const byProject = {
      vis: mkHubProject({ panes: [mkPane({ pane: "%1", working: true })] }),
      grp: mkHubProject({
        panes: [mkPane({ pane: "%2" }), mkPane({ pane: "%3", harnessSession: B })],
        split: mkSplit({
          seats: [
            mkSeat({ sessionId: A, panes: [{ pane: "%2", tmuxIncarnation: "100:1000" }], activity: mkActivity({ activeRuns: [runSummary("r1")] }) }),
            mkSeat({ sessionId: B, panes: [{ pane: "%3", tmuxIncarnation: "100:1000" }] }),
          ],
        }),
      }),
      codex: mkHubProject({
        codexSessions: [{
          threadId: THREAD, status: "active", activeFlags: [], sourceOk: true, working: true,
          attention: false, pendingAttention: false, runInFlight: false, capsule: null,
          lastEventTs: "2026-11-12T15:00:00.000Z", subagentCount: 0,
          terminal: { pane: "%9", tmuxIncarnation: "1:1", session: "s9" },
        }],
      }),
      run: mkHubProject({ activeRuns: [runSummary("r2")] }),
      unlinked: mkHubProject({
        split: mkSplit({
          seats: [],
          unlinked: mkActivity({
            activeRuns: [runSummary("r3")],
            activeRun: {
              runId: "r3", startedAt: "2026-11-12T14:55:00.000Z", kind: "build", runtime: "claude",
              target: null, count: 1, lastStep: null,
            },
          }),
        }),
      }),
      lone: mkHubProject({
        panes: [mkPane({ pane: "%4", harnessSession: C })],
        split: mkSplit({ seats: [mkSeat({ sessionId: C, panes: [{ pane: "%4", tmuxIncarnation: "100:1000" }] })] }),
      }),
      hidden: mkHubProject(),
      archived: mkHubProject(),
      auto: mkHubProject(),
    };
    const prefs = {
      hidden: { pinned: false, hiddenAt },
      unlinked: { pinned: true, hiddenAt: null },
    };
    seed({
      "mission:projects:": {
        data: { ok: true, data: { projects, skipped: 0, reposRoot: "/repos" } },
        isError: false,
      },
      "mission:hub:": {
        data: {
          ok: true,
          data: { byProject, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs },
        },
        isError: false,
      },
    });
    const html = render();
    for (const dir of ["vis", "grp", "codex", "run", "unlinked", "lone"]) {
      expect(html).toContain(`data-card-dir="${dir}"`);
    }
    for (const dir of ["hidden", "archived", "auto"]) {
      expect(html).not.toContain(`data-card-dir="${dir}"`);
    }
    expect(html).toContain("hiddenBar:1");
    expect(html).toContain("autoHiddenBar:1");
    expect(html).toContain("4 states.working");
    expect(html).toContain("3 states.idle");
    expect(html).toContain("0 states.needs-you");
  });
});
