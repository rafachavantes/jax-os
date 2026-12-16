import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { installTestDom } from "@/spa/testDom";

const harness = vi.hoisted(() => ({
  mission: new Map<string, { data: unknown; isError?: boolean; error?: unknown; dataUpdatedAt?: number }>(),
  subscriptions: { data: undefined as unknown },
  settings: {
    ok: true as const,
    data: { integrations: { subscriptions: { claude: true, codex: true, opencodeGo: true, agy: true } } },
  },
}));
const tokensSpy = vi.hoisted(() => vi.fn());

vi.mock("use-intl", () => ({ useTranslations: () => (key: string) => key, useLocale: () => "en-US" }));
const nav = vi.hoisted(() => ({ pathname: "/" }));
vi.mock("react-router", () => ({
  useLocation: () => ({ pathname: nav.pathname }),
  Link: ({ to, children }: { to: string; children: React.ReactNode }) => createElement("a", { href: to }, children),
}));
vi.mock("./MobileNav", () => ({ MobileNav: () => null }));
vi.mock("./LanguageSelector", () => ({ LanguageSelector: () => null }));
vi.mock("./ThemeToggle", () => ({ ThemeToggle: () => null }));
vi.mock("./mission/AfkToggle", () => ({ AfkToggle: () => createElement("div", { "data-testid": "afk-toggle" }) }));
vi.mock("@/lib/useMission", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/useMission")>();
  return {
    ...actual,
    useMission: (endpoint: string) =>
      harness.mission.get(endpoint) ?? { data: undefined, isError: false, error: undefined, dataUpdatedAt: 0 },
  };
});
vi.mock("@/lib/useTokensApi", () => ({
  useTokensApi: (...args: unknown[]) => {
    tokensSpy(...args);
    return harness.subscriptions;
  },
}));
vi.mock("@/lib/settingsQuery", () => ({ useGeneralSettings: () => ({ data: harness.settings }) }));

import { hubStatusKey, liveSourceCount, meterShown, Topbar } from "./Topbar";
import { requiredMissionReadiness } from "@/features/mission/buildModel";
import { MissionBoardProvider } from "@/features/mission/MissionBoardProvider";

describe("requiredMissionReadiness (shared rule, round-1 F1)", () => {
  it("is ready once both required sources resolve, loading while either is unresolved, failed when either errors", () => {
    expect(requiredMissionReadiness({ ok: true }, { ok: true })).toEqual({ kind: "ready" });
    expect(requiredMissionReadiness(undefined, { ok: true })).toEqual({ kind: "loading", pending: ["projects"] });
    expect(requiredMissionReadiness({ ok: false }, { ok: true })).toEqual({ kind: "failed", failed: ["projects"], pending: [] });
  });
});

const usage = (provider: string) => ({ provider, plan: null, fiveHour: { usedPercent: 12, resetsAt: null }, weekly: null, monthly: null, models: [] });
const RING = /<svg width="40" height="40"/g;
function seedMission() {
  harness.mission.set("projects", { data: { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } } });
  harness.mission.set("hub", { data: { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} } } });
}
function renderWith(payload: unknown) {
  seedMission();
  harness.subscriptions.data = payload === undefined ? undefined : { ok: true, data: payload };
  try {
    return renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
  } finally {
    harness.subscriptions.data = undefined;
  }
}

describe("Topbar rendering", () => {
  it("renders the worst state, not a skeleton, alongside the ring slots of enabled agents", () => {
    harness.mission.set("projects", { data: { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } } });
    harness.mission.set("hub", { data: { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} } } });
    const html = renderWith({
      anthropic: { ok: true, data: usage("anthropic") },
      codex: { ok: true, data: usage("codex") },
      opencode: { ok: true, data: usage("opencode") },
      gemini: { ok: true, data: usage("gemini") },
    });
    expect(html).not.toContain("animate-pulse");
    expect(html).toContain("states.idle");
    expect((html.match(/<svg width="40" height="40"/g) ?? []).length).toBe(4);
    // each ring's slot is now a tappable button, aria-labelled with the provider name.
    expect(html).toContain('aria-label="Anthropic"');
    expect(html).toContain('aria-label="OpenAI Codex"');
    expect(html).toContain('aria-label="OpenCode GO"');
    expect(html).toContain('aria-label="Google Gemini"');
    expect((html.match(/<button/g) ?? []).length).toBeGreaterThanOrEqual(4);
    // a short provider name renders under every ring, on every viewport.
    expect(html).toContain(">Claude<");
    expect(html).toContain(">Codex<");
    expect(html).toContain(">Go<");
    expect(html).toContain(">Gemini<");
  });
});

describe("liveSourceCount (spec §7, Decision 14)", () => {
  it("counts exactly the 4 named signals; truncated codex still counts as live", () => {
    expect(liveSourceCount(true, true, "ok", "ok")).toBe(4);
    expect(liveSourceCount(true, true, "ok", "truncated")).toBe(4);
    expect(liveSourceCount(true, true, "failed", "ok")).toBe(3);
    expect(liveSourceCount(true, true, "ok", "failed")).toBe(3);
    expect(liveSourceCount(false, undefined, "failed", "failed")).toBe(0);
  });
});

describe("Topbar — composed subtitle (spec §7, Decision 14)", () => {
  it("renders the composed key, not the static tagline", () => {
    // t() echoes only the key (this file's mock) — asserts the right key is reached, not the interpolated count; liveSourceCount/hubStatusKey's own logic has its dedicated unit test.
    harness.mission.set("projects", { data: { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } } });
    harness.mission.set("hub", { data: { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} } } });
    const html = renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
    expect(html).toContain("topbar.liveSources");
    expect(html).toContain("topbar.hubOk");
    expect(html).not.toContain("subtitle.mission");
  });
});

describe("Topbar — locale + theme controls move to the MobileNav drawer below md", () => {
  it("wraps LanguageSelector/ThemeToggle in a group hidden below md, shown at md+ (CSS-only split, no behaviour change at desktop)", () => {
    harness.mission.set("projects", { data: { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } } });
    harness.mission.set("hub", { data: { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} } } });
    const html = renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
    expect(html).toContain('class="hidden items-center gap-4 md:flex"');
  });
});

describe("Topbar — AFK toggle is always in the header", () => {
  it("renders the AFK toggle on the mission route", () => {
    harness.mission.set("projects", { data: { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } } });
    harness.mission.set("hub", { data: { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} } } });
    const html = renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
    expect(html).toContain('data-testid="afk-toggle"');
  });

  it("renders the AFK toggle on every other route too", () => {
    nav.pathname = "/files";
    try {
      const html = renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
      expect(html).toContain('data-testid="afk-toggle"');
    } finally {
      nav.pathname = "/";
    }
  });
});

describe("hubStatusKey (spec §7, Decision 14, round-1 F5 — tri-state + zero-source)", () => {
  it("loading/ok/degraded by hub state; liveCount 0 overrides all three to noSources", () => {
    expect(hubStatusKey(undefined, 2)).toBe("topbar.hubLoading");
    expect(hubStatusKey({ ok: true }, 4)).toBe("topbar.hubOk");
    expect(hubStatusKey({ ok: false }, 3)).toBe("topbar.hubDegraded");
    expect(hubStatusKey(undefined, 0)).toBe("topbar.noSources");
    expect(hubStatusKey({ ok: true }, 0)).toBe("topbar.noSources");
    expect(hubStatusKey({ ok: false }, 0)).toBe("topbar.noSources");
  });
});

describe("Topbar — pit pill count-first (spec item 6)", () => {
  it("the worst-state pill renders the count before the state label", () => {
    harness.mission.set("projects", { data: { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } } });
    harness.mission.set("hub", { data: { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} } } });
    const html = renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
    expect(html).toMatch(/>\s*0 states\.idle/);
  });
});

describe("Topbar — third ring is OpenCode GO", () => {
  it("renders an active ring (not the unavailable placeholder) for opencode data", () => {
    harness.mission.set("projects", { data: { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } } });
    harness.mission.set("hub", { data: { ok: true, data: { byProject: {}, historicalTruncated: false, codexSource: "ok", tmuxSource: "ok", prefs: {} } } });
    harness.subscriptions.data = {
      ok: true,
      data: {
        anthropic: { ok: false, error: "missing-credentials" },
        codex: { ok: false, error: "missing-credentials" },
        opencode: { ok: true, data: { provider: "opencode", plan: null, fiveHour: { usedPercent: 12, resetsAt: null }, weekly: null, monthly: null, models: [] } },
      },
    };
    const html = renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
    harness.subscriptions.data = undefined;
    expect(html).toContain("12%");
  });
});

describe("Topbar meters follow the agents", () => {
  it("renders no ring slot until the payload exists", () => {
    const html = renderWith(undefined);
    expect(html.match(RING) ?? []).toHaveLength(0);
    expect(html).not.toContain('aria-label="Anthropic"');
  });

  it("omits slots whose result is disabled or missing-credentials, keeps the others", () => {
    const html = renderWith({
      anthropic: { ok: false, error: "disabled" },
      codex: { ok: false, error: "missing-credentials" },
      opencode: { ok: true, data: usage("opencode") },
      gemini: { ok: true, data: usage("gemini") },
    });
    expect(html.match(RING) ?? []).toHaveLength(2);
    expect(html).toContain('aria-label="OpenCode GO"');
    expect(html).toContain('aria-label="Google Gemini"');
    expect(html).not.toContain('aria-label="Anthropic"');
    expect(html).not.toContain('aria-label="OpenAI Codex"');
  });

  it("hides the Gemini ring when the agy gate is off or its credential is missing", () => {
    const base = {
      anthropic: { ok: true as const, data: usage("anthropic") as never },
      codex: { ok: false as const, error: "disabled" },
      opencode: { ok: false as const, error: "disabled" },
    };
    const off = renderWith({ ...base, gemini: { ok: false as const, error: "disabled" } });
    expect(off).not.toContain('aria-label="Google Gemini"');
    const missing = renderWith({ ...base, gemini: { ok: false as const, error: "missing-credentials" } });
    expect(missing).not.toContain('aria-label="Google Gemini"');
    const expired = renderWith({ ...base, gemini: { ok: false as const, error: "expired" } });
    expect(expired).toContain('aria-label="Google Gemini"');
  });

  it("keeps the unavailable placeholder for expired / rate-limited (a credential exists, the meter is down)", () => {
    const html = renderWith({
      anthropic: { ok: false, error: "expired" },
      codex: { ok: false, error: "rate-limited" },
      opencode: { ok: false, error: "disabled" },
    });
    expect(html.match(RING) ?? []).toHaveLength(2);
    expect(html).toContain('aria-label="Anthropic"');
    expect(html).toContain('aria-label="OpenAI Codex"');
  });

  it("meterShown: only disabled / missing-credentials / no result hide a slot", () => {
    expect(meterShown(undefined)).toBe(false);
    expect(meterShown({ ok: false, error: "disabled" })).toBe(false);
    expect(meterShown({ ok: false, error: "missing-credentials" })).toBe(false);
    expect(meterShown({ ok: false, error: "expired" })).toBe(true);
    expect(meterShown({ ok: true, data: usage("codex") as never })).toBe(true);
    expect(meterShown({ ok: true, data: usage("gemini") as never })).toBe(true);
    expect(meterShown({ ok: false, error: "disabled" })).toBe(false);
  });
});

describe("Topbar — experimental subscriptions gate", () => {
  const allOn = { claude: true, codex: true, opencodeGo: true, agy: true };
  const withMeters = (subscriptions: typeof allOn) => {
    harness.settings = { ok: true, data: { integrations: { subscriptions } } };
  };
  const fourResults = () => ({
    anthropic: { ok: true, data: usage("anthropic") },
    codex: { ok: true, data: usage("codex") },
    opencode: { ok: true, data: usage("opencode") },
    gemini: { ok: true, data: usage("gemini") },
  });
  afterEach(() => { withMeters(allOn); tokensSpy.mockClear(); });

  it("does not poll /api/tokens/subscriptions when all 4 meters are off, even with agents on", () => {
    withMeters({ claude: false, codex: false, opencodeGo: false, agy: false });
    renderWith(fourResults());
    expect(tokensSpy).toHaveBeenLastCalledWith("subscriptions", 60_000, false);
    expect(renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })))).not.toContain("<svg width=\"40\" height=\"40\"");
  });

  it("hides one disabled provider's ring immediately while the others stay visible", () => {
    withMeters({ ...allOn, claude: false });
    const html = renderWith(fourResults());
    expect(html).not.toContain('aria-label="Anthropic"');
    expect(html).toContain('aria-label="OpenAI Codex"');
    expect(html).toContain('aria-label="OpenCode GO"');
    expect(html).toContain('aria-label="Google Gemini"');
  });

  it("hides all rings when the last meter is disabled", () => {
    withMeters({ claude: false, codex: false, opencodeGo: false, agy: false });
    const html = renderWith(fourResults());
    for (const label of ["Anthropic", "OpenAI Codex", "OpenCode GO", "Google Gemini"]) {
      expect(html).not.toContain(`aria-label="${label}"`);
    }
  });
});

describe("Topbar — initial query failure and in-place loading -> isError transitions", () => {
  afterEach(() => {
    harness.mission.clear();
  });

  it("initial hub query failure (data undefined, isError true) renders hubDegraded and drops the pulsing placeholder", () => {
    harness.mission.set("projects", {
      data: { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } },
      isError: false,
      dataUpdatedAt: 1,
    });
    harness.mission.set("hub", {
      data: undefined,
      isError: true,
      error: new Error("hub down"),
      dataUpdatedAt: 0,
    });
    const html = renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
    expect(html).toContain("topbar.hubDegraded");
    expect(html).not.toContain("topbar.hubLoading");
    expect(html).not.toContain("animate-pulse");
  });

  it("initial failure of both projects and hub renders noSources without a pulsing placeholder", () => {
    harness.mission.set("projects", { data: undefined, isError: true, error: new Error("projects down"), dataUpdatedAt: 0 });
    harness.mission.set("hub", { data: undefined, isError: true, error: new Error("hub down"), dataUpdatedAt: 0 });
    const html = renderToStaticMarkup(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
    expect(html).toContain("topbar.noSources");
    expect(html).not.toContain("animate-pulse");
  });

  it("in-place loading -> isError transition on mounted Topbar recomputes hubStatusKey, liveCount, pillReadiness and drops animate-pulse", () => {
    harness.mission.set("projects", {
      data: { ok: true, data: { projects: [], skipped: 0, reposRoot: "" } },
      isError: false,
      dataUpdatedAt: 1,
    });
    harness.mission.set("hub", {
      data: undefined,
      isError: false,
      error: undefined,
      dataUpdatedAt: 0,
    });

    const dom = installTestDom();
    try {
      dom.mount(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
      expect(dom.container.textContent).toContain("topbar.hubLoading");
      expect(dom.findAll((el) => el.className.includes("animate-pulse"))).toHaveLength(1);

      harness.mission.set("hub", {
        data: undefined,
        isError: true,
        error: new Error("hub down"),
        dataUpdatedAt: 0,
      });
      dom.rerender(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));

      expect(dom.container.textContent).toContain("topbar.hubDegraded");
      expect(dom.container.textContent).not.toContain("topbar.hubLoading");
      expect(dom.findAll((el) => el.className.includes("animate-pulse"))).toHaveLength(0);

      // Failing projects as well drops liveCount from 1 to 0 -> topbar.noSources on the same mounted Topbar.
      harness.mission.set("projects", {
        data: undefined,
        isError: true,
        error: new Error("projects down"),
        dataUpdatedAt: 0,
      });
      dom.rerender(createElement(MissionBoardProvider, null, createElement(Topbar, { initialTheme: "dark", sidebar: "expanded", onToggleSidebar: () => {} })));
      expect(dom.container.textContent).toContain("topbar.noSources");
      expect(dom.findAll((el) => el.className.includes("animate-pulse"))).toHaveLength(0);
    } finally {
      dom.unmount();
      vi.unstubAllGlobals();
    }
  });
});
