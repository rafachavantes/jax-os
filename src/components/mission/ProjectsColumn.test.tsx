import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));
// PrefsButtons (item 2) reads a QueryClient via useQueryClient — no provider exists in these
// static-markup renders, same stand-in AfkToggle.test.tsx already uses for the same hook.
// M2: the cockpit-prefs query is configurable so saved order/widths and unavailable-prefs
// behavior can be rendered (the default is "no snapshot yet").
const cockpitHarness = vi.hoisted(() => ({ data: undefined as unknown, isError: false }));
vi.mock("@tanstack/react-query", () => ({
  useMutation: () => ({ mutate: vi.fn(), mutateAsync: vi.fn(), isPending: false, isError: false, error: null }),

  useQueryClient: () => ({ getQueryData: () => undefined, setQueryData: vi.fn(), cancelQueries: vi.fn().mockResolvedValue(undefined), invalidateQueries: vi.fn().mockResolvedValue(undefined) }),
  useQuery: (opts: { queryKey: unknown[] }) => opts.queryKey[1] === "cockpit-prefs"
    ? { data: cockpitHarness.data, isError: cockpitHarness.isError }
    : { data: undefined },
}));
// The real module's PrefsButtons is kept (spread from the actual module) so the hidden/
// autoHidden management rows under test render the real control, not a stand-in; only
// ProjectCard itself is replaced by the lightweight data-card marker this file already used.
vi.mock("./ProjectCard", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./ProjectCard")>();
  return {
    ...actual,
    ProjectCard: ({ card, expanded, onToggle, rootAttrs }: { card: { dir: string; headline: string; codexSource: string }; expanded: boolean; onToggle: () => void; rootAttrs?: { "data-card-key": string } }) => {
      onToggle(); // called during render so the test's OWN onToggleExpand closure records which dir it fired for — proves each card's onToggle is wired to ITS OWN dir, not a shared/misrouted one
      return createElement("div", { "data-card-key": rootAttrs?.["data-card-key"], "data-card": card.dir, "data-headline": card.headline, "data-expanded": String(expanded) }, `card-${card.dir}`);
    },
  };
});
vi.mock("./SourceWarning", () => ({
  SourceWarning: ({ label, detail }: { label: string; detail: string }) =>
    createElement("div", { "data-testid": "source-warning" }, `${label} — ${detail}`),
}));

import type { Mission, MissionCard } from "@/lib/mission";
import en from "../../../messages/en-US.json";
import pt from "../../../messages/pt-BR.json";
import type { CockpitSnapshot } from "@/lib/cockpitLayout";
import { enterOrganize } from "@/lib/cockpitPrefsQuery";
import { announceDrop, disclosureVisibleCards, hiddenAutoHiddenSummary, ProjectsColumn } from "./ProjectsColumn";

// Any fixed string: the component renders whatever reposRoot the server passes it.
const REPOS_ROOT_DISPLAY = "/home/user/repos";

function missionOf(over: Partial<Mission["model"]> = {}): Mission {
  return {
    readiness: { kind: "ready" },
    model: {
      cards: [], uncardedProjectNames: [], historicalTruncated: false, skipped: 0,
      inbox: [], inboxTotalCount: 0, inboxPrRemainder: 0, prTruncatedAny: false,
      codexSource: "ok", tmuxSource: "ok", hiddenCount: 0, autoHiddenCount: 0, reposRoot: "", ...over,
    },
  };
}

// Phase 3: a full MissionCard base, extended with Task 5's required fields, so each card in a
// visibility fixture only overrides what its own test cares about.
const cardBase: MissionCard = {
  dir: "p1", name: "p1", stage: "build", branch: "main", builder: "claude-code",
  gate: null, legacyGateField: false, now: "", residuals: [], updated: "2026-09-10T12:00:00.000Z",
  headline: "idle", hubReady: true, lastEventAgo: null, freshnessCount: null, freshnessWarning: false,
  sessions: [], pendingQuestions: [], timeline: [], pr: { status: "unknown" },
  codexSource: "ok", codexUntracked: false,
  heartbeat: new Array(60).fill(0), lastAction: null, prefs: { pinned: false, hiddenAt: null }, visibility: "visible",
};

function missionWithVisibility(
  cards: (Partial<MissionCard> & { dir: string })[],
  counts: { hiddenCount?: number; autoHiddenCount?: number } = {},
): Mission {
  return missionOf({
    cards: cards.map((c) => ({ ...cardBase, ...c })),
    hiddenCount: counts.hiddenCount ?? 0,
    autoHiddenCount: counts.autoHiddenCount ?? 0,
  });
}

const workingCard = { dir: "p1", headline: "working", codexSource: "ok", visibility: "visible" };

describe("ProjectsColumn — reposRoot display (spec: reposRoot/vaultPath consumers)", () => {
  it("renders the server-supplied reposRoot in the header", () => {
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      mission: missionOf(), reposRoot: REPOS_ROOT_DISPLAY, counts: null, expandedDir: null, onToggleExpand: () => {},
    }));
    expect(html).toContain(REPOS_ROOT_DISPLAY);
  });
});

describe("ProjectsColumn — Codex source warnings", () => {
  it("a failed Codex source renders a warning without hiding the working card", () => {
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, expandedDir: null, onToggleExpand: () => {}, mission: missionOf({ cards: [workingCard as never], codexSource: "failed" }),
      counts: null,
    }));
    expect(html).toContain("source-warning");
    expect(html).toContain("card-p1");
    expect(html).toContain('data-headline="working"');
  });

  it("a healthy Codex source shows no warning", () => {
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, expandedDir: null, onToggleExpand: () => {}, mission: missionOf({ cards: [workingCard as never] }),
      counts: null,
    }));
    expect(html).not.toContain("source-warning");
    expect(html).toContain("card-p1");
  });

  it("a truncated Codex session list surfaces a note, not a hard warning", () => {
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, expandedDir: null, onToggleExpand: () => {}, mission: missionOf({ codexSource: "truncated" }),
      counts: null,
    }));
    expect(html).toContain("codexTruncated");
    expect(html).not.toContain("source-warning");
  });

  it("a failed tmux source renders a warning without hiding the working card (C4)", () => {
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, expandedDir: null, onToggleExpand: () => {}, mission: missionOf({ cards: [workingCard as never], tmuxSource: "failed" }),
      counts: null,
    }));
    expect(html).toContain("source-warning");
    expect(html).toContain("card-p1");
    expect(html).toContain('data-headline="working"');
  });

  it("a healthy tmux source shows no warning", () => {
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, expandedDir: null, onToggleExpand: () => {}, mission: missionOf({ cards: [workingCard as never] }),
      counts: null,
    }));
    expect(html).not.toContain("source-warning");
  });
});

describe("ProjectsColumn — filter prop (round-1 F7)", () => {
  const cards = [
    { dir: "a", headline: "working", codexSource: "ok", visibility: "visible" },
    { dir: "b", headline: "waiting", codexSource: "ok", visibility: "visible" },
    { dir: "c", headline: "needs-you", codexSource: "ok", visibility: "visible" },
    { dir: "d", headline: "idle", codexSource: "ok", visibility: "visible" },
  ];

  it("the working filter includes waiting cards, excludes the rest — omitting filter still shows everything (existing cases above)", () => {
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, expandedDir: null, onToggleExpand: () => {}, mission: missionOf({ cards: cards as never }), counts: null, filter: "working",
    }));
    // Phase 3: assert the wrapper's own marker — a bare "card-d" substring also matches the
    // `data-card-dir` attribute every rendered card now carries.
    expect(html).toContain('data-card-dir="a"');
    expect(html).toContain('data-card-dir="b"');
    expect(html).not.toContain('data-card-dir="c"');
    expect(html).not.toContain('data-card-dir="d"');
  });
});

describe("Phase 3 — visibility filtering and management bars", () => {
  it("a hidden or autoHidden card is excluded from the main grid but its count still shows", () => {
    const mission = missionWithVisibility([
      { dir: "v", visibility: "visible" as const },
      { dir: "h", visibility: "hidden" as const },
    ], { hiddenCount: 1, autoHiddenCount: 0 });
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {} }));
    expect(html).not.toContain('data-card-dir="h"');
    expect(html).toContain('data-card-dir="v"');
    // The file's next-intl mock drops the namespace, so the key renders bare ("hiddenBar").
    expect(html).toContain("hiddenBar");
  });

  it("a pinned card (visibility visible) always renders regardless of prefs.pinned", () => {
    const mission = missionWithVisibility([{ dir: "p", visibility: "visible" as const, prefs: { pinned: true, hiddenAt: null } }], { hiddenCount: 0, autoHiddenCount: 0 });
    expect(renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {} }))).toContain('data-card-dir="p"');
  });

  // Plan review round 1 (72cd1de344ad) F4, reworked by Decision 17: hiding a project must not be
  // a dead end. The management rows still exist (real `<button>`s, ProjectCard.tsx's own
  // PrefsButtons with its `bucket` prop), now behind the collapsed disclosure — the summary's
  // toggle is the entry point, and disclosureVisibleCards' own test covers the opened path.
  it("a hidden card is collapsed by default behind a real gerenciar toggle, not a dead end", () => {
    const mission = missionWithVisibility(
      [{ dir: "h", name: "Hidden H", visibility: "hidden" as const, prefs: { pinned: false, hiddenAt: "2026-09-19T00:00:00.000Z" } }],
      { hiddenCount: 1, autoHiddenCount: 0 },
    );
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {} }));
    expect(html).toContain("<button");
    expect(html).toContain("actions.manage");
    expect(html).not.toContain('data-card-dir="h"');
    expect(html).not.toContain("Hidden H"); // the hidden summary carries no names; no per-project row until opened
  });

  it("follow-up: an autoHidden card's name is NOT in the collapsed summary (compact count only), mostrar toggle present, pin button not yet rendered", () => {
    const mission = missionWithVisibility(
      [{ dir: "a", name: "Auto A", visibility: "autoHidden" as const, prefs: { pinned: false, hiddenAt: null } }],
      { hiddenCount: 0, autoHiddenCount: 1 },
    );
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {} }));
    expect(html).not.toContain("Auto A"); // compact line: count only, no project names inline
    expect(html).toContain("projects.autoHiddenShow"); // the lowercase "mostrar" disclosure toggle
    expect(html).not.toContain("actions.pin"); // the per-project PrefsButtons row stays collapsed
  });
});

describe("Phase 4 — empty-board copy (spec §3)", () => {
  it("zero discovered projects renders the onboarding empty copy backed by .jax-os/status.md in both locales", () => {
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission: missionOf(), counts: null, expandedDir: null, onToggleExpand: () => {} }));
    expect(html).toContain(">empty<");
    for (const messages of [en, pt]) {
      expect(messages.mission.projects.empty).toContain(".jax-os/status.md");
      expect(messages.mission.projects.empty).not.toContain("plans/status.md");
    }
  });

  it("projects exist but every card is autoHidden: renders emptyActive, not the onboarding empty copy, and keeps the disclosure control", () => {
    const mission = missionWithVisibility([{ dir: "a", visibility: "autoHidden" as const }], { hiddenCount: 0, autoHiddenCount: 1 });
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {} }));
    expect(html).toContain(">emptyActive<");
    expect(html).not.toContain(">empty<");
    expect(html).toContain("autoHiddenBar");
  });

  it("projects exist with a filter matching zero visible cards: renders emptyFiltered", () => {
    const mission = missionWithVisibility([{ dir: "n", headline: "needs-you", visibility: "visible" as const }]);
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {}, filter: "working" }));
    expect(html).toContain(">emptyFiltered<");
    expect(html).not.toContain("data-card-dir=\"n\"");
  });
});

describe("ProjectsColumn — uncarded-projects collapsed toggle", () => {
  it("collapsed: the count sentence and show toggle render, names sit inside <details> markup", () => {
    const mission = missionOf({ uncardedProjectNames: ["repo-a", "repo-b"] });
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {} }));
    expect(html).toContain("uncarded"); // count sentence key, no {names} interpolated into it
    expect(html).toContain("uncardedShow"); // "ver" toggle label
    // the names live inside the <details> element (collapsed by default, no `open` attribute)
    const detailsMatch = html.match(/<details[^>]*>([\s\S]*)<\/details>/);
    expect(detailsMatch).not.toBeNull();
    expect(detailsMatch![1]).toContain("uncardedNames");
    expect(html).not.toMatch(/<details[^>]*\bopen\b/);
  });

  it("no uncarded names: only the display menu renders, without an empty project disclosure", () => {
    const mission = missionOf({ uncardedProjectNames: [] });
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {} }));
    expect(html.match(/<details/g)).toHaveLength(1);
    expect(html).toContain("controls.display");
    expect(html).not.toContain("uncarded");
  });
});

describe("hiddenAutoHiddenSummary (spec §8, Decision 17; counts only, no names)", () => {
  // `t` mirrors ProjectsColumn's OWN translator, already scoped to the "mission.projects"
  // namespace (`useTranslations("mission.projects")`) — the function under test must call
  // `t("hiddenBar")`/`t("autoHiddenBar")` unscoped, the same way the component's existing
  // (pre-this-plan) code already does, never `t("projects.hiddenBar")`.
  const t = (key: string, values?: Record<string, unknown>) => (values ? `${key}:${JSON.stringify(values)}` : key);
  it("both segments render when both counts are > 0 — plain ICU-plural counts, no project names", () => {
    const s = hiddenAutoHiddenSummary(2, 3, t);
    expect(s.hidden).toBe('hiddenBar:{"count":2}');
    expect(s.autoHidden).toBe('autoHiddenBar:{"count":3}');
  });
  it("only the present segment renders when the other count is 0", () => {
    expect(hiddenAutoHiddenSummary(0, 1, t).hidden).toBeNull();
    expect(hiddenAutoHiddenSummary(3, 0, t).autoHidden).toBeNull();
  });
  it("both null when both are 0", () => {
    expect(hiddenAutoHiddenSummary(0, 0, t)).toEqual({ hidden: null, autoHidden: null });
  });
});

describe("ProjectsColumn — lifted expandedDir (spec §6, Decision 13a, round-1 F9)", () => {
  it("passes expanded={c.dir === expandedDir} and its own onToggleExpand(dir) down to each card", () => {
    const toggled: string[] = [];
    const mission = missionWithVisibility([{ ...cardBase, dir: "p1" }, { ...cardBase, dir: "p2" }]);
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: "p2", onToggleExpand: (dir) => toggled.push(dir) }));
    expect(html).toContain('data-card="p1" data-headline="idle" data-expanded="false"');
    expect(html).toContain('data-card="p2" data-headline="idle" data-expanded="true"');
    expect(toggled).toEqual(["p1", "p2"]); // each card's own onToggle fired once, for its own dir
  });
});

describe("ProjectsColumn — hidden/auto-hidden disclosure (spec §8, Decision 17, round-1 F9; compact line)", () => {
  it("renders one compact summary line — counts + toggles only, no project names, no per-project row by default (collapsed)", () => {
    const mission = missionWithVisibility([{ ...cardBase, dir: "hidden1", name: "Hidden One", visibility: "hidden" as const }, { ...cardBase, dir: "auto1", name: "Auto One", visibility: "autoHidden" as const }]);
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {} }));
    // Plan deviation: this file's next-intl mock drops the namespace, so the keys render bare —
    // "hiddenBar"/"autoHiddenBar", not "projects.hiddenBar" (same convention the
    // hiddenAutoHiddenSummary describe above documents).
    expect(html).toContain("hiddenBar");
    expect(html).toContain("autoHiddenBar");
    expect(html).toContain("projects.autoHiddenShow"); // lowercase "mostrar" toggle — gerenciar cannot reveal autoHidden cards (verified: setShowHidden never touches showAuto), so it stays a separate link
    expect(html).toContain("actions.manage"); // "gerenciar" toggle (unchanged key)
    // the compact line drops project names entirely from BOTH halves — the
    // three-line noise ("(Sample Project Name (SPN))") is gone; names only ever appear once a
    // segment is expanded (disclosureVisibleCards' own test below covers that path).
    expect(html).not.toContain("Auto One");
    expect(html).not.toContain("actions.pin");
    expect(html).not.toContain("Hidden One");
  });
  it("disclosureVisibleCards: empty when collapsed, real arrays once open, independently per segment (the open-state path, round-1 F9 — renderToStaticMarkup only shows the collapsed state above)", () => {
    const auto = [{ ...cardBase, dir: "a1" }];
    const hidden = [{ ...cardBase, dir: "h1" }, { ...cardBase, dir: "h2" }];
    expect(disclosureVisibleCards(false, false, auto, hidden)).toEqual({ auto: [], hidden: [] });
    expect(disclosureVisibleCards(true, false, auto, hidden)).toEqual({ auto, hidden: [] });
    expect(disclosureVisibleCards(false, true, auto, hidden)).toEqual({ auto: [], hidden });
    expect(disclosureVisibleCards(true, true, auto, hidden)).toEqual({ auto, hidden });
  });
});

describe("ProjectsColumn — saved 12-column spans (M2 plan Task 3, spec AC4)", () => {
  const resetHarness = () => { cockpitHarness.data = undefined; cockpitHarness.isError = false; };
  afterEach(resetHarness);

  it("uses a plain 12-column container grid with no grow/fill/dense classes", () => {
    const mission = missionWithVisibility([{ ...cardBase, dir: "p1" }, { ...cardBase, dir: "p2" }]);
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: "p2", onToggleExpand: () => {} }));
    expect(html).toContain("project-grid");
    expect(html).not.toContain("flex flex-wrap gap-4");
    expect(html).not.toContain("dense");
    expect(html).not.toContain("grow basis");
    const p1Tag = html.match(/<div[^>]*data-card-dir="p1"[^>]*>/)?.[0] ?? "";
    const p2Tag = html.match(/<div[^>]*data-card-dir="p2"[^>]*>/)?.[0] ?? "";
    for (const tag of [p1Tag, p2Tag]) {
      expect(tag).toContain("project-span");
      expect(tag).toContain('data-width="third"');
      expect(tag).not.toContain("basis-");
    }
  });

  it("applies saved order before filters and saved widths without changing expansion", () => {
    cockpitHarness.data = { ok: true, data: { revision: 3, prScope: "mine", layout: [
      { project: "p2", width: "full" }, { project: "p1", width: "half" },
    ] } };
    const mission = missionWithVisibility([{ ...cardBase, dir: "p1" }, { ...cardBase, dir: "p2" }]);
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: "p1", onToggleExpand: () => {} }));
    const p1Tag = html.match(/<div[^>]*data-card-dir="p1"[^>]*>/)?.[0] ?? "";
    const p2Tag = html.match(/<div[^>]*data-card-dir="p2"[^>]*>/)?.[0] ?? "";
    expect(html.indexOf("data-card-dir=\"p2\"")).toBeLessThan(html.indexOf("data-card-dir=\"p1\""));
    expect(p2Tag).toContain('data-width="full"');
    expect(p1Tag).toContain('data-width="half"');
    expect(p1Tag).not.toContain("lg:basis");
  });

  it("an unavailable preference source shows a warning, controls disabled, and the default order", () => {
    cockpitHarness.isError = true;
    const mission = missionWithVisibility([{ ...cardBase, dir: "p1" }, { ...cardBase, dir: "p2" }]);
    const html = renderToStaticMarkup(createElement(ProjectsColumn, { reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {} }));
    expect(html).toContain("controls.unavailable");
    expect(html).toContain('data-width="third"');
    expect((html.match(/data-card-dir="p1"/g) ?? []).length).toBe(1);
  });

  it("the compact Projects controls carry a folded status filter disclosure (F2)", () => {
    const mission = missionWithVisibility([{ ...cardBase, dir: "p1" }]);
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {},
      bucketSummary: { counts: { "needs-you": 1, stuck: 0, working: 2, idle: 0 }, worst: "needs-you" },
      onToggleFilter: () => {},
    }));
    // Folded by default, semantic native disclosure whose summary carries the active label.
    expect(html).not.toMatch(/<details[^>]*\bopen\b/);
    const summary = html.match(/<summary[^>]*>([\s\S]*?)<\/summary>/)?.[1] ?? "";
    expect(summary).toContain("controls.filter");
    expect(summary).toContain("controls.filterAll");
    // The existing bucket pills (counts and pressed semantics) live inside the folded disclosure.
    const details = html.match(/<details[^>]*>([\s\S]*?)<\/details>/)?.[1] ?? "";
    expect(details).toContain("states.needs-you");
    expect(details).toContain("states.working");
    expect(details).toContain('aria-pressed="false"');
    expect(html).not.toContain("controls.filterClear"); // nothing selected: no clear action
    expect(html).not.toContain("pitHint"); // compact: the hint line does not come back
  });

  it("a selected filter shows the bucket in the folded summary plus an independently visible clear action (F2)", () => {
    const mission = missionWithVisibility([{ ...cardBase, dir: "p1", headline: "working" }]);
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {}, filter: "working",
      bucketSummary: { counts: { "needs-you": 0, stuck: 0, working: 1, idle: 0 }, worst: "working" },
      onToggleFilter: () => {},
    }));
    const summary = html.match(/<summary[^>]*>([\s\S]*?)<\/summary>/)?.[1] ?? "";
    expect(summary).toContain("states.working");
    // The clear button is a sibling of the disclosure summary, not inside its interactive content.
    const details = html.match(/<details[^>]*>([\s\S]*?)<\/details>/)?.[1] ?? "";
    expect(details).not.toContain("controls.filterClear");
    expect(html).toContain("controls.filterClear");
    expect(html).toContain('aria-pressed="true"'); // the selected pill keeps its pressed semantics
    expect(html).toContain('data-card-dir="p1"');
  });

  it("the clear action stays visible and usable when the bucket counts are unknown (F2)", () => {
    const mission = missionWithVisibility([{ ...cardBase, dir: "p1" }]);
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {}, filter: "stuck",
      bucketSummary: { counts: null, worst: null },
      onToggleFilter: () => {},
    }));
    expect(html).toContain("controls.filterClear");
    expect(html).not.toContain("states.needs-you"); // no pill set to render (counts unknown)
    const summary = html.match(/<summary[^>]*>([\s\S]*?)<\/summary>/)?.[1] ?? "";
    expect(summary).toContain("states.stuck");
  });

  it("hidden/auto-hidden recovery stays outside the filter disclosure (F2)", () => {
    const mission = missionWithVisibility(
      [{ ...cardBase, dir: "h", visibility: "hidden" as const, prefs: { pinned: false, hiddenAt: "2026-09-19T00:00:00.000Z" } }],
      { hiddenCount: 1 },
    );
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {},
      bucketSummary: { counts: { "needs-you": 0, stuck: 0, working: 0, idle: 1 }, worst: "idle" },
      onToggleFilter: () => {},
    }));
    const details = html.match(/<details[^>]*>([\s\S]*?)<\/details>/)?.[1] ?? "";
    expect(details).not.toContain("hiddenBar");
    expect(details).not.toContain("actions.manage");
    expect(html).toContain("hiddenBar");
    expect(html).toContain("actions.manage");
  });
});

describe("ProjectsColumn — grouped projects (multi-session cards spec §5, §13)", () => {
  const sessionScope = { kind: "session" as const, sessionId: "A", transport: "tmux" as const, runtime: "claude" as const, name: null, tmuxSessions: ["s1"], panes: ["%1"] };
  const s1 = { ...cardBase, key: "p1#session:A", scope: sessionScope, headline: "working" as const };
  const s2 = { ...cardBase, key: "p1#session:B", scope: { ...sessionScope, sessionId: "B" }, headline: "idle" as const };
  const project = { ...cardBase, dir: "p1", headline: "working" as const, group: { cards: [s1, s2], footer: null } };

  it("renders one group section keyed by the project section, its session cards keyed by cardKey", () => {
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, mission: missionWithVisibility([project as never]), counts: null, expandedDir: null, onToggleExpand: () => {},
    }));
    expect((html.match(/data-testid="group-header"/g) ?? []).length).toBe(1);
    expect(html).toContain('data-card-key="p1#project"');
    expect(html).toContain('data-card-key="p1#session:A"');
    expect(html).toContain('data-card-key="p1#session:B"');
    expect((html.match(/data-card="p1"/g) ?? []).length).toBe(2);
  });

  it("a hidden grouped project renders neither a group header nor its session cards", () => {
    const hidden = { ...project, visibility: "hidden" as const };
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, mission: missionWithVisibility([hidden as never], { hiddenCount: 1 }), counts: null, expandedDir: null, onToggleExpand: () => {},
    }));
    expect(html).not.toContain('data-testid="group-header"');
    expect(html).not.toContain("p1#session:A");
    expect(html).toContain("hiddenBar");
  });
});

describe("announceDrop — pointer drop uses the same live-region announcement as button moves (F5)", () => {
  const snapshot: CockpitSnapshot = { revision: 7, prScope: "mine", layout: null };
  const cards = [{ dir: "a", name: "Alpha" }, { dir: "b", name: "Beta" }, { dir: "c", name: "Charlie" }];
  const t = (key: string, values?: Record<string, unknown>) => `${key}:${JSON.stringify(values)}`;
  const organize = () => enterOrganize(snapshot, cards);

  it("a valid drop announces the dragged project at its actual resulting position", () => {
    const { next, announcement } = announceDrop(organize(), cards, "c", "a", t);
    expect(next.draft?.map((e) => e.project)).toEqual(["c", "a", "b"]);
    expect(announcement).toBe('organize.moved:{"name":"Charlie","position":1}');
  });

  it("a no-op drop (same project) announces nothing and keeps the draft", () => {
    const state = organize();
    const { next, announcement } = announceDrop(state, cards, "b", "b", t);
    expect(announcement).toBeNull();
    expect(next).toBe(state);
  });

  it("dropping an entry onto the one immediately after it changes nothing and announces nothing", () => {
    const state = organize();
    const { next, announcement } = announceDrop(state, cards, "a", "b", t);
    expect(announcement).toBeNull();
    expect(next).toBe(state);
    expect(state.draft?.map((e) => e.project)).toEqual(["a", "b", "c"]);
  });

  it("an unknown identity and a missing draft are rejected before announcing", () => {
    const state = organize();
    expect(announceDrop(state, cards, "unknown", "a", t)).toEqual({ next: state, announcement: null });
    const noDraft = { ...state, draft: null };
    expect(announceDrop(noDraft, cards, "c", "a", t)).toEqual({ next: noDraft, announcement: null });
  });

  it("a drop during a pending save is rejected before announcing", () => {
    const saving = { ...organize(), status: "saving" as const };
    expect(announceDrop(saving, cards, "c", "a", t)).toEqual({ next: saving, announcement: null });
  });
});

describe("ProjectsColumn — hub readiness guard (no idle-card flash)", () => {
  it("keeps the skeleton and hides ProjectVisibilityDisclosure while hub is still pending even after projects resolved", () => {
    const mission: Mission = {
      ...missionWithVisibility(
        [
          { dir: "v", visibility: "visible" as const },
          { dir: "h", visibility: "hidden" as const, prefs: { pinned: false, hiddenAt: "2026-09-19T00:00:00.000Z" } },
          { dir: "a", visibility: "autoHidden" as const },
        ],
        { hiddenCount: 1, autoHiddenCount: 1 },
      ),
      readiness: { kind: "loading", pending: ["hub"] },
    };
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {},
    }));
    expect(html).toContain("animate-pulse");
    expect(html).not.toContain('data-card-dir="v"');
    expect(html).not.toContain("hiddenBar");
    expect(html).not.toContain("autoHiddenBar");
  });

  it("exits skeleton and renders cards when hub failed (not pending)", () => {
    const mission: Mission = {
      ...missionWithVisibility([{ dir: "v", visibility: "visible" as const }]),
      readiness: { kind: "failed", failed: ["hub"], pending: [] },
    };
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {},
    }));
    expect(html).not.toContain("animate-pulse");
    expect(html).toContain('data-card-dir="v"');
  });

  it("renders cards immediately for a ready mission carrying pending or failed PR card metadata", () => {
    const mission: Mission = {
      ...missionWithVisibility([
        { dir: "v", visibility: "visible" as const, pr: { status: "loading" } },
        { dir: "e", visibility: "visible" as const, pr: { status: "error", error: "gh down" } },
      ]),
      readiness: { kind: "ready" },
    };
    const html = renderToStaticMarkup(createElement(ProjectsColumn, {
      reposRoot: REPOS_ROOT_DISPLAY, mission, counts: null, expandedDir: null, onToggleExpand: () => {},
    }));
    expect(html).not.toContain("animate-pulse");
    expect(html).toContain('data-card-dir="v"');
    expect(html).toContain('data-card-dir="e"');
  });
});
