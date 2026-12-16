import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));
vi.mock("react-router", () => ({
  Link: ({ to, state, children, ...rest }: { to: string; state?: unknown; children?: React.ReactNode } & Record<string, unknown>) =>
    createElement("a", { href: to, ...(state !== undefined ? { "data-router-state": JSON.stringify(state) } : {}), ...rest }, children),
}));
vi.mock("./SourceWarning", () => ({
  SourceWarning: ({ label, detail }: { label: string; detail: string }) =>
    createElement("div", { "data-testid": "source-warning" }, `${label} — ${detail}`),
}));
vi.mock("@/components/RelativeTime", () => ({ RelativeTime: () => null }));
const postSpy = vi.hoisted(() => vi.fn(async () => ({ ok: true, data: {} })));
vi.mock("@/lib/mission", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/mission")>();
  return { ...actual, postWorkflowAction: postSpy };
});

import type { InboxRow, Mission, MissionCard, MissionPane } from "@/lib/mission";
import { expandAndScroll, runQuestionAction, runStuckCancel, InboxStrip } from "./InboxStrip";

function missionOf(inbox: InboxRow[]): Mission {
  return {
    readiness: { kind: "ready" },
    model: {
      cards: [], uncardedProjectNames: [], historicalTruncated: false, skipped: 0,
      inbox, inboxTotalCount: inbox.length, inboxPrRemainder: 0, prTruncatedAny: false,
      codexSource: "ok", tmuxSource: "ok",
      hiddenCount: 0, autoHiddenCount: 0, reposRoot: "",
    },
  };
}

describe("InboxStrip — hidden when nothing waits (mobile AFK-move follow-up)", () => {
  it("renders nothing (null) for an empty, ready mission even with pending or failed PR card metadata", () => {
    const base = missionOf([]);
    const mission: Mission = {
      ...base,
      model: {
        ...base.model,
        cards: [
          { dir: "p1", pr: { status: "loading" } } as never,
          { dir: "p2", pr: { status: "error", error: "gh down" } } as never,
        ],
      },
    };
    const html = renderToStaticMarkup(createElement(InboxStrip, { mission, onExpand: () => {} }));
    expect(html).toBe("");
  });
  it("still renders the warning for a failed required source even with an empty inbox", () => {
    const failedMission: Mission = { ...missionOf([]), readiness: { kind: "failed", failed: ["hub"], pending: [] } };
    const html = renderToStaticMarkup(createElement(InboxStrip, { mission: failedMission, onExpand: () => {} }));
    expect(html).toContain("data-testid=\"source-warning\"");
    expect(html).toContain("unavailable");
  });
});

describe("InboxStrip — transport-aware attention rows", () => {
  it("a native Codex attention row is visible and has no tmux action", () => {
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionOf([
        { kind: "attention", dir: "p1", name: "p1", status: "needs_input", transport: "codex", threadId: "0191f0aa-1234-7000-8000-000000000001", capsuleEventId: null },
      ]),
      onExpand: () => {},
    }));
    expect(html).toContain("codexSession");
    expect(html).toContain("0191f0aa");
    expect(html).not.toContain('href="/tmux"');
    expect(html).not.toContain("openTmux");
  });

  it("a Claude pane attention row retains its tmux action when the live owner is proven", () => {
    const card: MissionCard = {
      ...cardBase,
      sessions: [{ transport: "tmux", session: "s", panes: [{
        pane: "%1", tmuxIncarnation: "1:1", session: "s", role: "lead", state: "needs-you", lastEventTs: null,
        pendingQuestion: null, capsuleEventId: 5, capsuleStatus: "blocked", capsuleMinutes: null,
        capsuleDeclaredAt: null, capsuleMergeAsk: null, capsuleQuestion: null, live: true, tmuxSession: "s",
        subagentCount: 0, harnessSession: "sess-a",
      }] }],
    };
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionWithCards([
        { kind: "attention", dir: "p1", name: "p1", status: "blocked", transport: "tmux", pane: "%1", tmuxIncarnation: "1:1", capsuleEventId: 5 },
      ], [card]),
      onExpand: () => {},
    }));
    expect(html).toContain('href="/tmux?kind=card');
    expect(html).toContain("openTmux");
  });

  it("hides every tmux affordance when ttyd is disabled", () => {
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionOf([{ kind: "question", dir: "p1", name: "p1", pane: "%1", eventId: 1, question: "?" }]),
      onExpand: () => {},
      ttydEnabled: false,
    }));
    expect(html).not.toContain("openTmux");
    expect(html).not.toContain('href="/tmux"');
  });

  it("keeps the generic sessions navigation when ttyd is enabled (default)", () => {
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionOf([{ kind: "question", dir: "p1", name: "p1", pane: "%1", eventId: 1, question: "?" }]),
      onExpand: () => {},
    }));
    expect(html).toContain('href="/tmux"');
    expect(html).toContain("openTmux");
  });

  it("an attention row without a proven live owner keeps only the generic sessions navigation", () => {
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionOf([
        { kind: "attention", dir: "p1", name: "p1", status: "blocked", transport: "tmux", pane: "%1", tmuxIncarnation: "9:9", capsuleEventId: null },
      ]),
      onExpand: () => {},
    }));
    expect(html).toContain('href="/tmux"');
    expect(html).not.toContain('href="/tmux?kind=card');
  });
});

describe("InboxStrip — exact event ownership before an exact target link (M3b corrections)", () => {
  const owned = (overrides: Partial<MissionPane> = {}): MissionPane => ({
    pane: "%1", tmuxIncarnation: "1:1", session: "s", role: "lead", state: "needs-you",
    lastEventTs: null, pendingQuestion: null, capsuleEventId: 22, capsuleStatus: "needs_input",
    capsuleMinutes: null, capsuleDeclaredAt: null, capsuleMergeAsk: null, capsuleQuestion: "Current capsule",
    live: true, tmuxSession: "s", subagentCount: 0, harnessSession: "sess-a", ...overrides,
  });
  const cardWith = (paneOverrides: Partial<MissionPane> = {}): MissionCard => ({
    ...cardBase,
    sessions: [{ transport: "tmux", session: "s", panes: [owned(paneOverrides)] }],
  });
  const question = (eventId: number): InboxRow => ({ kind: "question", dir: "p1", name: "p1", pane: "%1", eventId, question: "Old question" });
  const attention = (eventId: number | null): InboxRow => ({ kind: "attention", dir: "p1", name: "p1", status: "needs_input", transport: "tmux", pane: "%1", tmuxIncarnation: "1:1", capsuleEventId: eventId });
  const href = (row: InboxRow, card: MissionCard) =>
    renderToStaticMarkup(createElement(InboxStrip, { mission: missionWithCards([row], [card]), onExpand: () => {} }));

  it("links a question only to its own current pending question on that pane", () => {
    const card = cardWith({ pendingQuestion: { pane: "%1", eventId: 11, questions: [{ question: "Current question", multiSelect: false, options: [] }] } });
    expect(href(question(11), card)).toContain('href="/tmux?kind=card');
    expect(href(question(12), card)).not.toContain('href="/tmux?kind=card');
  });

  it("links attention only to the row's non-null current capsule event", () => {
    const card = cardWith();
    expect(href(attention(22), card)).toContain('href="/tmux?kind=card');
    expect(href(attention(11), card)).not.toContain('href="/tmux?kind=card');
    expect(href(attention(null), card)).not.toContain('href="/tmux?kind=card');
  });

  it("keeps generic navigation for superseded question events, unanswerable ownership and dead panes", () => {
    const superseded = cardWith({ pendingQuestion: { pane: "%1", eventId: 22, questions: [] } });
    expect(href(question(11), superseded)).not.toContain('href="/tmux?kind=card');
    const unanswerable = cardWith({ pendingQuestion: { pane: "%1", eventId: 11, questions: [], answerable: false } });
    expect(href(question(11), unanswerable)).not.toContain('href="/tmux?kind=card');
    expect(href(question(11), cardWith({ pendingQuestion: { pane: "%9", eventId: 11, questions: [] } }))).not.toContain('href="/tmux?kind=card');
    expect(href(attention(22), cardWith({ capsuleAnswerable: false }))).not.toContain('href="/tmux?kind=card');
    expect(href(question(11), cardWith({ live: false, pendingQuestion: { pane: "%1", eventId: 11, questions: [] } }))).not.toContain('href="/tmux?kind=card');
  });

  it("keeps generic navigation when the harness identity is unrecorded and links the explicit null seat", () => {
    const unrecorded = cardWith({ pendingQuestion: { pane: "%1", eventId: 11, questions: [] } });
    const unrecordedSession = unrecorded.sessions[0];
    if (unrecordedSession.transport !== "tmux") throw new Error("tmux fixture expected");
    delete (unrecordedSession.panes[0] as unknown as Record<string, unknown>).harnessSession;
    expect(href(question(11), unrecorded)).not.toContain('href="/tmux?kind=card');

    const unidentified = cardWith({ harnessSession: null, pendingQuestion: { pane: "%1", eventId: 11, questions: [] } });
    const html = href(question(11), unidentified);
    expect(html).toContain('href="/tmux?kind=card');
    expect(html).toContain("harnessSession=");
  });
});

describe("InboxStrip — accepts onExpand (spec §6, Decision 13a, wired by Task 9, round-1 F9)", () => {
  it("renders a non-empty inbox's real rows, not just the trivial empty-model case, with onExpand supplied (unused by any row until Task 9)", () => {
    const inbox: InboxRow[] = [{ kind: "gate", dir: "p1", name: "Alpha", gate: "awaiting-approval", updated: "2026-09-19T10:00:00.000Z" }];
    const html = renderToStaticMarkup(createElement(InboxStrip, { mission: missionOf(inbox), onExpand: () => {} }));
    expect(html).toContain("Alpha");
    expect(html).toContain("title"); // the count-bearing key path was taken, not titleEmpty
    expect(html).not.toContain("titleEmpty");
  });
});

function missionWithCards(inbox: InboxRow[], cards: MissionCard[]): Mission {
  const m = missionOf(inbox);
  return { ...m, model: { ...m.model, cards } };
}

const cardBase: MissionCard = {
  dir: "p1", name: "p1", stage: "build", branch: "main", builder: "claude-code",
  gate: null, legacyGateField: false, now: "", residuals: [], updated: "2026-09-19T10:00:00.000Z",
  headline: "stuck", hubReady: true, lastEventAgo: null, freshnessCount: null, freshnessWarning: false,
  sessions: [], pendingQuestions: [], timeline: [], pr: { status: "unknown" },
  codexSource: "ok", codexUntracked: false,
  heartbeat: new Array(60).fill(0), lastAction: null, prefs: { pinned: false, hiddenAt: null }, visibility: "visible",
};

describe("InboxStrip — stuck rows and two-segment title (spec §6, Decisions 7/8, round-1 F6/F7)", () => {
  it("both counts when both present; PR rows excluded from the needs-you count (F6); n===0/m>0 renders stuckTitle alone (F7)", () => {
    const both = renderToStaticMarkup(createElement(InboxStrip, { mission: missionWithCards([{ kind: "gate", dir: "p2", name: "p2", gate: "awaiting-approval", updated: "2026-09-19T10:00:00.000Z" }], [cardBase]), onExpand: () => {} }));
    expect(both).toContain("title");
    expect(both).toContain("stuckSuffix");
    // Plan deviation: the PR-only fixture carries NO stuck cards (the plan's draft paired it with
    // cardBase, which routes the title to the stuckTitle branch and makes the "count path" assertion
    // unable to pass) — F6's own point is the baseTitle key path, so the PR-only inbox stands alone.
    const prOnly = renderToStaticMarkup(createElement(InboxStrip, { mission: missionWithCards([{ kind: "pr", dir: "p3", name: "p3", number: 1, url: "https://x", ci: "green" }], []), onExpand: () => {} })); // F6: PR-only still takes the "count" key path, not titleEmpty
    expect(prOnly).toContain("title");
    expect(prOnly).not.toContain("titleEmpty");
    const stuckOnly = renderToStaticMarkup(createElement(InboxStrip, { mission: missionWithCards([], [cardBase]), onExpand: () => {} })); // cardBase.headline === "stuck", zero inbox rows
    expect(stuckOnly).toContain("stuckTitle");
    expect(stuckOnly).not.toContain("titleEmpty");
    expect(stuckOnly).not.toContain("stuckSuffix");
  });
  it("a stuck card with activeRun renders Cancelar run; without activeRun renders none", () => {
    const withRun = { ...cardBase, activeRun: { runId: "r1", startedAt: null, kind: "build" as const, runtime: "claude" as const, target: "x", count: 1, lastStep: null, stage: "build" as const, descriptionKey: "building" as const, targetKind: "branch" as const } };
    const html = renderToStaticMarkup(createElement(InboxStrip, { mission: missionWithCards([], [withRun]), onExpand: () => {} }));
    expect(html).toContain("actions.cancel");
    const noRun = renderToStaticMarkup(createElement(InboxStrip, { mission: missionWithCards([], [{ ...cardBase, activeRun: null }]), onExpand: () => {} }));
    expect(noRun).not.toContain("actions.cancel");
  });
});

describe("InboxStrip — question row actions (spec §6, Decision 9)", () => {
  const mergeQ = { question: "May I merge `x` into `main`?", multiSelect: false, options: [{ label: "Sim" }, { label: "Não" }] };
  it("a merge-shaped question row renders its own options — no regex-driven merge kind (native answer delivery D1)", () => {
    const card = { ...cardBase, headline: "needs-you" as const, pendingQuestions: [{ pane: "%1", eventId: 9, questions: [mergeQ] }] };
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionWithCards([{ kind: "question", dir: "p1", name: "p1", pane: "%1", eventId: 9, question: mergeQ.question }], [card]),
      onExpand: () => {},
    }));
    expect(html).not.toContain("actions.approveMerge");
    expect(html).toContain("Sim");
    expect(html).toContain("Não");
  });
  it("a bare-capsule (hasQuestionText false) question row renders no button — attention rows never had one, unchanged", () => {
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionOf([{ kind: "attention", dir: "p1", name: "p1", status: "blocked", transport: "tmux", pane: "%1", tmuxIncarnation: "1:1", capsuleEventId: null }]),
      onExpand: () => {},
    }));
    expect(html).not.toContain("actions.respond");
    expect(html).toContain("blocked");
  });
  it("a gate row with no live capsule on any pane renders nothing at all (spec §5a narrowing)", () => {
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionWithCards([{ kind: "gate", dir: "p1", name: "p1", gate: "awaiting-approval", updated: "2026-09-19T10:00:00.000Z" }], [{ ...cardBase, headline: "needs-you" as const, gate: "awaiting-approval" as const }]),
      onExpand: () => {},
    }));
    expect(html).not.toContain("actions.approveMerge");
  });

  it("a gate row with a live lead-role tmux capsule renders Aprovar merge / Não", () => {
    const card = { ...cardBase, headline: "needs-you" as const, gate: "awaiting-approval" as const, branch: "feat/x",
      sessions: [{ transport: "tmux" as const, session: "s", panes: [
        { pane: "%1", tmuxIncarnation: "1:1", session: "s", role: "lead" as const, state: "needs-you" as const, lastEventTs: null, pendingQuestion: null, capsuleEventId: 9, capsuleStatus: "needs_input" as const, capsuleMinutes: null, capsuleDeclaredAt: null, live: true, tmuxSession: null, subagentCount: 0, capsuleMergeAsk: null, capsuleQuestion: null },
      ] }] };
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionWithCards([{ kind: "gate", dir: "p1", name: "p1", gate: "awaiting-approval", updated: "2026-09-19T10:00:00.000Z" }], [card]),
      onExpand: () => {},
    }));
    expect(html).toContain("actions.approveMerge");
  });
  it("a card with two pending questions renders two rows, each resolving its own eventId's options (F2)", () => {
    const q1 = { pane: "%1", eventId: 9, questions: [{ question: "Env?", multiSelect: false, options: [{ label: "dev" }, { label: "stg" }] }] };
    const q2 = { pane: "%2", eventId: 10, questions: [{ question: "Deploy?", multiSelect: false, options: [{ label: "yes" }, { label: "no" }] }] };
    const card = { ...cardBase, headline: "needs-you" as const, pendingQuestions: [q1, q2] };
    const html = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionWithCards([
        { kind: "question", dir: "p1", name: "p1", pane: "%1", eventId: 9, question: q1.questions[0].question },
        { kind: "question", dir: "p1", name: "p1", pane: "%2", eventId: 10, question: q2.questions[0].question },
      ], [card]),
      onExpand: () => {},
    }));
    // Pre-fix, both rows resolve pendingQuestions[0] (q1) — the second row's own options (yes/no) never render.
    expect(html).toContain(">dev<");
    expect(html).toContain(">stg<");
    expect(html).toContain(">yes<");
    expect(html).toContain(">no<");
  });
  it("an empty-text question row (structured but blank) renders the bare-capsule fallback, no quoted text or button (round-1 F8)", () => {
    const card = { ...cardBase, headline: "needs-you" as const, sessions: [{ transport: "tmux" as const, session: "s", panes: [{ pane: "%1", tmuxIncarnation: "1:1", session: "s", role: "lead" as const, state: "needs-you" as const, lastEventTs: null, pendingQuestion: { pane: "%1", eventId: 1, questions: [{ question: "", multiSelect: false, options: [] }] }, capsuleEventId: 5, capsuleStatus: "blocked" as const, capsuleMinutes: null, capsuleDeclaredAt: null, capsuleMergeAsk: null, capsuleQuestion: null, live: true, tmuxSession: null, subagentCount: 0, harnessSession: "sess-a" }] }] };
    const html = renderToStaticMarkup(createElement(InboxStrip, { mission: missionWithCards([{ kind: "question", dir: "p1", name: "p1", pane: "%1", eventId: 1, question: "" }], [card]), onExpand: () => {} }));
    expect(html).not.toContain("actions.respond");
    expect(html).not.toContain("actions.approveMerge");
    expect(html).not.toContain("“”"); // no blank quoted text (JSX decodes &ldquo;/&rdquo; to real quote chars)
    expect(html).toContain("blocked"); // InboxLine's `t` is scoped to "mission.inbox" already, bare key
    expect(html).toContain('href="/tmux?kind=card');
  });
});

describe("InboxStrip — direct handler tests, no jsdom (round-2 F4)", () => {
  it("expandAndScroll calls onExpand(dir) and scrollIntoView on the matching card", () => {
    const scrollIntoView = vi.fn();
    vi.stubGlobal("document", { querySelector: vi.fn(() => ({ scrollIntoView })) });
    const onExpand = vi.fn();
    expandAndScroll("p1", onExpand);
    expect(onExpand).toHaveBeenCalledExactlyOnceWith("p1");
    expect(document.querySelector).toHaveBeenCalledWith('[data-card-key="p1"]');
    expect(scrollIntoView).toHaveBeenCalledOnce();
    vi.unstubAllGlobals();
  });
  it("runQuestionAction posts url/body and toggles busy around it", async () => {
    postSpy.mockClear();
    const setBusy = vi.fn();
    await runQuestionAction("/api/workflow/answer", { event_id: 9, reply: "1" }, setBusy);
    expect(postSpy).toHaveBeenCalledExactlyOnceWith("/api/workflow/answer", { event_id: 9, reply: "1" });
    expect(setBusy).toHaveBeenNthCalledWith(1, true);
    expect(setBusy).toHaveBeenNthCalledWith(2, false);
  });
  it("runStuckCancel posts cancel with run_id and dismisses the confirm dialog", async () => {
    postSpy.mockClear();
    const setBusy = vi.fn();
    const setConfirming = vi.fn();
    const card = { ...cardBase, activeRun: { runId: "r1", startedAt: null, kind: "build" as const, runtime: "claude" as const, target: "x", count: 1, lastStep: null, stage: "build" as const, descriptionKey: "building" as const, targetKind: "branch" as const }, activeRuns: [] };
    await runStuckCancel("r1", card, setBusy, setConfirming);
    expect(postSpy).toHaveBeenCalledExactlyOnceWith("/api/workflow/cancel", { run_id: "r1" });
    expect(setBusy).toHaveBeenNthCalledWith(1, true);
    expect(setBusy).toHaveBeenNthCalledWith(2, false);
    expect(setConfirming).toHaveBeenCalledExactlyOnceWith(false);
  });
});

describe("InboxStrip — M2 bounded preview (spec AC2)", () => {
  it("shows the first three requests, hides the rest behind Show all, and keeps the count on the full set", () => {
    const rows: InboxRow[] = Array.from({ length: 5 }, (_, i) => ({
      kind: "gate", dir: `p${i}`, name: `Project ${i}`, gate: "awaiting-approval" as const, updated: "2026-11-18T00:00:00.000Z",
    }));
    const html = renderToStaticMarkup(createElement(InboxStrip, { mission: missionOf(rows), onExpand: () => {} }));
    expect(html).toContain("Project 0");
    expect(html).toContain("Project 2");
    expect(html).not.toContain("Project 3");
    expect(html).not.toContain("Project 4");
    expect(html).toContain("showAll");
    expect(html).toContain("title"); // the count-bearing title still describes all five
  });
});

describe("InboxStrip — View branch diff on merge approval rows (MOA-552)", () => {
  it("renders View branch diff linking to branch+base when mergeAsk carries branch and target, and omits it on legacy gate fallback", () => {
    const mergeCard: MissionCard = {
      ...cardBase,
      headline: "needs-you",
      gate: "awaiting-approval",
      sessions: [{
        transport: "tmux",
        session: "s",
        panes: [{
          pane: "%1", tmuxIncarnation: "1:1", session: "s", role: "lead", state: "needs-you",
          lastEventTs: null, pendingQuestion: null, capsuleEventId: 9, capsuleStatus: "needs_input",
          capsuleMinutes: null, capsuleDeclaredAt: null, live: true, tmuxSession: null, subagentCount: 0,
          capsuleMergeAsk: 1, capsuleMergeBranch: "feat/x", capsuleMergeTarget: "main", capsuleQuestion: "May I merge?",
        }],
      }],
    };
    const withLink = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionWithCards(
        [{ kind: "gate", dir: "p1", name: "p1", gate: "awaiting-approval", updated: "2026-12-10T10:00:00.000Z" }],
        [mergeCard],
      ),
      onExpand: () => {},
    }));
    expect(withLink).toContain("actions.viewBranchDiff");
    expect(withLink).toContain('href="/executions/diff?project=p1&amp;branch=feat%2Fx&amp;base=main"');
    expect(withLink).toContain('data-router-state="{&quot;from&quot;:&quot;/&quot;}"');

    const fallbackCard: MissionCard = {
      ...cardBase,
      headline: "needs-you",
      gate: "awaiting-approval",
      sessions: [{
        transport: "tmux",
        session: "s",
        panes: [{
          pane: "%1", tmuxIncarnation: "1:1", session: "s", role: "lead", state: "needs-you",
          lastEventTs: null, pendingQuestion: null, capsuleEventId: 9, capsuleStatus: "needs_input",
          capsuleMinutes: null, capsuleDeclaredAt: null, live: true, tmuxSession: null, subagentCount: 0,
          capsuleMergeAsk: null, capsuleQuestion: null,
        }],
      }],
    };
    const withoutLink = renderToStaticMarkup(createElement(InboxStrip, {
      mission: missionWithCards(
        [{ kind: "gate", dir: "p1", name: "p1", gate: "awaiting-approval", updated: "2026-12-10T10:00:00.000Z" }],
        [fallbackCard],
      ),
      onExpand: () => {},
    }));
    expect(withoutLink).toContain("actions.approveMerge");
    expect(withoutLink).not.toContain("actions.viewBranchDiff");
  });
});
