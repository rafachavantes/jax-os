import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));
vi.mock("@/components/RelativeTime", () => ({ RelativeTime: () => null }));
vi.mock("@tanstack/react-query", () => import("./missionQueryMock"));

import type { MissionCard, MissionPendingQuestion } from "@/lib/mission";
import { ProjectCard } from "./ProjectCard";
import { InboxStrip } from "./InboxStrip";
import { Mosaic } from "@/components/sessions/Mosaic";
import { MosaicCellDetail } from "@/components/sessions/MosaicCellDetail";
import { installTestDom } from "@/spa/testDom";
import { card as makeCard, pane } from "./missionRenderFixtures";

const stale: MissionPendingQuestion = {
  pane: "%1", eventId: 77, answerable: false,
  questions: [{ question: "Stale?", multiSelect: false, options: [{ label: "stale-opt" }] }],
};
const live: MissionPendingQuestion = {
  pane: "%2", eventId: 78,
  questions: [{ question: "Live?", multiSelect: false, options: [{ label: "alpha" }, { label: "beta" }] }],
};

const card: MissionCard = makeCard({
  headline: "needs-you",
  sessions: [{ transport: "tmux", session: "s1", panes: [pane({ pane: "%1", pendingQuestion: stale }), pane({ pane: "%2", pendingQuestion: live })] }],
  pendingQuestions: [stale, live],
});

const mission = {
  readiness: { kind: "ready" as const },
  model: {
    cards: [card], uncardedProjectNames: [], historicalTruncated: false, skipped: 0,
    inbox: [{ kind: "question" as const, dir: "p", name: "p", pane: "%1", eventId: 77, question: "Stale?", answerable: false as const }],
    inboxTotalCount: 1, inboxPrRemainder: 0, prTruncatedAny: false,
    codexSource: "ok" as const, tmuxSource: "ok" as const,
    hiddenCount: 0, autoHiddenCount: 0, reposRoot: "",
  },
};

function mosaicElement(onAction: (url: string, body: unknown) => void) {
  return createElement(Mosaic, {
    readiness: mission.readiness, cards: mission.model.cards, panesTail: null, busy: false,
    onAction, onOpenDetail: () => {}, onOpenMobile: () => {},
  });
}

function renderMosaic(): string {
  return renderToStaticMarkup(mosaicElement(() => {}));
}

describe("stale-answer agreement across card, inbox and Mosaic (spec §8.3)", () => {
  it("every surface shows the same reason and no controls for event 77", () => {
    const cardHtml = renderToStaticMarkup(createElement(ProjectCard, { card, expanded: false, onToggle: () => {} }));
    const inboxHtml = renderToStaticMarkup(createElement(InboxStrip, { mission, onExpand: () => {} }));
    const mosaicHtml = renderMosaic();
    for (const html of [cardHtml, inboxHtml, mosaicHtml]) {
      expect(html).toContain("actions.questionFromEarlierSession");
      expect(html).not.toContain("stale-opt");
    }
    // Both Mosaic containers (desktop list and mobile list) carry the unanswerable cell.
    const desktop = mosaicHtml.match(/<div class="hidden flex-col gap-5 lg:flex">([\s\S]*)<\/div><\/div><div class="flex flex-col gap-3 lg:hidden">/);
    const mobile = mosaicHtml.split('<div class="flex flex-col gap-3 lg:hidden">')[1] ?? "";
    expect(desktop).not.toBeNull();
    expect(desktop![1]).toContain('data-testid="mosaic-unanswerable"');
    expect(mobile).toContain('data-testid="mosaic-unanswerable"');
  });

  it("the mobile detail shows the reason and offers neither take-control nor a reply input", () => {
    const html = renderToStaticMarkup(createElement(MosaicCellDetail, {
      card, pane: card.sessions[0].transport === "tmux" ? card.sessions[0].panes[0] : pane({ pane: "%1" }),
      session: "s1", lines: null, busy: false, onAction: () => {}, onClose: () => {},
    }));
    expect(html).toContain("actions.questionFromEarlierSession");
    expect(html).toContain('data-testid="mosaic-unanswerable"');
    expect(html).not.toContain("stale-opt");
    expect(html).not.toContain("sessions.takeControl");
    expect(html).not.toContain("actions.freeformPlaceholder");
  });

  it("the answerable pane keeps its numbered options and targets event 78, never 77", () => {
    const onAction = vi.fn();
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    const dom = installTestDom();
    try {
      dom.mount(mosaicElement(onAction));
      const buttons = dom.findAll((el) => el.tagName === "BUTTON");
      const labels = buttons.map((el) => el.textContent.trim());
      expect(labels).toContain("1 · alpha");
      expect(labels).toContain("2 · beta");
      expect(dom.container.textContent).not.toContain("stale-opt");
      dom.click(buttons.find((el) => el.textContent.trim() === "1 · alpha")!);
      expect(onAction.mock.calls).toEqual([["/api/workflow/answer", { event_id: 78, reply: "1: 1" }]]);
    } finally {
      dom.unmount();
      vi.unstubAllGlobals();
    }
  });

  describe("capsule without a structured question (review F1)", () => {
    const capCard = (answerable: boolean): MissionCard => {
      const p = pane({ pane: "%9", capsuleStatus: "needs_input", capsuleEventId: 5, capsuleAnswerable: answerable });
      return { ...card, pendingQuestions: [], sessions: [{ transport: "tmux", session: "s1", panes: [p] }] };
    };
    const render = (answerable: boolean) => {
      const c = capCard(answerable);
      const pn = (c.sessions[0] as Extract<MissionCard["sessions"][number], { transport: "tmux" }>).panes[0];
      return {
        mosaic: renderToStaticMarkup(createElement(Mosaic, {
          readiness: { kind: "ready" }, cards: [c], panesTail: null, busy: false,
          onAction: () => {}, onOpenDetail: () => {}, onOpenMobile: () => {},
        })),
        detail: renderToStaticMarkup(createElement(MosaicCellDetail, {
          card: c, pane: pn, session: "s1", lines: null, busy: false, onAction: () => {}, onClose: () => {},
        })),
        inbox: renderToStaticMarkup(createElement(InboxStrip, {
          mission: { ...mission, model: { ...mission.model, cards: [c], inbox: [{ kind: "attention" as const, dir: "p", name: "p", status: "needs_input" as const, transport: "tmux" as const, pane: "%9", tmuxIncarnation: "1:1", capsuleEventId: 5 }] } },
          onExpand: () => {},
        })),
      };
    };

    it("unanswerable: reason everywhere, no Respond, no reply input", () => {
      const r = render(false);
      expect(r.mosaic.split("actions.answerUnreachable").length - 1).toBe(2); // desktop + mobile lists
      expect(r.mosaic).not.toContain("actions.respond");
      expect(r.detail).toContain("actions.answerUnreachable");
      expect(r.detail).not.toContain("actions.freeformPlaceholder");
      expect(r.detail).not.toContain("actions.submit");
      expect(r.inbox).not.toContain("actions.respond");
    });

    it("answerable: Respond stays on every surface", () => {
      const r = render(true);
      expect(r.mosaic).toContain("actions.respond");
      expect(r.detail).toContain("actions.freeformPlaceholder");
      expect(r.inbox).toContain("actions.respond");
    });
  });
});
