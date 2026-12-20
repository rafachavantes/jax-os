import { describe, expect, it } from "vitest";
import type { Capsule, HubPane, PendingQuestion } from "@/types/workflow";
import type { MissionCard, MissionSession } from "./mission";
import { NOW, U, missionOf, mkHubProject, mkPane, mkSeat, mkSplit } from "./multiSessionFixtures";

function question(pane: string, eventId: number, tmuxIncarnation = "1:1"): PendingQuestion {
  return {
    eventId,
    pane,
    tmuxIncarnation,
    payload: { questions: [{ question: `Q${eventId}`, options: [] }] },
  };
}

function capsule(eventId: number, over: Partial<Capsule> = {}): Capsule {
  return {
    status: "blocked",
    minutes: null,
    declaredAt: new Date(NOW).toISOString(),
    eventId,
    mergeAsk: null,
    question: "Blocked?",
    ...over,
  };
}

function tmuxRow(card: MissionCard): Extract<MissionSession, { transport: "tmux" }> {
  const row = card.sessions.find((s): s is Extract<MissionSession, { transport: "tmux" }> => s.transport === "tmux");
  if (!row) throw new Error("tmux row expected");
  return row;
}

describe("mission card rows", () => {
  it("keeps hub question order across interleaved and anonymous sessions", () => {
    const A = U("a");
    const panes: HubPane[] = [
      mkPane({ pane: "%1", tmuxIncarnation: "1:1", session: "a", harnessSession: A, pendingQuestion: question("%1", 1) }),
      mkPane({ pane: "%2", tmuxIncarnation: "1:1", session: "b", harnessSession: A, pendingQuestion: question("%2", 2) }),
      mkPane({ pane: "%3", tmuxIncarnation: "1:1", session: "a", harnessSession: A, pendingQuestion: question("%3", 3) }),
      mkPane({ pane: "%4", tmuxIncarnation: "4:1", session: null, harnessSession: A }),
      mkPane({ pane: "%4", tmuxIncarnation: "4:2", session: null, harnessSession: A }),
    ];
    const seat = mkSeat({
      sessionId: A,
      panes: [
        { pane: "%1", tmuxIncarnation: "1:1" },
        { pane: "%2", tmuxIncarnation: "1:1" },
        { pane: "%3", tmuxIncarnation: "1:1" },
        { pane: "%4", tmuxIncarnation: "4:1" },
        { pane: "%4", tmuxIncarnation: "4:2" },
      ],
    });
    const m = missionOf({ p: mkHubProject({ panes, split: mkSplit({ seats: [seat] }) }) });
    const card = m.model.cards[0];

    expect(card.scope?.kind).toBe("session");
    if (card.scope?.kind !== "session") throw new Error("session scope expected");
    expect(card.scope.tmuxSessions).toEqual(["a", "b"]);
    expect(card.pendingQuestions.map((q) => q.eventId)).toEqual([1, 2, 3]);
    expect(
      m.model.inbox
        .filter((row) => row.kind === "question")
        .map((row) => (row.kind === "question" ? row.eventId : null)),
    ).toEqual([1, 2, 3]);

    const rows = card.sessions.map((row) => {
      if (row.transport !== "tmux") throw new Error("tmux row expected");
      return row;
    });
    expect(rows.map((row) => row.panes.map((p) => p.pane))).toEqual([["%1", "%3"], ["%2"], ["%4"], ["%4"]]);
    expect(rows.map((row) => row.panes.map((p) => p.pendingQuestion?.eventId ?? null))).toEqual([
      [1, 3],
      [2],
      [null],
      [null],
    ]);
    expect(rows.slice(2).map((row) => row.panes[0].tmuxIncarnation)).toEqual(["4:1", "4:2"]);
  });

  it("redacts each seat independently and retains project events", () => {
    const A = U("a");
    const B = U("b");
    const C = U("c");
    const X = U("x");
    const ids = [A, B, C];
    const panes = ids.map((id, index) => {
      const n = index + 1;
      return mkPane({
        pane: `%${n}`,
        tmuxIncarnation: "1:1",
        live: true,
        working: false,
        harnessSession: id,
        capsuleSession: n === 2 ? id : X,
        questionSession: n === 1 ? id : X,
        pendingQuestion: question(`%${n}`, n),
        capsule: capsule(10 + n),
      });
    });
    const seats = ids.map((id, index) =>
      mkSeat({ sessionId: id, panes: [{ pane: `%${index + 1}`, tmuxIncarnation: "1:1" }] }),
    );
    const m = missionOf({ p: mkHubProject({ panes, split: mkSplit({ seats }) }) });
    const parent = m.model.cards[0];
    const children = parent.group?.cards ?? [];
    expect(children).toHaveLength(3);

    const parentRow = tmuxRow(parent);
    expect(parent.pendingQuestions.map((q) => q.eventId)).toEqual([1, 2, 3]);
    expect(parentRow.panes.map((p) => p.capsuleEventId)).toEqual([11, 12, 13]);
    expect(parentRow.panes.map((p) => p.capsuleStatus)).toEqual(["blocked", "blocked", "blocked"]);
    expect(parentRow.panes.map((p) => p.capsuleQuestion)).toEqual(["Blocked?", "Blocked?", "Blocked?"]);

    const childRows = children.map(tmuxRow);
    expect(children.map((card) => (card.scope?.kind === "session" ? card.scope.sessionId : null))).toEqual([A, B, C]);
    expect(
      childRows.map((row) => {
        const p = row.panes[0];
        return [p.pendingQuestion?.eventId ?? null, p.capsuleEventId, p.state];
      }),
    ).toEqual([[1, null, "needs-you"], [null, 12, "needs-you"], [null, null, "idle"]]);
    expect(children.map((card) => card.headline)).toEqual(["needs-you", "needs-you", "idle"]);
    expect(children.map((card) => card.pendingQuestions.map((q) => q.eventId))).toEqual([[1], [], []]);
    for (const index of [0, 2]) {
      const p = childRows[index].panes[0];
      expect(p.capsuleQuestion).toBeNull();
      expect(p.capsuleStatus).toBeNull();
    }
    expect(childRows[1].panes[0].capsuleQuestion).toBe("Blocked?");
    expect(childRows[1].panes[0].capsuleStatus).toBe("blocked");

    expect(m.model.inbox).toHaveLength(2);
    expect(m.model.inbox[0]).toMatchObject({ kind: "question", pane: "%1", eventId: 1 });
    expect(m.model.inbox[1]).toMatchObject({
      kind: "attention",
      transport: "tmux",
      pane: "%2",
      tmuxIncarnation: "1:1",
      capsuleEventId: 12,
    });
  });

  it("recovers the underlying state after seat redaction", () => {
    const A = U("a");
    const X = U("x");
    const seat = mkSeat({ sessionId: A, panes: [{ pane: "%1", tmuxIncarnation: "1:1" }] });

    const runCase = (over: Partial<HubPane>, expected: "working" | "waiting" | "stuck" | "idle") => {
      const pane = mkPane({
        pane: "%1",
        tmuxIncarnation: "1:1",
        live: true,
        working: false,
        harnessSession: A,
        questionSession: X,
        pendingQuestion: question("%1", 1),
        ...over,
      });
      const m = missionOf({ p: mkHubProject({ panes: [pane], split: mkSplit({ seats: [seat] }) }) });
      const card = m.model.cards[0];
      const row = tmuxRow(card).panes[0];
      expect(card.headline).toBe(expected);
      expect(row.state).toBe(expected);
      expect(row.pendingQuestion).toBeNull();
      expect(card.pendingQuestions).toEqual([]);
      expect(m.model.inbox).toEqual([]);
      return row;
    };

    runCase({ working: true, capsule: null }, "working");
    runCase(
      { capsule: capsule(20, { status: "waiting", minutes: 5, declaredAt: new Date(NOW - 6 * 60_000).toISOString(), question: null }), capsuleSession: A },
      "waiting",
    );
    runCase(
      { capsule: capsule(20, { status: "waiting", minutes: 5, declaredAt: new Date(NOW - 7 * 60_000).toISOString(), question: null }), capsuleSession: A },
      "waiting",
    );
    runCase(
      { capsule: capsule(20, { status: "waiting", minutes: 5, declaredAt: new Date(NOW - (7 * 60_000 + 1)).toISOString(), question: null }), capsuleSession: A },
      "stuck",
    );
    const foreignRow = runCase(
      { capsule: capsule(20, { status: "waiting", minutes: 5, declaredAt: new Date(NOW - (7 * 60_000 + 1)).toISOString(), question: null }), capsuleSession: X },
      "idle",
    );
    expect(foreignRow.capsuleEventId).toBeNull();
    expect(foreignRow.capsuleMinutes).toBeNull();
    expect(foreignRow.capsuleDeclaredAt).toBeNull();
  });
});
