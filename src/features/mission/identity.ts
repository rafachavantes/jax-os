import { paneKey } from "@/lib/workflow";
import type { ProjectStage } from "@/types/mission";
import type { HubSessionSeat, HubSessionStatus } from "@/types/workflow";
import { bucketOf } from "./actions";
import type { BoardEntry, MissionBucket, MissionCard, MissionCardScope, MissionModel, MissionSessionStatus } from "./types";

// ---- Board identity helpers (spec §4, §5, §12) ---------------------------------------------

export function cardKey(card: Pick<MissionCard, "dir" | "key">): string {
  return card.key ?? card.dir;
}

export function projectSectionKey(dir: string): string {
  return `${dir}#project`;
}

export function unlinkedKey(dir: string): string {
  return `${dir}#unlinked`;
}

export function seatKey(dir: string, seat: Pick<HubSessionSeat, "sessionId" | "panes">): string {
  if (seat.sessionId !== null) return `${dir}#session:${seat.sessionId}`;
  const first = seat.panes[0];
  return `${dir}#pane:${first ? paneKey(first.pane, first.tmuxIncarnation) : "unknown"}`;
}

// The cards actually on screen: every project card, or the cards it groups. Pills, the filter,
// the stuck rail and the Mosaic count THIS list; project-scoped consumers keep `cards`.
export function boardCards(cards: MissionCard[]): MissionCard[] {
  return cards.flatMap((c) => c.group?.cards ?? [c]);
}

export function hiddenBoardCards(cards: MissionCard[]): MissionCard[] {
  return cards.flatMap((c) => {
    const hidden = c.visibility === "hidden" ? [c] : c.visibility === "visible" ? (c.group?.cards.filter((child) => child.visibility === "hidden") ?? []) : [];
    return hidden.map((card) => {
      if (card.projectContext?.hidden !== true) return card;
      const { key: _key, scope: _scope, ...projectCard } = card;
      return { ...projectCard, prefs: card.projectContext.prefs };
    });
  });
}

// and is omitted when none match; a plain card is kept iff it matches. `null` = no filter.
export function boardEntries(cards: MissionCard[], filter: MissionBucket | null): BoardEntry[] {
  const entries: BoardEntry[] = [];
  for (const card of cards) {
    if (card.visibility !== "visible") continue;
    if (card.group) {
      const matching = card.group.cards.filter((c) => c.visibility === "visible" && (filter === null || bucketOf(c.headline) === filter));
      if (matching.length > 0) entries.push({ kind: "group", project: card, cards: matching });
    } else if (filter === null || bucketOf(card.headline) === filter) {
      entries.push({ kind: "plain", card });
    }
  }
  return entries;
}

// Whether card (or group section) `key` is on screen under `filter`; Respond drops a filter that hides it.
export function boardShowsKey(cards: MissionCard[], filter: MissionBucket | null, key: string): boolean {
  return boardEntries(cards, filter).some((e) => (e.kind === "plain"
    ? cardKey(e.card) === key
    : projectSectionKey(e.project.dir) === key || e.cards.some((c) => cardKey(c) === key)));
}

const STAGE_BY_KIND: Record<"spec" | "plan" | "build" | "diff" | "merge", ProjectStage> = {
  spec: "spec", plan: "spec", build: "build", diff: "review", merge: "ship",
};
const BRANCH_KINDS = new Set(["build", "diff", "merge"]);

export function sessionStatusOf(s: HubSessionStatus | null | undefined): MissionSessionStatus | null {
  if (!s || s.latestKind === null) return null;
  const branch = BRANCH_KINDS.has(s.latestKind) ? s.latestTarget : null;
  const now = typeof s.lastSummary === "string" && s.lastSummary.trim().length > 0 ? s.lastSummary : null;
  return { stage: STAGE_BY_KIND[s.latestKind], branch, now };
}

export function sessionDisplay(scope: Extract<MissionCardScope, { kind: "session" }>): { kind: "name" | "short" | "new"; text: string | null } {
  const name = scope.name?.trim();
  if (name) return { kind: "name", text: name };
  if (scope.preEvent) return { kind: "new", text: null };
  if (scope.sessionId) return { kind: "short", text: scope.sessionId.slice(0, 8) };
  return { kind: "new", text: null };
}

// The board card that carries an inbox row's pending question or capsule event. null when no card
// holds it (e.g. a question asked by a conversation its pane no longer hosts): the inbox then has
// no Respond rather than opening an unrelated card.
export function boardCardKeyFor(card: MissionCard, eventId: number | null | undefined): string | null {
  if (eventId === null || eventId === undefined) return null;
  const holds = (c: MissionCard) => c.pendingQuestions.some((q) => q.eventId === eventId)
    || c.sessions.some((s) => (s.transport === "tmux" ? s.panes.some((p) => p.capsuleEventId === eventId) : s.capsuleEventId === eventId));
  const owner = (card.group?.cards ?? [card]).find(holds);
  return owner ? cardKey(owner) : null;
}

// Inbox attention-row Respond target: boardCardKeyFor, but null when the holding pane/session's
// capsule can no longer receive an answer (spec §8.3) — the card shows the reason instead.
export function attentionRespondTarget(card: MissionCard, eventId: number | null | undefined): string | null {
  const key = boardCardKeyFor(card, eventId);
  if (key === null) return null;
  const unanswerable = (card.group?.cards ?? [card]).some((c) => c.sessions.some((s) =>
    s.transport === "tmux" ? s.panes.some((p) => p.capsuleEventId === eventId && p.capsuleAnswerable === false)
      : s.capsuleEventId === eventId && s.capsuleAnswerable === false));
  return unanswerable ? null : key;
}
// The inbox stuck rail lists board cards (session and unlinked cards included), never projects —
// each row's Cancel targets that card's own run (spec §10, §12).
export function stuckBoardCards(model: MissionModel): MissionCard[] {
  return boardCards(model.cards).filter((c) => c.visibility === "visible" && c.headline === "stuck");
}
