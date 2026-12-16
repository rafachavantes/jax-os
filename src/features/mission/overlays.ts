import type { Envelope } from "@/lib/api";
import type { PrResult, WorktreeResult } from "@/types/mission";
import { newestPr, retainedCount, worstCi } from "./seats";
import type { Mission, MissionCard, MissionCardPr, MissionGroupFooter } from "./types";

type WorktreeSessions = { session: string | null; count: number }[] | undefined;

function prStatus(dir: string, prs: Envelope<Record<string, PrResult>> | undefined, githubEnabled: boolean): MissionCardPr {
  if (!githubEnabled) return { status: "disabled" };
  if (prs === undefined) return { status: "loading" };
  if (!prs.ok) return { status: "error", error: prs.error };
  const result = prs.data[dir];
  if (!result) return { status: "unknown" };
  if (!result.ok) return { status: "error", error: result.error };
  return {
    status: "ok",
    count: result.prs.length,
    ci: worstCi(result.prs),
    truncated: result.truncated,
    newest: newestPr(result.prs),
  };
}

function sessionRetained(sessions: WorktreeSessions, sessionId: string | null): number | null {
  return retainedCount(sessions, (s) => s !== null && s === sessionId);
}

function decorateChild(child: MissionCard, pr: MissionCardPr, sessions: WorktreeSessions): MissionCard {
  const withPr: MissionCard = { ...child, pr };
  const scope = child.scope;
  if (scope?.kind === "session") return { ...withPr, retainedWorktrees: sessionRetained(sessions, scope.sessionId) };
  return withPr;
}

export function withMissionOverlays(
  base: Mission,
  prs: Envelope<Record<string, PrResult>> | undefined,
  worktrees: Envelope<Record<string, WorktreeResult>> | undefined,
  githubEnabled: boolean,
): Mission {
  if (prs === undefined && worktrees === undefined && githubEnabled) return base;
  const worktreesOk = worktrees !== undefined && worktrees.ok;
  const cards = base.model.cards.map((card): MissionCard => {
    const pr = prStatus(card.dir, prs, githubEnabled);
    const wr = worktreesOk ? worktrees.data[card.dir] : undefined;
    const wrSessions = wr && wr.ok ? wr.sessions : undefined;
    const total = wr && wr.ok && wr.count > 0 ? wr.count : null;
    if (card.group) {
      const openIds = new Set(card.group.cards.flatMap((c) => {
        const scope = c.scope;
        return scope?.kind === "session" && scope.sessionId !== null ? [scope.sessionId] : [];
      }));
      const retained = retainedCount(wrSessions, (s) => s === null || !openIds.has(s));
      const unownedLastRun = card.group.footer?.unownedLastRun ?? null;
      const footer: MissionGroupFooter | null = retained !== null || unownedLastRun !== null
        ? { retainedWorktrees: retained, unownedLastRun }
        : null;
      return {
        ...card,
        pr,
        retainedWorktrees: total,
        group: {
          cards: card.group.cards.map((child) => decorateChild(child, pr, wrSessions)),
          footer,
        },
      };
    }
    if (card.scope?.kind === "session") {
      const sessionId = card.scope.sessionId;
      const context = card.projectContext;
      const projectContext = context
        ? { ...context, retainedWorktrees: retainedCount(wrSessions, (s) => s === null || s !== sessionId) }
        : undefined;
      return {
        ...card,
        pr,
        retainedWorktrees: sessionRetained(wrSessions, sessionId),
        ...(projectContext ? { projectContext } : {}),
      };
    }
    return { ...card, pr, retainedWorktrees: total };
  });
  const prTruncatedAny = cards.some((c) => c.pr.status === "ok" && c.pr.truncated);
  return {
    readiness: base.readiness,
    model: { ...base.model, cards, prTruncatedAny, inboxPrRemainder: 0 },
  };
}
