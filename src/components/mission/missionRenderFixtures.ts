import type { MissionCard, MissionPane } from "@/lib/mission";

export function pane(over: Partial<MissionPane> & { pane: string }): MissionPane {
  return {
    tmuxIncarnation: "1:1", session: "s1", role: "lead", live: true, state: "needs-you",
    lastEventTs: null, pendingQuestion: null, capsuleStatus: null, capsuleMinutes: null, capsuleDeclaredAt: null,
    capsuleMergeAsk: null, capsuleQuestion: null, subagentCount: 0, capsuleEventId: null, tmuxSession: "s1", ...over,
  };
}

export function card(over: Partial<MissionCard> = {}): MissionCard {
  const dir = over.dir ?? "p";
  return {
    dir, name: dir, stage: "build", branch: "main", builder: "claude-code",
    gate: null, legacyGateField: false, now: "", residuals: [], updated: "2026-11-10T10:00:00-03:00",
    headline: "idle", hubReady: true, lastEventAgo: null, freshnessCount: null, freshnessWarning: false,
    sessions: [], pendingQuestions: [], timeline: [], pr: { status: "unknown" },
    codexSource: "ok", codexUntracked: false,
    heartbeat: new Array(60).fill(0), lastAction: null, prefs: { pinned: false, hiddenAt: null }, visibility: "visible",
    ...over,
  };
}
