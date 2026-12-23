import { paneKey } from "@/lib/workflow";
import type { ProjectGate } from "@/types/mission";
import type { SessionAccessSelector } from "@/lib/sessionAccess";
import type { Capsule, HubCodexSession, HubPane, PaneRuntime, PendingQuestion } from "@/types/workflow";
import { liveSessions } from "./types";
import type { MissionCard, MissionPendingQuestion, MissionPane, MissionQuestion, MissionSession, MissionState, MosaicPaneAction, MosaicPaneState } from "./types";

// Same formula as evaluateStaleness (src/server/db/workflows.ts): declaredAt + max(2min, 20% of
// the declared window). Duplicated deliberately — this module cannot import the DB-backed
// original without pulling a src/server value import into a client-importable file.
function isPastStuckDeadline(declaredAtIso: string, capsuleMinutes: number, nowMs: number): boolean {
  const declaredAtMs = Date.parse(declaredAtIso);
  const n = capsuleMinutes;
  const deadlineMs = declaredAtMs + (n * 60 + Math.max(120, n * 60 * 0.2)) * 1000;
  return nowMs > deadlineMs;
}

// Per-pane state. Liveness is checked FIRST: a dead pane's stale
// needs_input/blocked capsule or pending question must never surface as current attention.
// `working` already combines "live" and "has an open turn" (Task 4's
// isWorking()) — since the branch below only reaches it after `p.live` is confirmed true, using
// `working` here is exactly equivalent to a standalone "open turn" check in that position.
export function paneState(p: HubPane, nowMs: number): MissionState {
  if (!p.live) return "idle";
  if (p.pendingQuestion || p.capsule?.status === "blocked" || p.capsule?.status === "needs_input") {
    return "needs-you";
  }
  if (p.working) return "working";
  // Phase 3 Decision 8: a stopped main turn with an open subagent still reads as working.
  if (p.subagentCount > 0) return "working";
  if (p.capsule?.status === "waiting") {
    return typeof p.capsule.minutes === "number" &&
      isPastStuckDeadline(p.capsule.declaredAt, p.capsule.minutes, nowMs)
      ? "stuck" : "waiting";
  }
  return "idle";
}


// Sessions mosaic spec §6: the 3-level Codeman pulse + idle-stale fold, checked top to bottom,
// first match wins. Called ONLY on panes that already survived the live===true filter (Task 3's
// mosaicGroups) — a dead pane never reaches this function (round-1 F1), so it never needs
// `.live` itself. Deliberately collapses paneState's four non-attention values (idle, waiting,
// stuck, unknown) into one static "idle-stale" reading — full six-way nuance stays one click
// away in the existing card/viewer, never lost, just not painted on a small cell.
export function mosaicPaneState(pane: Pick<MissionPane, "state" | "capsuleStatus" | "pendingQuestion"> & { runtime?: PaneRuntime }): MosaicPaneState {
  // A proven native Codex terminal carries native attention, never a tmux question/answer path.
  if (pane.runtime === "codex" && pane.state === "needs-you") return "waiting-for-input";
  if (pane.capsuleStatus === "blocked") return "blocked-permission";
  if (pane.capsuleStatus === "needs_input" || pane.pendingQuestion !== null) return "waiting-for-input";
  if (pane.state === "working") return "working";
  return "idle-stale";
}

// Sessions mosaic spec §8 Decision 17 (round-1 F2/F3): PANE-scoped — reads pendingQuestion/
// capsuleStatus/capsuleEventId directly, NEVER pendingUiAction(card, …)/selectPendingAction(card):
// a card-level match can select ANOTHER pane's question, and a card's gate/mergeNow action must
// never leak onto an unrelated pane's cell. Deliberately does NOT reuse hasQuestionText (Decision
// 9a) — that predicate takes a card-shaped `{pendingQuestions}` input; this one takes a single
// pane's own pendingQuestion, a different shape, so the "real text" check is inlined below instead
// of forcing an adapter over a one-line predicate. `capsuleEventId` is carried on the "open-pane"
// result (round-2 review F1) because that is the event the blocked-permission action targets —
// Part 2's "abrir pane"/detail link needs it, and reading it straight off `pane` (never through
// `pendingUiAction`) keeps this function pane-scoped by construction.
export function mosaicPaneAction(pane: Pick<MissionPane, "pendingQuestion" | "capsuleStatus" | "capsuleEventId" | "capsuleAnswerable">): MosaicPaneAction {
  const pq = pane.pendingQuestion;
  if (pq !== null) {
    // Asked by an earlier conversation in this pane: same reason, no controls (spec §8.3).
    if (pq.answerable === false) return { kind: "unanswerable", pendingQuestion: pq };
    const q0 = pq.questions[0];
    const singleSimple = pq.questions.length === 1 && q0 !== undefined && !q0.multiSelect
      && typeof q0.question === "string" && q0.question.trim().length > 0;
    return singleSimple ? { kind: "options", pendingQuestion: pq } : { kind: "respond" };
  }
  if (pane.capsuleStatus === "needs_input") return pane.capsuleAnswerable === false ? { kind: "capsule-unanswerable" } : { kind: "respond" };
  if (pane.capsuleStatus === "blocked") return { kind: "open-pane", capsuleEventId: pane.capsuleEventId };
  return { kind: "none" };
}

// Native Codex session state. Live runtime flags take precedence; idle consults
// this session's own pending attention and in-flight runs before its last capsule. "unknown" means
// the live source is unavailable — it is never evidence of work, and headlineFor excludes it so a
// source warning never hides a genuinely working Claude pane. Unavailable statuses are classified
// BEFORE any stale capsule/attention is consulted: a not-loaded/systemError
// session must never promote old attention into a current action.
function codexSessionState(s: HubCodexSession, nowMs: number): MissionState {
  if (!s.sourceOk) return "unknown";
  if (s.status === "notLoaded" || s.status === "systemError" || s.status === "unknown") return "unknown";
  if (s.attention || s.pendingAttention) return "needs-you";
  if (s.working) return "working";
  // Phase 3 Decision 8: same subagent fold as paneState above, keyed on harness_session server-side.
  if (s.subagentCount > 0) return "working";
  if (s.capsule?.status === "blocked" || s.capsule?.status === "needs_input") return "needs-you";
  if (s.runInFlight) return "waiting";
  if (s.capsule?.status === "waiting") {
    return typeof s.capsule.minutes === "number" &&
      isPastStuckDeadline(s.capsule.declaredAt, s.capsule.minutes, nowMs)
      ? "stuck" : "waiting";
  }
  return "idle";
}

// Spec §6 Decision 11a (round-2 F1): the blocked/needs_input narrowing both MissionPane and the
// codex MissionSession arm expose as `capsuleStatus` — the same narrowing paneState applies above.
// Explicitly typed so TS keeps the literal union through a contextually-typed object literal.
function capsuleStatusOf(capsule: Capsule | null): "needs_input" | "blocked" | null {
  const s = capsule?.status;
  return s === "blocked" || s === "needs_input" ? s : null;
}

export const STATE_RANK: Record<MissionState, number> = {
  "needs-you": 5, unknown: 4, stuck: 3, working: 2, waiting: 1, idle: 0,
};

function worstState(states: MissionState[]): MissionState {
  return states.reduce((worst, s) => (STATE_RANK[s] > STATE_RANK[worst] ? s : worst), "idle" as MissionState);
}

export function headlineFor(gate: ProjectGate | null, states: MissionState[]): MissionState {
  // A gate waits on the owner only once the tech lead has stopped. After `approve-with-changes` the
  // tech lead is still applying the findings: the branch is merge-eligible, but nobody owes an
  // approval yet, so a working pane keeps the card "working" and the merge button off
  // (2026-09-21: "Merge now" shown while the fixes were being applied).
  // Same while it waits on a run it dispatched itself (2026-09-24: a stale gate showed
  // needs-you during a correction build).
  if (gate !== null) {
    if (states.includes("working")) return "working";
    return states.includes("waiting") ? "waiting" : "needs-you";
  }
  if (states.length === 0) return "idle";
  return worstState(states);
}

// A pending question's payload is the raw `question` event payload (Record<string, unknown>,
// unvalidated) — this module has no I/O, so it defensively re-parses it into typed
// MissionQuestion[] rather than trusting the shape (`src/lib/workflow.ts`'s own
// `questionShapes()` does the equivalent validation server-side, for the answer-claiming path).
function parseQuestions(payload: Record<string, unknown>): MissionQuestion[] {
  const raw = payload.questions;
  if (!Array.isArray(raw)) return [];
  const out: MissionQuestion[] = [];
  for (const q of raw) {
    if (!q || typeof q !== "object") continue;
    const r = q as Record<string, unknown>;
    if (typeof r.question !== "string" || !Array.isArray(r.options)) continue;
    const options = r.options
      .filter((o): o is Record<string, unknown> => !!o && typeof o === "object" && typeof (o as Record<string, unknown>).label === "string")
      .map((o) => ({ label: o.label as string, description: typeof o.description === "string" ? o.description : undefined }));
    out.push({
      question: r.question,
      header: typeof r.header === "string" ? r.header : undefined,
      multiSelect: r.multiSelect === true,
      options,
    });
  }
  return out;
}

function toMissionPendingQuestion(pq: PendingQuestion): MissionPendingQuestion {
  return { pane: pq.pane, eventId: pq.eventId, questions: parseQuestions(pq.payload) };
}

// A pane's pending question carries the hub's answerability flag (computed with the answer
// route's own ownership check): `answerable:false` means an earlier conversation in this pane
// asked it, so every surface shows the reason and no answer control.
export function paneQuestion(p: HubPane): MissionPendingQuestion | null {
  if (!p.pendingQuestion) return null;
  const pq = toMissionPendingQuestion(p.pendingQuestion);
  return p.questionAnswerable === false ? { ...pq, answerable: false } : pq;
}

// One MissionPane per HubPane. Null `session`/`role` fall back to the pane id as the DISPLAY label
// and "adhoc" as the neutral role, rather than dropping the pane for a transient gap.
export function toMissionPane(p: HubPane, nowMs: number, pendingQuestion: MissionPendingQuestion | null = paneQuestion(p)): MissionPane {
  return {
    pane: p.pane, tmuxIncarnation: p.tmuxIncarnation, session: p.session ?? p.pane, role: p.role ?? "adhoc",
    state: paneState(p, nowMs), lastEventTs: p.lastEventTs, pendingQuestion,
    subagentCount: p.subagentCount,
    capsuleEventId: p.capsule?.eventId ?? null,
    capsuleStatus: capsuleStatusOf(p.capsule),
    capsuleMinutes: p.capsule?.minutes ?? null,
    capsuleDeclaredAt: p.capsule?.declaredAt ?? null,
    capsuleMergeAsk: p.capsule?.mergeAsk ?? null,
    capsuleMergeBranch: p.capsule?.mergeBranch, capsuleMergeTarget: p.capsule?.mergeTarget,
    capsuleQuestion: p.capsule?.question ?? null,
    capsuleAnswerable: p.capsule?.answerable ?? true,
    runtime: p.runtime, live: p.live, tmuxSession: p.session,
    ...(p.harnessSession !== undefined ? { harnessSession: p.harnessSession } : {}),
  };
}

// M3b: the ONE shared selector/link helper — a card link binds real pane/harness identity, never
// a display session string or the project's stale builder/branch. An unproven harness (undefined)
// disables the action; null is the explicit unidentified-pane seat.
export function paneAccessSelector(project: string, pane: MissionPane): SessionAccessSelector | null {
  if (pane.harnessSession === undefined) return null;
  return { kind: "card", project, harnessSession: pane.harnessSession, pane: pane.pane, incarnation: pane.tmuxIncarnation };
}

// M3b: the ONE presentation view of a native Codex session's PROVEN physical terminal. This is
// not a seat, a transport reclassification or server authority; every tmux quick-answer field
// stays null because a native answer goes through its own queue.
export function physicalSessionPanes(session: MissionSession): MissionPane[] {
  if (session.transport === "tmux") return session.panes;
  if (!session.terminal || session.state === "unknown" || session.preEvent) return [];
  return [{
    pane: session.terminal.pane, tmuxIncarnation: session.terminal.tmuxIncarnation,
    session: session.terminal.session, tmuxSession: session.terminal.session,
    harnessSession: session.threadId, role: "adhoc", runtime: "codex", live: true,
    state: session.state, lastEventTs: session.lastEventTs, subagentCount: session.subagentCount,
    pendingQuestion: null, capsuleEventId: null, capsuleStatus: null,
    capsuleMinutes: null, capsuleDeclaredAt: null, capsuleMergeAsk: null,
    capsuleQuestion: null, capsuleAnswerable: false,
  }];
}

// M3b: the ONE pane a card header may open. The old live tmux sole-pane/unique-lead result always
// wins when it exists; only with no live tmux candidate may one sole proven Codex terminal supply
// it. Anything ambiguous yields no link (the card shows the localized unavailable action instead).
export function cardAccessPane(card: Pick<MissionCard, "sessions">): MissionPane | null {
  const live = liveSessions(card.sessions);
  const panes = live.flatMap((s) => (s.transport === "tmux" ? s.panes : []));
  if (panes.length > 0) {
    if (panes.length === 1) return panes[0];
    const leads = panes.filter((p) => p.role === "lead");
    return leads.length === 1 ? leads[0] : null;
  }
  const codexPanes = live.flatMap((s) => (s.transport === "codex" ? physicalSessionPanes(s) : []));
  return codexPanes.length === 1 ? codexPanes[0] : null;
}

// tmux panes grouped by tmux session name, in pane order. A session-less pane groups by
// `paneKey` (tuple-safe), never the bare pane id, so two incarnations of the same `%1` never
// collapse into one synthetic bucket; the display label stays the bare pane id/session name.
export function groupTmuxPanes(panes: MissionPane[]): MissionSession[] {
  const byKey = new Map<string, MissionPane[]>();
  for (const p of panes) {
    const key = p.tmuxSession ?? paneKey(p.pane, p.tmuxIncarnation);
    const list = byKey.get(key);
    if (list) list.push(p);
    else byKey.set(key, [p]);
  }
  return [...byKey.values()].map((groupPanes) => ({
    transport: "tmux" as const, session: groupPanes[0].session, panes: groupPanes,
  }));
}

export type MissionProjectInput = {
  panes: { source: HubPane; row: MissionPane }[];
  codexSessions: Extract<MissionSession, { transport: "codex" }>[];
};

export function projectMissionCard(
  gate: ProjectGate | null,
  panes: MissionPane[],
  codexSessions: Extract<MissionSession, { transport: "codex" }>[],
): { headline: MissionState; sessions: MissionSession[]; pendingQuestions: MissionPendingQuestion[] } {
  const pendingQuestions = panes.flatMap((p) => (p.live && p.pendingQuestion ? [p.pendingQuestion] : []));
  const states = [
    ...panes.map((p) => p.state),
    // Native "unknown" (source unavailable / not loaded) is a visible warning on the row, never a
    // headline downgrade that hides a genuinely working pane.
    ...codexSessions.flatMap((s) => (s.state === "unknown" ? [] : [s.state])),
  ];
  return {
    headline: headlineFor(gate, states),
    sessions: [...groupTmuxPanes(panes), ...codexSessions],
    pendingQuestions,
  };
}

export function toMissionCodexSession(s: HubCodexSession, nowMs: number): Extract<MissionSession, { transport: "codex" }> {
  return {
    transport: "codex", threadId: s.threadId, state: codexSessionState(s, nowMs), lastEventTs: s.lastEventTs, subagentCount: s.subagentCount,
    capsuleEventId: s.capsule?.eventId ?? null,
    capsuleStatus: capsuleStatusOf(s.capsule), capsuleMinutes: s.capsule?.minutes ?? null, capsuleDeclaredAt: s.capsule?.declaredAt ?? null,
    capsuleMergeAsk: s.capsule?.mergeAsk ?? null, capsuleQuestion: s.capsule?.question ?? null,
    capsuleMergeBranch: s.capsule?.mergeBranch, capsuleMergeTarget: s.capsule?.mergeTarget,
    capsuleAnswerable: s.capsule?.answerable ?? true,
    ...(s.terminal ? { terminal: s.terminal } : {}),
    ...(s.preEvent ? { preEvent: true } : {}),
  };
}
