import { CONTRACT_STATUSES, STAGES, paneKey } from "@/lib/workflow";
import type { ContractStatus, Role, Stage } from "@/lib/workflow";
import type { CiState, Pr } from "@/types/mission";
import type { HubActiveRun, HubActiveRunSummary, HubLastRun, HubPane, HubProject, HubScopedActivity, HubSessionSeat, HubSessionSplit, HubTimelineEvent, PaneRuntime } from "@/types/workflow";
import { seatKey, sessionStatusOf, unlinkedKey } from "./identity";
import { groupTmuxPanes, headlineFor, paneQuestion, toMissionCodexSession } from "./paneState";
import type { LastRunLabelKey, LastRunTone, MissionActiveRun, MissionActiveRunSummary, MissionCard, MissionGroup, MissionLastRun, MissionSession, MissionState, MissionTimelineEntry, MissionSessionStatus } from "./types";

function scopedTimeline(activity: HubScopedActivity): MissionTimelineEntry[] {
  return activity.timeline.map((e) => ({ ts: e.ts, type: e.type, pane: e.pane, role: e.role, capsuleStatus: timelineCapsuleStatus(e), ...timelineRunFinishedFields(e) }));
}

// ---- Session cards (spec §5, §6, §7) --------------------------------------------------------

// A pane's capsule/question stays on a session card only when the row behind it was recorded by
// that same session (or recorded none — the pane is then the only link there is). One left on
// the pane by a previous occupant is not this session's: it is dropped from the card (the inbox,
// which is project-based, still lists it).
function paneForSeat(p: HubPane, sessionId: string | null): HubPane {
  const foreign = (recorded: string | null | undefined) => recorded != null && recorded !== sessionId;
  return {
    ...p,
    capsule: foreign(p.capsuleSession) ? null : p.capsule,
    pendingQuestion: foreign(p.questionSession) ? null : p.pendingQuestion,
  };
}

// Worktrees retained by an open session's runs, or by nobody. null when the session list is
// absent; a count of 0 is not a footer.
export function retainedCount(sessions: { session: string | null; count: number }[] | undefined, match: (session: string | null) => boolean): number | null {
  if (!sessions) return null;
  const n = sessions.filter((r) => match(r.session)).reduce((sum, r) => sum + r.count, 0);
  return n > 0 ? n : null;
}

export function isGrouped(split: HubSessionSplit | undefined): boolean {
  return split !== undefined && (split.seats.length >= 2 || split.unlinked.activeRuns.length >= 1);
}

export function buildSeatCard(
  project: MissionCard, hp: HubProject, seat: HubSessionSeat,
  worktreeSessions: { session: string | null; count: number }[] | undefined, nowMs: number,
  prefs: MissionCard["prefs"] = { pinned: false, hiddenAt: null },
  locations: ReadonlyMap<string, string> = new Map(),
): MissionCard {
  const seatPaneKeys = new Set(seat.panes.map((r) => paneKey(r.pane, r.tmuxIncarnation)));
  const panes = hp.panes.filter((p) => seatPaneKeys.has(paneKey(p.pane, p.tmuxIncarnation))).map((p) => paneForSeat(p, seat.sessionId));
  const codex = seat.transport === "codex" ? hp.codexSessions.filter((c) => c.threadId === seat.sessionId) : [];
  const activity = seat.activity;
  // The session's own state — the project gate is the project's, not this session's. A session
  // whose agent is idle while one of its own runs is in flight is waiting on that run.
  const own = headlineFor(null, panes, codex, nowMs);
  const headline: MissionState = own === "idle" && activity.activeRuns.length > 0 ? "waiting" : own;
  const status = sessionStatusOf(activity.status);
  const runtime: PaneRuntime = seat.transport === "codex" ? "codex" : (panes.find((p) => p.runtime !== "unknown")?.runtime ?? "unknown");
  return {
    ...project,
    key: seatKey(project.dir, seat),
    prefs,
    visibility: project.visibility === "visible" && prefs.hiddenAt !== null && (activity.newestEventTs === null || Date.parse(activity.newestEventTs) <= Date.parse(prefs.hiddenAt)) ? "hidden" : project.visibility,
    scope: {
      kind: "session", sessionId: seat.sessionId, transport: seat.transport, runtime, name: seat.name,
      tmuxSessions: [...new Set(panes.flatMap((p) => (p.session ? [p.session] : [])))],
      panes: panes.map((p) => p.pane),
    },
    sessionStatus: status,
    group: undefined,
    gate: null, legacyGateField: false, builder: "", now: "", residuals: [], loopSummary: null,
    branch: status?.branch ?? "", stage: status?.stage ?? project.stage,
    headline,
    sessions: [...groupTmuxPanes(panes, nowMs), ...codex.map((c) => toMissionCodexSession(c, nowMs))],
    pendingQuestions: panes.flatMap((p) => (p.live && p.pendingQuestion ? [paneQuestion(p)!] : [])),
    lastEventAgo: activity.newestEventTs,
    timeline: scopedTimeline(activity),
    activeRun: toMissionActiveRun(activity.activeRun),
    activeRuns: activity.activeRuns.map(toMissionActiveRunSummary),
    lastRun: toMissionLastRun(activity.lastRun, locations),
    heartbeat: activity.heartbeat,
    lastAction: activity.lastAction,
    retainedWorktrees: retainedCount(worktreeSessions, (s) => s !== null && s === seat.sessionId),
  };
}

export function buildUnlinkedCard(project: MissionCard, unlinked: HubScopedActivity, locations: ReadonlyMap<string, string>, ownershipUnknown = false): MissionCard {
  return {
    ...project,
    key: unlinkedKey(project.dir),
    scope: { kind: "unlinked" },
    // Headless runs with nobody driving them: a run in flight IS the work.
    headline: "working",
    sessions: [], pendingQuestions: [],
    gate: null, legacyGateField: false,
    lastEventAgo: unlinked.newestEventTs,
    timeline: scopedTimeline(unlinked),
    activeRun: toMissionActiveRun(unlinked.activeRun),
    activeRuns: unlinked.activeRuns.map(toMissionActiveRunSummary),
    lastRun: toMissionLastRun(unlinked.lastRun, locations),
    heartbeat: unlinked.heartbeat,
    lastAction: unlinked.lastAction,
    retainedWorktrees: null,
    ...(ownershipUnknown ? { ownershipUnknown: true } : {}),
  };
}

export function buildGroup(
  project: MissionCard, hp: HubProject, seats: HubSessionSeat[], unlinked: HubScopedActivity,
  worktreeSessions: { session: string | null; count: number }[] | undefined, unownedLastRun: HubLastRun | null, nowMs: number,
  prefs: Record<string, MissionCard["prefs"]>, locations: ReadonlyMap<string, string>, ownershipUnknown = false,
): MissionGroup {
  const openIds = new Set(seats.flatMap((seat) => (seat.sessionId !== null ? [seat.sessionId] : [])));
  const cards = seats.map((seat) => buildSeatCard(project, hp, seat, worktreeSessions, nowMs, prefs[seatKey(project.dir, seat)], locations));
  if (unlinked.activeRuns.length >= 1) cards.push(buildUnlinkedCard(project, unlinked, locations, ownershipUnknown));
  const retainedWorktrees = retainedCount(worktreeSessions, (s) => s === null || !openIds.has(s));
  const lastRun = toMissionLastRun(unownedLastRun, locations);
  return {
    cards,
    footer: retainedWorktrees !== null || lastRun !== null ? { retainedWorktrees, unownedLastRun: lastRun } : null,
  };
}

// Shared by toMissionActiveRun (the single newest-run summary) and toMissionActiveRunSummary
// (one line per in-flight run) — the same kind -> stage/description/targetKind projection either
// way, so the two can never drift.
function stageForKind(kind: HubActiveRun["kind"]): { stage: MissionActiveRun["stage"]; descriptionKey: MissionActiveRun["descriptionKey"]; targetKind: MissionActiveRun["targetKind"] } {
  switch (kind) {
    case "build":
      return { stage: "build", descriptionKey: "building", targetKind: "branch" };
    case "spec":
      return { stage: "review", descriptionKey: "reviewSpec", targetKind: "document" };
    case "plan":
      return { stage: "review", descriptionKey: "reviewPlan", targetKind: "document" };
    case "diff":
      return { stage: "review", descriptionKey: "reviewDiff", targetKind: "branch" };
    default:
      return { stage: null, descriptionKey: "generic", targetKind: null };
  }
}

export function toMissionActiveRun(run: HubActiveRun | null | undefined): MissionActiveRun | null {
  if (!run) return null;
  return { ...run, ...stageForKind(run.kind) };
}

export function toMissionActiveRunSummary(run: HubActiveRunSummary): MissionActiveRunSummary {
  return { ...run, ...stageForKind(run.kind) };
}

// The rendering table (spec §12.4): (role, contractStatus, outcome, stage) -> labelKey/tone.
// Order matters and is fixed: `stage: worker` always wins first (an interrupted worker close
// has no useful cause, regardless of role or a stale outcome value); `cancelled` next (its
// own literal, never a report-derived label); a genuinely legacy row (no stage AND no
// outcome at all -- §Backward compatibility, predates this spec) gets the *same* literal
// label its role would otherwise use for "no verdict"/"no result", but at `warning` tone
// instead of `danger` -- the two are the same TEXT with a different confidence color, so
// `reviewNoVerdict` is intentionally reused for both the legacy case and the "we know it's
// missing/invalid" case below, distinguished only by `tone`.
function classifyLastRun(role: Role, contractStatus: ContractStatus, outcome: string | null, stage: Stage | null): { labelKey: LastRunLabelKey; tone: LastRunTone } {
  if (stage === "worker") {
    return role === "reviewer" ? { labelKey: "reviewInterrupted", tone: "warning" } : { labelKey: "buildInterrupted", tone: "warning" };
  }
  if (contractStatus === "cancelled") {
    return role === "reviewer" ? { labelKey: "reviewCancelled", tone: "warning" } : { labelKey: "buildCancelled", tone: "warning" };
  }
  if (stage === null && outcome === null) {
    return role === "reviewer" ? { labelKey: "reviewNoVerdict", tone: "warning" } : { labelKey: "buildNoResult", tone: "warning" };
  }
  if (role === "reviewer") {
    if (outcome === "approve") return { labelKey: "reviewOk", tone: "success" };
    if (outcome === "approve-with-changes") return { labelKey: "reviewChanges", tone: "success" };
    if (outcome === "reject") return { labelKey: "reviewRejected", tone: "danger" };
    return { labelKey: "reviewNoVerdict", tone: "danger" }; // missing/invalid, or interrupted row 1a
  }
  if (outcome === "success") return { labelKey: "buildOk", tone: "success" };
  if (outcome === "blocked") return { labelKey: "buildBlocked", tone: "danger" };
  return { labelKey: "buildFailed", tone: "danger" }; // failure, any stage, incl. interrupted row 1a
}

export function toMissionLastRun(run: HubLastRun | null | undefined, locations: ReadonlyMap<string, string>): MissionLastRun | null {
  if (!run) return null;
  const { labelKey, tone } = classifyLastRun(run.role, run.contractStatus, run.outcome, run.stage);
  const destinationPath = run.destinationProject !== undefined ? locations.get(run.destinationProject) ?? null : undefined;
  // A foreign result whose destination was not discovered/unambiguous gets no guessed artifact
  // link (never the parent's root); the result itself stays visible.
  const suppressArtifacts = destinationPath === null;
  return {
    runId: run.runId, role: run.role, kind: run.kind, contractStatus: run.contractStatus, stage: run.stage,
    diagnostic: run.diagnostic, finishedAt: run.finishedAt, headSha: run.headSha, labelKey, tone,
    findings: run.findings, target: run.target, verifyCommand: run.verifyCommand, buildCommand: run.buildCommand,
    runtimeModel: run.runtimeModel, profileName: run.profileName,
    reportRel: suppressArtifacts ? null : run.reportRel, targetRel: suppressArtifacts ? null : run.targetRel,
    ...(run.destinationProject !== undefined ? { destinationProject: run.destinationProject } : {}),
    ...(run.ownershipUnknown ? { ownershipUnknown: true } : {}),
    ...(destinationPath !== null && destinationPath !== undefined ? { destinationPath } : {}),
  };
}

// capsuleStatus renders only for turn-stopped rows — every other timeline entry shows type/pane
// alone (§7.4's mockup).
export function timelineCapsuleStatus(e: HubTimelineEvent): string | null {
  if (e.type !== "turn-stopped" || !e.payload || typeof e.payload !== "object") return null;
  const status = (e.payload as Record<string, unknown>).capsule_status;
  return typeof status === "string" ? status : null;
}

// outcome/contractStatus/stage/diagnostic render only for run-finished timeline rows (the
// same conditional pattern timelineCapsuleStatus already uses for turn-stopped) -- raw,
// untranslated values, matching how e.type/capsuleStatus already render as raw enum strings
// on this same list (ProjectCard.tsx's timeline <li>).
export function timelineRunFinishedFields(e: HubTimelineEvent): Pick<MissionTimelineEntry, "outcome" | "contractStatus" | "stage" | "diagnostic"> {
  if (e.type !== "run-finished" || !e.payload || typeof e.payload !== "object") {
    return { outcome: null, contractStatus: null, stage: null, diagnostic: null };
  }
  const p = e.payload as Record<string, unknown>;
  const contractStatus = typeof p.contract_status === "string" && (CONTRACT_STATUSES as readonly string[]).includes(p.contract_status)
    ? p.contract_status as ContractStatus : null;
  // Reviewer verdict counts only on an ok report (spec §7).
  const outcome = e.role === "reviewer"
    ? (contractStatus === "ok" && typeof p.verdict === "string" ? p.verdict : null)
    : (typeof p.result === "string" ? p.result : null);
  const stage = typeof p.stage === "string" && (STAGES as readonly string[]).includes(p.stage)
    ? p.stage as Stage : null;
  const diagnostic = typeof p.diagnostic === "string" ? p.diagnostic : null;
  return { outcome, contractStatus, stage, diagnostic };
}

// §5: "no CI" (`ciState: "none"`) only when NO pr in the set has any check; otherwise the worst
// among the ones that do (failing beats pending beats green) — mirrors
// src/server/collectors/github.ts's summarizePrState() exactly (duplicated for the same reason
// isPastStuckDeadline is: no value import from src/server/ into this file).
export function worstCi(prs: Pr[]): CiState {
  let sawPending = false;
  let sawGreen = false;
  for (const pr of prs) {
    if (pr.ciState === "failing") return "failing";
    if (pr.ciState === "pending") sawPending = true;
    else if (pr.ciState === "green") sawGreen = true;
  }
  if (sawPending) return "pending";
  if (sawGreen) return "green";
  return "none";
}

// Finding 6 (branch review): hub event timestamps are UTC `...Z` while `status.md`'s `updated`
// can carry an offset like `...-03:00` — comparing the raw strings lexicographically (the
// previous `localeCompare`) sorted `10` before `12` regardless of timezone, misordering e.g.
// `2026-08-27T12:00:00.000Z` (13:00 local) before `2026-08-27T10:00:00-03:00` (13:00 UTC, same
// instant) vs an actually-later one. Parsed epoch ms compares real instants; an invalid/missing
// timestamp sorts to +Infinity (last, not first) so it never masquerades as "oldest".
export function sortEpochMs(c: MissionCard): number {
  const ms = Date.parse(c.lastEventAgo ?? c.updated ?? "");
  return Number.isNaN(ms) ? Infinity : ms;
}

// Item 12 (round 3): the footer's single "most relevant" PR — newest updatedAt wins, ties
// broken by the higher number; if NO pr in the list has a finite updatedAt, the highest
// number wins instead (never null unless the list itself is empty).
export function newestPr(prs: Pr[]): { number: number; ci: CiState; author: string; reviewDecision: string; isDraft: boolean; mergeStateStatus: string } | null {
  if (prs.length === 0) return null;
  const withDates = prs.filter((pr) => Number.isFinite(Date.parse(pr.updatedAt)));
  const pool = withDates.length > 0 ? withDates : prs;
  const byDate = withDates.length > 0;
  const best = pool.reduce((a, b) => {
    if (byDate) {
      const da = Date.parse(a.updatedAt), db = Date.parse(b.updatedAt);
      if (da !== db) return da > db ? a : b;
    }
    return a.number > b.number ? a : b;
  });
  return {
    number: best.number, ci: best.ciState, author: best.author, reviewDecision: best.reviewDecision,
    isDraft: best.isDraft, mergeStateStatus: best.mergeStateStatus,
  };
}
