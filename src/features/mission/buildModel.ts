import type { Envelope } from "@/lib/api";
import type { PrResult, ProjectScan, WorktreeResult } from "@/types/mission";
import type { HubEnvelopeData, HubProject } from "@/types/workflow";
import { hasQuestionText, isMergeAskEligible } from "./actions";
import { boardCards, hiddenBoardCards, seatKey } from "./identity";
import { STATE_RANK, projectMissionCard, toMissionCodexSession, toMissionPane } from "./paneState";
import type { MissionProjectInput } from "./paneState";
import { buildGroup, buildSeatCard, isGrouped, sortEpochMs, timelineCapsuleStatus, timelineRunFinishedFields, toMissionActiveRun, toMissionActiveRunSummary, toMissionLastRun } from "./seats";
import { withMissionOverlays } from "./overlays";
import { liveSessions } from "./types";
import type { InboxRow, Mission, MissionCard, MissionModel, MissionReadiness, MissionState, MissionTimelineEntry, SourceName } from "./types";

const FRESHNESS_WARNING_THRESHOLD = 20;
const EMPTY_SCAN: ProjectScan = { projects: [], skipped: 0, reposRoot: "" }; // spec §7.3's own pinned empty value
// The base join, over whatever IS known. `hub` being undefined or failed never prevents a
// MissionModel from being built — every card still exists, with "unknown" headline fields where
// the hub hasn't answered yet. Optional PR/worktree metadata is layered on later by the overlay.
// Readiness comes from the two required sources only.
function buildBaseModel(
  projects: ProjectScan,
  projectsReady: boolean,
  hub: Envelope<HubEnvelopeData> | undefined,
  nowMs: number,
): MissionModel {
  const hubReady = hub !== undefined && hub.ok === true;
  const hubMap: Record<string, HubProject> = hub && hub.ok ? hub.data.byProject : {};
  const historicalTruncated = hub && hub.ok ? hub.data.historicalTruncated : false;
  // Still loading (hub undefined) is not a failure: no "unavailable" warning flashes before the first fetch lands.
  const hubMapCodexSource: "ok" | "failed" | "truncated" | "absent" = hub === undefined ? "ok" : hub.ok ? hub.data.codexSource : "failed";
  const hubMapTmuxSource: "ok" | "failed" = hub === undefined ? "ok" : hub.ok ? hub.data.tmuxSource : "failed";
  const cardedDirs = new Set(projects.projects.map((p) => p.dir));
  // Each project's repos-root-relative base for artifact links. A dir discovered more than once is
  // ambiguous, so a foreign result targeting it gets no guessed link.
  const locationCounts = new Map<string, number>();
  for (const p of projects.projects) locationCounts.set(p.dir, (locationCounts.get(p.dir) ?? 0) + 1);
  const locations = new Map<string, string>();
  for (const p of projects.projects) if (locationCounts.get(p.dir) === 1) locations.set(p.dir, p.path ?? p.dir);

  // Finding 3 (cold review round 3) established that a blocked/needs_input capsule alone used to
  // need its own row. M2's genuine-attention rule supersedes that: a status is not a request. Rows
  // are derived AFTER the board is built (below), from visible board cards only, so each row's
  // exact event has a real answerable target.

  const cards: MissionCard[] = projects.projects.map((project) => {
    const hp = hubMap[project.dir];
    const panes = hp?.panes ?? [];
    const codexSessions = hp?.codexSessions ?? [];
    const paneInputs = panes.map((source) => ({ source, row: toMissionPane(source, nowMs) }));
    const codexRows = codexSessions.map((s) => toMissionCodexSession(s, nowMs));
    const input: MissionProjectInput = { panes: paneInputs, codexSessions: codexRows };
    const projection = projectMissionCard(project.gate, paneInputs.map(({ row }) => row), codexRows);

    const headline: MissionState = hubReady ? projection.headline : "unknown";
    const { sessions, pendingQuestions } = projection;

    // freshnessCount/newestEventTs are already computed server-side (Task 4), already exclude
    // emitter='jaxos', and are NOT capped the way `timeline` is — reading them directly here
    // (instead of re-deriving from a 20-row-capped event list) is what keeps the freshness badge
    // correct past 20 events.
    const freshnessCount = hubReady ? (hp?.freshnessCount ?? 0) : null;
    const freshnessWarning = freshnessCount !== null && freshnessCount >= FRESHNESS_WARNING_THRESHOLD;
    const lastEventAgo = hubReady ? (hp?.newestEventTs ?? null) : null;
    const heartbeat = hubReady ? (hp?.heartbeat ?? new Array(60).fill(0)) : new Array(60).fill(0);
    const lastAction = hubReady ? (hp?.lastAction ?? null) : null;
    // Optional-chained: the envelope is external input — a pre-Part-1/malformed payload missing
    // `prefs` must fall back to the documented defaults, never crash the board
    // (AGENTS.md hard rule 3; an out-of-whitelist Topbar test fixture still carries the old shape).
    const prefs = hub && hub.ok ? (hub.data.prefs?.[project.dir] ?? { pinned: false, hiddenAt: null }) : { pinned: false, hiddenAt: null };
    // Filtering rule: lastActivity counts AGENT activity only. hp.newestEventTs already excludes
    // emitter='jaxos' (computed upstream, Part 1, workflows.ts:1387-1421, SQL `... AND emitter !=
    // 'jaxos'`) — every synthetic jaxos-only event kind (e.g. question-answered, EVENT_MATRIX-
    // restricted to emitters: ["jaxos"]) is excluded there, not here. This block treats
    // hp.newestEventTs as an opaque, already-filtered scalar and must never re-derive a max
    // timestamp by scanning hp.timeline (which filters nothing, workflows.ts:728, and so still
    // carries jaxos-emitted rows for display).
    const lastActivityCandidates = [hp?.newestEventTs, project.updated, project.statusMtime]
      .map((v) => (v ? Date.parse(v) : NaN)).filter((n) => Number.isFinite(n));
    const lastActivityMs = lastActivityCandidates.length > 0 ? Math.max(...lastActivityCandidates) : null;
    // Empty by default: show a project only when it has a tracked live tmux pane, a live Codex
    // thread with a proven tmux terminal binding, an active jaxflow run, or an explicit pin.
    const hasOpenTmux = liveSessions(sessions).some(
      (s) => s.transport === "tmux" || Boolean(s.terminal),
    );
    const hasSeatActiveRun = (hp?.split?.seats ?? []).some(
      (seat) => seat.activity.activeRun !== null || seat.activity.activeRuns.length > 0,
    );
    const hasActiveRun = (hp?.activeRuns?.length ?? 0) > 0 || hasSeatActiveRun;
    const shouldShow = hubReady && (hasOpenTmux || hasActiveRun);
    // Order pinned > archived > hidden > shouldShow > autoHidden.
    const visibility: MissionCard["visibility"] = prefs.pinned
      ? "visible"
      : project.archived && !(freshnessCount !== null && freshnessCount > 0)
        ? "archived"
        : prefs.hiddenAt !== null && (lastActivityMs === null || lastActivityMs <= Date.parse(prefs.hiddenAt))
          ? "hidden"
          : shouldShow
            ? "visible"
            : "autoHidden";
    const timeline: MissionTimelineEntry[] = hubReady
      ? (hp?.timeline ?? []).map((e) => ({ ts: e.ts, type: e.type, pane: e.pane, role: e.role, capsuleStatus: timelineCapsuleStatus(e), ...timelineRunFinishedFields(e) }))
      : [];

    const card: MissionCard = {
      dir: project.dir, ...(project.path ? { path: project.path } : {}),
      name: project.name, stage: project.stage, branch: project.branch,
      builder: project.builder, flag: project.flag, gate: project.gate, legacyGateField: project.legacyGateField,
      now: project.now, residuals: project.residuals, updated: project.updated,
      headline, hubReady, lastEventAgo, freshnessCount, freshnessWarning, sessions, pendingQuestions, timeline,
      pr: { status: "loading" },
      activeRun: hubReady ? toMissionActiveRun(hp?.activeRun) : null,
      activeRuns: hubReady ? (hp?.activeRuns ?? []).map(toMissionActiveRunSummary) : [],
      lastRun: hubReady ? toMissionLastRun(hp?.lastRun, locations) : null,
      retainedWorktrees: null, loopSummary: hubReady ? (hp?.loopSummary ?? null) : null,
      codexSource: hubMapCodexSource,
      codexUntracked: hubReady ? (hp?.codexUntracked ?? false) : false,
      heartbeat, lastAction, prefs, visibility,
    };
    // Session cards (spec §5): two or more open seats always group; one seat groups only with
    // unlinked work in flight; zero seats group only while an unlinked run is still running.
    // Otherwise the project card above is the board card — keyed by its one seat when it has
    // exactly one, so 1→2→1 keeps the expansion state.
    const split = hubReady ? hp?.split : undefined;
    if (split && isGrouped(split)) {
      card.group = buildGroup(card, input, split.seats, split.unlinked, split.unownedLastRun, nowMs, hub?.ok ? hub.data.prefs ?? {} : {}, locations, split.unlinkedOwnershipUnknown === true);
    } else if (split && split.seats.length === 1) {
      // One open seat: the SAME session projection grouped cards use, never status.md's
      // historical builder/branch. Project facts stay accessible through `projectContext`.
      card.key = seatKey(project.dir, split.seats[0]);
      // M1 review F5: the project pin is the project's, never a session pin. The lone session
      // keeps its own hiddenAt; only `pinned` comes from the project so a pinned project is not
      // demoted by the seat-default prefs. The session record and mutation targets stay intact
      // (the header is hide-only; projectContext.prefs keeps the project target).
      const seatPrefs = (hub?.ok ? hub.data.prefs?.[card.key] : undefined) ?? { pinned: false, hiddenAt: null };
      const seat = buildSeatCard(card, input, split.seats[0], nowMs, { ...seatPrefs, pinned: prefs.pinned }, locations);
      seat.projectContext = {
        prefs, lastRun: toMissionLastRun(split.unownedLastRun, locations),
        retainedWorktrees: null,
        ...(card.visibility === "hidden" ? { hidden: true } : {}),
      };
      return seat;
    }
    return card;
  });

  // A grouped project ranks by its most urgent board card, never by its own (status.md) headline.
  const sortRank = (c: MissionCard) => (c.group ? Math.max(...c.group.cards.map((x) => STATE_RANK[x.headline])) : STATE_RANK[c.headline]);
  cards.sort((a, b) => {
    const rankDiff = sortRank(b) - sortRank(a);
    if (rankDiff !== 0) return rankDiff;
    const tsDiff = sortEpochMs(a) - sortEpochMs(b); // ascending = oldest first
    if (tsDiff !== 0) return tsDiff;
    return a.dir.localeCompare(b.dir);
  });

  // Post-merge cold review, Finding 3 (MEDIUM): `cardedDirs` is built from `projects.projects`,
  // which is `EMPTY_SCAN` (empty array) whenever the raw `projects` envelope hasn't resolved
  // `{ok:true}` yet — pending and a real "no projects" scan are indistinguishable at this point.
  // Gating on `hubReady` alone therefore listed every hub project as "not on this board" while
  // `projects` was still loading or had failed, next to the column's own skeleton or source
  // warning. Gated on `projectsReady` too so the remainder is only ever computed once there is a
  // real card set to compare against.
  const uncardedProjectNames =
    projectsReady && hubReady ? Object.keys(hubMap).filter((dir) => !cardedDirs.has(dir)).sort() : [];

  // M2 strict attention: a Waiting-for-You row needs a visible board target holding that exact
  // event plus an actual unresolved question or explicit approval — never a status.md gate, a bare
  // capsule status, an unanswerable request or an event no card hosts. The status classifier and
  // every card/bucket count stay unchanged; only this request dataset is narrowed. Count, preview
  // and expanded list all read this same array.
  const visibleBoardCards = boardCards(cards).filter((c) => c.visibility === "visible");
  const questionRows: InboxRow[] = visibleBoardCards.flatMap((c) =>
    c.pendingQuestions.flatMap((q): InboxRow[] => {
      if (q.answerable === false || !hasQuestionText({ pendingQuestions: [q] })) return [];
      return [{ kind: "question", dir: c.dir, name: c.name, pane: q.pane, eventId: q.eventId, question: q.questions[0].question }];
    }),
  );
  // A capsule's freeform question or eligible merge ask is a real request only when the pane or
  // native session holds an event and the answer route can still deliver to it.
  const capsuleRequest = (s: {
    capsuleStatus: "needs_input" | "blocked" | null; capsuleEventId: number | null;
    capsuleQuestion?: string | null; capsuleMergeAsk?: number | null; capsuleMergeBranch?: string;
    capsuleAnswerable?: boolean;
  }): boolean =>
    s.capsuleStatus !== null && s.capsuleEventId !== null && s.capsuleAnswerable !== false
    && ((typeof s.capsuleQuestion === "string" && s.capsuleQuestion.trim().length > 0)
      || isMergeAskEligible(s.capsuleMergeAsk ?? null, s.capsuleMergeBranch));
  const attentionRows: InboxRow[] = visibleBoardCards.flatMap((c) => c.sessions.flatMap((s): InboxRow[] => {
    if (s.transport === "tmux") {
      return s.panes.flatMap((p): InboxRow[] => {
        if (!p.live || (p.pendingQuestion && hasQuestionText({ pendingQuestions: [p.pendingQuestion] }))) return [];
        if (!capsuleRequest(p)) return [];
        return [{ kind: "attention", dir: c.dir, name: c.name, status: p.capsuleStatus!, transport: "tmux", pane: p.pane, tmuxIncarnation: p.tmuxIncarnation, capsuleEventId: p.capsuleEventId }];
      });
    }
    if (s.state !== "needs-you" || !capsuleRequest(s)) return [];
    return [{ kind: "attention", dir: c.dir, name: c.name, status: "needs_input", transport: "codex", threadId: s.threadId, capsuleEventId: s.capsuleEventId }];
  }));
  const inboxRows: InboxRow[] = [...questionRows, ...attentionRows];

  // M2 strict attention: ordinary PRs (even green/no-CI "merge-ready" ones) are informational
  // Activity, never a Waiting for You request.
  const inboxPrRemainder = 0;
  const hiddenCount = hiddenBoardCards(cards).length;
  const autoHiddenCount = cards.filter((c) => c.visibility === "autoHidden").length;

  return {
    cards,
    uncardedProjectNames,
    historicalTruncated,
    skipped: projects.skipped,
    inbox: inboxRows,
    inboxTotalCount: inboxRows.length,
    inboxPrRemainder,
    prTruncatedAny: false,
    codexSource: hubMapCodexSource,
    tmuxSource: hubMapTmuxSource,
    hiddenCount,
    autoHiddenCount,
    reposRoot: projects.reposRoot,
  };
}

// The one pure required-source readiness rule: only `projects` and `hub` gate the board, counts
// and inbox. PRs and worktrees are optional metadata handled by the overlay and never affect it.
export function requiredMissionReadiness(
  projects: { ok: boolean } | undefined,
  hub: { ok: boolean } | undefined,
): MissionReadiness {
  const failed: SourceName[] = [];
  const pending: SourceName[] = [];
  for (const [name, source] of [["projects", projects], ["hub", hub]] as const) {
    if (source === undefined) pending.push(name);
    else if (!source.ok) failed.push(name);
  }
  if (failed.length > 0) return { kind: "failed", failed, pending };
  if (pending.length > 0) return { kind: "loading", pending };
  return { kind: "ready" };
}

export function buildMissionBase(
  projects: Envelope<ProjectScan> | undefined,
  hub: Envelope<HubEnvelopeData> | undefined,
  nowMs: number,
): Mission {
  const projectsReady = projects !== undefined && projects.ok;
  const projectsData = projects !== undefined && projects.ok ? projects.data : EMPTY_SCAN;
  const model = buildBaseModel(projectsData, projectsReady, hub, nowMs);
  return { readiness: requiredMissionReadiness(projects, hub), model };
}

// The ONE page-level join. `ProjectsColumn` and `InboxStrip` both consume this same `Mission`:
// `model` is always a real, usable `MissionModel`; `readiness` is a separate, small statement of
// confidence about the required sources, never a gate on whether `model` exists. Optional PR and
// worktree metadata are layered on top by `withMissionOverlays`.
export function buildMission(
  projects: Envelope<ProjectScan> | undefined,
  hub: Envelope<HubEnvelopeData> | undefined,
  prs: Envelope<Record<string, PrResult>> | undefined,
  nowMs: number,
  worktrees?: Envelope<Record<string, WorktreeResult>> | undefined,
  githubEnabled = true,
): Mission {
  return withMissionOverlays(buildMissionBase(projects, hub, nowMs), prs, worktrees, githubEnabled);
}
