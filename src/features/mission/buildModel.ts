import type { Envelope } from "@/lib/api";
import type { PrResult, ProjectScan, WorktreeResult } from "@/types/mission";
import type { HubEnvelopeData, HubProject } from "@/types/workflow";
import { hasQuestionText, isMergeAskEligible } from "./actions";
import { boardCards, hiddenBoardCards, seatKey } from "./identity";
import { STATE_RANK, groupTmuxPanes, headlineFor, paneQuestion, toMissionCodexSession } from "./paneState";
import { buildGroup, buildSeatCard, isGrouped, newestPr, retainedCount, sortEpochMs, timelineCapsuleStatus, timelineRunFinishedFields, toMissionActiveRun, toMissionActiveRunSummary, toMissionLastRun, worstCi } from "./seats";
import { liveSessions } from "./types";
import type { InboxRow, Mission, MissionCard, MissionCardPr, MissionModel, MissionPendingQuestion, MissionReadiness, MissionSession, MissionState, MissionTimelineEntry, SourceName } from "./types";

const FRESHNESS_WARNING_THRESHOLD = 20;
const EMPTY_SCAN: ProjectScan = { projects: [], skipped: 0, reposRoot: "" }; // spec §7.3's own pinned empty value
// The join, over whatever IS known. `hub`/`prs` being undefined or failed never prevents a
// MissionModel from being built — every card still exists, with "unknown" headline/PR fields
// where a source hasn't answered yet. Splitting this out from `buildMission` below keeps that
// function itself tiny: compute the model, then compute readiness from the SAME already-built
// cards (Finding 4 needs to see each card's resolved `pr.status` to decide whether `prs` still
// counts as pending).
function buildModel(
  projects: ProjectScan,
  projectsReady: boolean,
  hub: Envelope<HubEnvelopeData> | undefined,
  prs: Envelope<Record<string, PrResult>> | undefined,
  githubEnabled: boolean,
  nowMs: number,
  worktrees?: Envelope<Record<string, WorktreeResult>> | undefined,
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

    const headline: MissionState = hubReady ? headlineFor(project.gate, panes, codexSessions, nowMs) : "unknown";

    const pendingQuestions: MissionPendingQuestion[] = [];
    for (const p of panes) {
      // actionable inbox/question rows come only from a LIVE pane — a dead
      // pane's stale capsule/question stays on its session display row below, never on the inbox.
      if (p.live) {
        const pendingQuestion = paneQuestion(p);
        if (pendingQuestion) pendingQuestions.push(pendingQuestion);
      }
    }
    const sessions: MissionSession[] = [
      ...groupTmuxPanes(panes, nowMs),
      ...codexSessions.map((s) => toMissionCodexSession(s, nowMs)),
    ];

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
    // `prefs`/`settings` must fall back to the documented defaults, never crash the board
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
    const archiveAfterDays = hub && hub.ok ? (hub.data.settings?.archiveAfterDays ?? 14) : 14;
    // The board is for open work: no open session and no run in flight collapses the card, once
    // both session sources answered (a failed source must not empty the board).
    const noOpenWork = hubReady && hubMapTmuxSource === "ok" && hubMapCodexSource !== "failed"
      && liveSessions(sessions).length === 0 && (hp?.activeRuns?.length ?? 0) === 0;
    // Order pinned > archived > hidden > autoHidden > visible — the spec names pinned as the one
    // override; the other three are mutually protective in practice and no acceptance criterion
    // exercises a tie, so this order is a deliberate, documented pick.
    const visibility: MissionCard["visibility"] = prefs.pinned
      ? "visible"
      : project.archived && !(freshnessCount !== null && freshnessCount > 0)
        ? "archived"
        : prefs.hiddenAt !== null && (lastActivityMs === null || lastActivityMs <= Date.parse(prefs.hiddenAt))
          ? "hidden"
          : noOpenWork || lastActivityMs !== null && nowMs - lastActivityMs >= archiveAfterDays * 24 * 60 * 60 * 1000
            ? "autoHidden"
            : "visible";
    const timeline: MissionTimelineEntry[] = hubReady
      ? (hp?.timeline ?? []).map((e) => ({ ts: e.ts, type: e.type, pane: e.pane, role: e.role, capsuleStatus: timelineCapsuleStatus(e), ...timelineRunFinishedFields(e) }))
      : [];

    let pr: MissionCardPr;
    // github off (settings): a terminal "disabled" on every card, never "unknown" — the empty
    // `prs` map is the correct, final, resolved answer, not a still-in-flight poll (buildMission
    // below only keeps "prs" pending on "unknown").
    if (!githubEnabled) pr = { status: "disabled" };
    else if (prs === undefined) pr = { status: "loading" };
    else if (!prs.ok) pr = { status: "error", error: prs.error };
    else {
      const result = prs.data[project.dir];
      // Finding 4 (cold review round 3, closed at the source in round 4): a missing map entry used
      // to be genuinely ambiguous between "no GitHub remote" and "not in this snapshot yet". Task
      // 5's collector now resolves a no-remote project to an EXPLICIT entry ({ok:true, prs:[],
      // truncated:false} — handled by the `else` branch below, same as a real zero-open-PRs
      // remote), so a missing entry can mean only one thing: this project is newer than the prs
      // poll's own 60s-old getProjects() snapshot, and nobody has checked yet (mission/projects
      // polls at 10s, mission/prs at 60s, and the two routes call getProjects() independently).
      // `unknown` is never merge-ready, and buildMission below keeps "prs" pending whenever any
      // card is unknown, so a real merge-ready PR nobody has fetched yet can never be silently
      // reported as "nothing waits on you".
      if (!result) pr = { status: "unknown" };
      else if (!result.ok) pr = { status: "error", error: result.error };
      else pr = { status: "ok", count: result.prs.length, ci: worstCi(result.prs), truncated: result.truncated, newest: newestPr(result.prs) };
    }

    let retainedWorktrees: number | null;
    if (worktrees === undefined || !worktrees.ok) retainedWorktrees = null;
    else {
      const wr = worktrees.data[project.dir];
      retainedWorktrees = wr && wr.ok && wr.count > 0 ? wr.count : null;
    }

    const card: MissionCard = {
      dir: project.dir, ...(project.path ? { path: project.path } : {}),
      name: project.name, stage: project.stage, branch: project.branch,
      builder: project.builder, flag: project.flag, gate: project.gate, legacyGateField: project.legacyGateField,
      now: project.now, residuals: project.residuals, updated: project.updated,
      headline, hubReady, lastEventAgo, freshnessCount, freshnessWarning, sessions, pendingQuestions, timeline, pr,
      activeRun: hubReady ? toMissionActiveRun(hp?.activeRun) : null,
      activeRuns: hubReady ? (hp?.activeRuns ?? []).map(toMissionActiveRunSummary) : [],
      lastRun: hubReady ? toMissionLastRun(hp?.lastRun, locations) : null,
      retainedWorktrees, loopSummary: hubReady ? (hp?.loopSummary ?? null) : null,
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
      const wr = worktrees !== undefined && worktrees.ok ? worktrees.data[project.dir] : undefined;
      card.group = buildGroup(card, hp!, split.seats, split.unlinked, wr && wr.ok ? wr.sessions : undefined, split.unownedLastRun, nowMs, hub?.ok ? hub.data.prefs ?? {} : {}, locations, split.unlinkedOwnershipUnknown === true);
    } else if (split && split.seats.length === 1) {
      // One open seat: the SAME session projection grouped cards use, never status.md's
      // historical builder/branch. Project facts stay accessible through `projectContext`.
      card.key = seatKey(project.dir, split.seats[0]);
      const wr = worktrees !== undefined && worktrees.ok ? worktrees.data[project.dir] : undefined;
      // M1 review F5: the project pin is the project's, never a session pin. The lone session
      // keeps its own hiddenAt; only `pinned` comes from the project so a pinned project is not
      // demoted by the seat-default prefs. The session record and mutation targets stay intact
      // (the header is hide-only; projectContext.prefs keeps the project target).
      const seatPrefs = (hub?.ok ? hub.data.prefs?.[card.key] : undefined) ?? { pinned: false, hiddenAt: null };
      const seat = buildSeatCard(card, hp!, split.seats[0], wr && wr.ok ? wr.sessions : undefined, nowMs, { ...seatPrefs, pinned: prefs.pinned }, locations);
      seat.projectContext = {
        prefs, lastRun: toMissionLastRun(split.unownedLastRun, locations),
        retainedWorktrees: retainedCount(wr && wr.ok ? wr.sessions : undefined, (s) => s === null || s !== split.seats[0].sessionId),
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
  const prTruncatedAny = cards.some((c) => c.pr.status === "ok" && c.pr.truncated);
  const hiddenCount = hiddenBoardCards(cards).length;
  const autoHiddenCount = cards.filter((c) => c.visibility === "autoHidden").length;
  const archiveAfterDaysOut = hub && hub.ok ? (hub.data.settings?.archiveAfterDays ?? 14) : 14;

  return {
    cards,
    uncardedProjectNames,
    historicalTruncated,
    skipped: projects.skipped,
    inbox: inboxRows,
    inboxTotalCount: inboxRows.length,
    inboxPrRemainder,
    prTruncatedAny,
    codexSource: hubMapCodexSource,
    tmuxSource: hubMapTmuxSource,
    archiveAfterDays: archiveAfterDaysOut,
    hiddenCount,
    autoHiddenCount,
    reposRoot: projects.reposRoot,
  };
}

// The ONE page-level join (cold review round 3, Simplification 1 — recurrence ledger R3,
// threshold crossed a third time). `ProjectsColumn` and `InboxStrip` (Task 8/9) both consume this
// same `Mission`: `model` is always a real, usable `MissionModel`; `readiness` is a separate,
// small statement of confidence, never a gate on whether `model` exists.
export function buildMission(
  projects: Envelope<ProjectScan> | undefined,
  hub: Envelope<HubEnvelopeData> | undefined,
  prs: Envelope<Record<string, PrResult>> | undefined,
  nowMs: number,
  worktrees?: Envelope<Record<string, WorktreeResult>> | undefined,
  githubEnabled = true,
): Mission {
  const projectsReady = projects !== undefined && projects.ok;
  const projectsData = projects !== undefined && projects.ok ? projects.data : EMPTY_SCAN;
  const model = buildModel(projectsData, projectsReady, hub, prs, githubEnabled, nowMs, worktrees);

  // Backbone failure only (spec §7.1's table: projects/hub get a page-level warning, prs does
  // not) — checked, and reported in full, before pending, so a failed source never reads as
  // "still loading" (hard rule 3). `prs` is deliberately never pushed here (Finding 5): its
  // failure is scoped to each card's own `pr` field above, never promoted to a page-level
  // failure that would hide gate/question/attention rows that ARE fully known.
  const failed: SourceName[] = [];
  if (projects !== undefined && !projects.ok) failed.push("projects");
  if (hub !== undefined && !hub.ok) failed.push("hub");
  if (failed.length > 0) {
    // Post-merge cold review, Finding 4 (MEDIUM): a failed source used to be reported alone, with
    // no way to tell whether the OTHER backbone source (`projects`) has resolved yet at all. When
    // it hasn't — e.g. hub failed while projects is still in flight — `ProjectsColumn` (Task 9)
    // needs that distinction to keep its skeleton up instead of falling through to a false empty
    // state. `pending` here lists every still-undefined source, same definition as the `loading`
    // branch below, just not yet exclusive of a failure existing alongside it.
    const stillPending: SourceName[] = [];
    if (projects === undefined) stillPending.push("projects");
    if (hub === undefined) stillPending.push("hub");
    if (prs === undefined) stillPending.push("prs");
    return { readiness: { kind: "failed", failed, pending: stillPending }, model };
  }

  const pending: SourceName[] = [];
  if (projects === undefined) pending.push("projects");
  if (hub === undefined) pending.push("hub");
  if (prs === undefined) pending.push("prs");
  // Finding 4: `prs` can be {ok:true} yet still incomplete for the CURRENT project set — a
  // project newer than its snapshot has no map entry and reads as "unknown" on the card (above),
  // not a confident "no remote". Treat that the same as `prs` still being in flight, so readiness
  // can never call itself ready while a real PR might be sitting there unfetched.
  if (prs !== undefined && prs.ok && !pending.includes("prs") && model.cards.some((c) => c.pr.status === "unknown")) {
    pending.push("prs");
  }
  if (pending.length > 0) return { readiness: { kind: "loading", pending }, model };

  // Cold review round 4, Finding 2 (R3's fifth occurrence of this recurrence class): a failed
  // `prs` envelope is neither `failed` (Finding 5 — a PR outage is not a backbone failure) nor
  // `pending` (it already resolved, just not successfully) — left uncounted here, it fell all the
  // way through to `{kind:"ready"}` while GitHub was down, and an empty inbox then rendered the
  // confident "NOTHING WAITS ON YOU" title. `degraded` names that state instead of stretching
  // `ready` to cover it: known gate/question/attention rows still render (InboxStrip, Task 8) —
  // a PR outage must never hide rows that are fully known — but the confident empty title is
  // reachable only from `ready`.
  //
  // Post-merge cold review, Finding 1 (HIGH): the envelope itself can resolve `{ok:true}` while
  // one project's OWN `PrResult` is `{ok:false}` (each project's PR fetch is independent —
  // `github.ts`'s `getPrsForProjects` returns a per-project `PrResult`, not one outcome for the
  // whole poll). That per-card failure already renders as `pr.status === "error"` on the one card
  // (above), but until now nothing promoted it to `degraded` — a per-project GitHub failure with
  // an otherwise-empty inbox reached the same confident `titleEmpty` this whole branch exists to
  // prevent for a whole-envelope failure. Treated the same way: `prs.ok` alone is not enough to
  // rule out `degraded` — a card-level error counts too. No page-level warning is added for this
  // case (the per-card error is already visible on that one card); this only ever narrows
  // `readiness` away from a confident `ready`.
  const degraded: SourceName[] = [];
  if (prs !== undefined && !prs.ok) degraded.push("prs");
  else if (prs !== undefined && prs.ok && model.cards.some((c) => c.pr.status === "error")) degraded.push("prs");
  if (degraded.length > 0) return { readiness: { kind: "degraded", degraded }, model };

  return { readiness: { kind: "ready" }, model };
}
