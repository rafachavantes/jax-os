import type { CiState, CodexTerminal, ProjectGate, ProjectStage } from "@/types/mission";
import type { HubActiveRun, HubActiveRunSummary, HubLastRun, LoopSummary, PaneRuntime } from "@/types/workflow";
import type { ContractStatus, Role, Stage } from "@/lib/workflow";

export type MissionState = "unknown" | "needs-you" | "stuck" | "working" | "waiting" | "idle";

export type MissionQuestion = {
  question: string;
  header?: string;
  multiSelect: boolean;
  options: { label: string; description?: string }[];
};

export type MissionPendingQuestion = { pane: string; eventId: number; questions: MissionQuestion[]; answerable?: false };

export type MissionPane = {
  pane: string;
  // Sessions mosaic spec §5 Decision 1 (round-1 F1): copied straight from HubPane.live — a dead
  // pane's stale pendingQuestion/capsuleStatus must never surface as a mosaic cell. Callers filter
  // on THIS field before ever calling mosaicPaneState (Task 2), never by re-deriving liveness
  // from `.state`.
  live: boolean;
  tmuxIncarnation: string;
  session: string;
  // Sessions mosaic spec §5 Decision 4a (round-2 F1): the RAW HubPane.session, no fallback.
  // `session` above stays the pre-existing DISPLAY label (`p.session ?? p.pane`) — every action
  // that reaches real tmux (Take Control, the desktop detail-view target) must read
  // `.tmuxSession`, never `.session`, or it can target a bare pane id as if it were a tmux
  // session name (Take Control 404s: `{ok:false, error:"session not found"}`).
  tmuxSession: string | null;
  // M3b exact session access: the agent conversation this pane currently hosts. `undefined` is
  // unproven/absent and `null` the explicit unidentified-pane seat — neither is a harness wildcard.
  harnessSession?: string | null;
  role: "lead" | "adhoc";
  state: MissionState;
  lastEventTs: string | null;
  pendingQuestion: MissionPendingQuestion | null;
  // Spec §6, Decision 11a (round-2 F1): the same value the strip already reads under a
  // different name (InboxRow's attention.status) — narrowed identically to how paneState
  // and the attentionRows push already narrow p.capsule?.status, just exposed here too so
  // ActionRow/pendingUiAction (Part 2) has an equivalent on the CARD side.
  capsuleStatus: "needs_input" | "blocked" | null;
  // Round-3 item 5: straight pass-through from HubPane.capsule — the fields already exist
  // server-side (workflows.ts:839's Capsule type), just not yet projected onto the client shape.
  capsuleMinutes: number | null;
  capsuleDeclaredAt: string | null;
  // Merge-ask spec §3 point 6: mirrored from HubPane.capsule.mergeAsk/question — tmux panes
  // only, never a native Codex session (MissionCodexSession carries neither field, §5/§7's
  // transport guard).
  capsuleMergeAsk: number | null;
  // Merge question contract: from HubPane.capsule.mergeBranch/mergeTarget. Optional so fixtures that never
  // exercise the button need no change; absent means "no canonical merge question".
  capsuleMergeBranch?: string; capsuleMergeTarget?: string;
  capsuleQuestion: string | null;
  // D4: optional (not required like the two fields above) — every real HubPane.capsule already
  // carries it, this is only about not forcing every test fixture in the repo that never
  // exercises this feature to also set it (see the tsc-baseline note in Global Constraints).
  capsuleAnswerable?: boolean;
  // Session-runtime-label fix: mirrored from HubPane.runtime — optional for the same
  // fixture-blast-radius reason as capsuleAnswerable above. Absent/"unknown" means the caller
  // falls back to card.builder (ProjectCard.tsx).
  runtime?: PaneRuntime;
  // Phase 3 §7: open subagents on this pane (Decision 7), rendered as a suffix when > 0.
  subagentCount: number;
  // Phase 2 Decision 21: the last capsule's event id — the free-text "Responder" target when the
  // pane is needs-you by capsule (needs_input/blocked) with no structured question.
  capsuleEventId: number | null;
};

// Discriminated live-session row: a tmux pane group or a native Codex thread. A
// native row never fabricates a pane or incarnation and renders no tmux action.
// The card's session list shows only what is alive: a dead tmux pane can't work, ask or be
// answered (already kept off the inbox), so it is history, not a session. A Codex
// thread the app-server no longer has loaded (state "unknown": notLoaded/systemError/no runtime
// row) is dead the same way. Headline/staleness still read card.sessions.
export function liveSessions(sessions: MissionSession[]): MissionSession[] {
  return sessions.flatMap((s): MissionSession[] => {
    if (s.transport !== "tmux") return s.state === "unknown" ? [] : [s];
    const panes = s.panes.filter((p) => p.live);
    return panes.length > 0 ? [{ ...s, panes }] : [];
  });
}
export type MissionSession =
  | { transport: "tmux"; session: string; panes: MissionPane[] }
  | {
      transport: "codex"; threadId: string; state: MissionState; lastEventTs: string | null; subagentCount: number;
      capsuleEventId: number | null; capsuleStatus: "needs_input" | "blocked" | null; capsuleMinutes: number | null;
      capsuleDeclaredAt: string | null;
      // D2/D4: mirrored from HubCodexSession.capsule.mergeAsk/question/answerable the same way
      // MissionPane already mirrors HubPane.capsule — optional for the same fixture-blast-radius
      // reason as MissionPane.capsuleAnswerable above.
      capsuleMergeAsk?: number | null; capsuleQuestion?: string | null; capsuleAnswerable?: boolean; capsuleMergeBranch?: string; capsuleMergeTarget?: string;
      // M3b: the PROVEN existing physical terminal, when the server observed one. Absent means no
      // terminal action — never a fabricated pane.
      terminal?: CodexTerminal;
    };

export type MissionTimelineEntry = {
  ts: string; type: string; pane: string | null; role: string | null; capsuleStatus: string | null;
  outcome: string | null; contractStatus: ContractStatus | null; stage: Stage | null; diagnostic: string | null;
};

export type MissionCardPr =
  | { status: "unknown" }
  | { status: "disabled" }
  | { status: "loading" }
  | { status: "error"; error: string }
  | { status: "ok"; count: number; ci: CiState; truncated: boolean; newest: { number: number; ci: CiState; author?: string; reviewDecision?: string; isDraft?: boolean; mergeStateStatus?: string } | null };

export type MissionActiveRun = HubActiveRun & {
  stage: "build" | "review" | null;
  descriptionKey: "building" | "reviewSpec" | "reviewPlan" | "reviewDiff" | "generic";
  targetKind: "branch" | "document" | null;
};

// Same stage/descriptionKey/targetKind projection as MissionActiveRun, one per in-flight run
// (Sessions card line) instead of just the newest.
export type MissionActiveRunSummary = HubActiveRunSummary & {
  stage: "build" | "review" | null;
  descriptionKey: "building" | "reviewSpec" | "reviewPlan" | "reviewDiff" | "generic";
  targetKind: "branch" | "document" | null;
};

export type LastRunTone = "success" | "danger" | "warning";
export type LastRunLabelKey =
  | "buildOk" | "buildFailed" | "buildBlocked" | "buildInterrupted" | "buildCancelled" | "buildNoResult"
  | "reviewOk" | "reviewChanges" | "reviewRejected" | "reviewInterrupted" | "reviewCancelled" | "reviewNoVerdict";

export type MissionLastRun = {
  runId: string;
  role: Role;
  kind?: HubLastRun["kind"];
  contractStatus: ContractStatus;
  stage: Stage | null;
  diagnostic: string | null;
  finishedAt: string | null;
  headSha: string | null;
  labelKey: LastRunLabelKey;
  tone: LastRunTone;
  // Round-3 F1: straight pass-through from HubLastRun, same style as stage/diagnostic.
  findings: { high: number; medium: number; low: number } | null;
  // Phase 2 (Decision 9): straight pass-through from HubLastRun for the --checks prefill.
  target: string | null;
  verifyCommand: string | null;
  buildCommand: string | null;
  // Phase 3 §11 (Decision 17): pass-through, same style as stage/diagnostic. profileName is
  // builder-only (null for a reviewer row, enforced where the run is classified server-side).
  runtimeModel: string | null;
  profileName: string | null;
  reportRel: string | null;
  targetRel: string | null;
  // Cross-project provenance: where the child actually ran, and the discovered
  // repos-root-relative base its artifact links must use. Absent for a local run.
  destinationProject?: string;
  destinationPath?: string;
  // M1 review F2: this unlinked result's ownership could not be proven (source failed or the
  // match is ambiguous) — render the ownership-source warning beside the result.
  ownershipUnknown?: boolean;
};

export type MissionCard = {
  dir: string;
  // Repos-root-relative POSIX location for nested projects; direct children omit it. Used only
  // by the Files artifact links — every identity/join stays `dir`.
  path?: string;
  name: string;
  stage: ProjectStage;
  branch: string;
  builder: string;
  flag?: string;
  gate: ProjectGate | null;
  legacyGateField: boolean;
  now: string;
  residuals: string[];
  updated: string;
  headline: MissionState;
  hubReady: boolean;
  lastEventAgo: string | null;
  freshnessCount: number | null;
  freshnessWarning: boolean;
  sessions: MissionSession[];
  pendingQuestions: MissionPendingQuestion[];
  timeline: MissionTimelineEntry[];
  pr: MissionCardPr;
  activeRun?: MissionActiveRun | null;
  activeRuns?: MissionActiveRunSummary[];
  lastRun?: MissionLastRun | null;
  retainedWorktrees?: number | null;
  loopSummary?: LoopSummary | null;
  codexSource: "ok" | "failed" | "truncated" | "absent";
  codexUntracked: boolean;
  // Phase 3 §6/§10 (Decision 20, round 3 F1): heartbeat/hide/pin data joined from the envelope,
  // never through `hp` — a status-only project with no HubProject entry keeps its real prefs.
  heartbeat: number[];
  lastAction: { tool: string; ts: string } | null;
  prefs: { pinned: boolean; hiddenAt: string | null };
  visibility: "visible" | "hidden" | "autoHidden" | "archived";
  // Board identity for a card that is not a plain project card (`cardKey`); `dir` stays the
  // project join key. Absent means the card is its project's plain card.
  key?: string;
  scope?: MissionCardScope;
  sessionStatus?: MissionSessionStatus | null;
  // A single open session rendered standalone: the project facts the session card must
  // keep reachable without letting status.md's historical builder/branch back onto the session.
  projectContext?: MissionProjectContext;
  // The destination's unlinked runs could not be proven ownerless (a transport failed or the
  // match is ambiguous): render the unknown-ownership copy, never a confident no-session title.
  ownershipUnknown?: boolean;
  // On a project card only: the cards rendered in its place under one group frame.
  group?: MissionGroup;
};

export type MissionProjectContext = {
  prefs: { pinned: boolean; hiddenAt: string | null };
  lastRun: MissionLastRun | null;
  retainedWorktrees?: number | null;
  hidden?: true;
};

// One open agent session's card identity (spec §4 "Card key"): the agent conversation id
// (`sessionId` null only for a live pane that recorded none yet), where it runs, and its display
// name. `unlinked` is the extra card for runs no open session owns.
export type MissionCardScope =
  | { kind: "session"; sessionId: string | null; transport: "tmux" | "codex"; runtime: PaneRuntime; name: string | null; tmuxSessions: string[]; panes: string[] }
  | { kind: "unlinked" };

// The session card's own stage/branch/Now, from its owned runs — never status.md (spec §7.5).
export type MissionSessionStatus = { stage: ProjectStage; branch: string | null; now: string | null };

export type MissionGroupFooter = { retainedWorktrees: number | null; unownedLastRun: MissionLastRun | null };

// The project header's payload: the session/unlinked cards shown in its place, plus the one-line
// footer. Present only when the project is rendered as a group (spec §5).
export type MissionGroup = { cards: MissionCard[]; footer: MissionGroupFooter | null };

export type BoardEntry =
  | { kind: "plain"; card: MissionCard }
  | { kind: "group"; project: MissionCard; cards: MissionCard[] };

// The visible board, filter applied per card (spec §12): a group shows only its matching cards
export type InboxRow =
  | { kind: "gate"; dir: string; name: string; gate: "awaiting-approval" | "blocked"; updated: string }
  | { kind: "question"; dir: string; name: string; pane: string; eventId: number; question: string; answerable?: false }
  | { kind: "attention"; dir: string; name: string; status: "blocked" | "needs_input"; transport: "tmux"; pane: string; tmuxIncarnation: string; capsuleEventId: number | null }
  | { kind: "attention"; dir: string; name: string; status: "needs_input"; transport: "codex"; threadId: string; capsuleEventId: number | null }
  | { kind: "pr"; dir: string; name: string; number: number; url: string; ci: CiState };

export type MissionModel = {
  cards: MissionCard[];
  uncardedProjectNames: string[];
  historicalTruncated: boolean;
  skipped: number;
  inbox: InboxRow[];
  inboxTotalCount: number;
  inboxPrRemainder: number;
  // Finding 5 (branch review): `inboxPrRemainder` is derived from the fetched PR sample per
  // project — if ANY contributing project's own fetch was truncated (github.ts's own PR-count
  // cap), the true remainder beyond the inbox cap can be larger than what was actually counted.
  // Callers use this to render the remainder as "at least N" instead of an exact count.
  prTruncatedAny: boolean;
  codexSource: "ok" | "failed" | "truncated" | "absent";
  // tmux liveness is a source independent of Codex (C4): a failed collector is a visible warning,
  // never a quiet healthy zero-agents board.
  tmuxSource: "ok" | "failed";
  // Phase 3 §10 (Decision 20): the envelope's settings value copied once, plus client-derived
  // per-visibility counts (used by the projects column's management rows).
  archiveAfterDays: number;
  hiddenCount: number;
  autoHiddenCount: number;
  reposRoot: string;
};

export type SourceName = "projects" | "hub" | "prs";

// Confidence about the three sources — NOT data. There is deliberately no "empty" variant here:
// the empty title is a two-clause check the caller makes against `model` itself
// (readiness.kind === "ready" && model.inboxTotalCount === 0, InboxStrip's job, Task 8), not a
// type-level claim this module enforces. TypeScript is structural and cannot make a variant
// "unconstructible" — an earlier draft claimed exactly that about {kind:"empty"} and it wasn't
// true (cold review round 3, Finding 8).
export type MissionReadiness =
  | { kind: "loading"; pending: SourceName[] }
  // `pending` here too (post-merge cold review, Finding 4, MEDIUM): a failed backbone source
  // (e.g. `hub`) does not imply `projects` has resolved — the two are independent envelopes, and
  // dropping `projects`'s own still-loading status here left ProjectsColumn with no way to tell
  // "hub failed, projects still in flight" apart from "hub failed, projects already resolved
  // empty" — it fell through to a false empty state (Task 9).
  | { kind: "failed"; failed: SourceName[]; pending: SourceName[] }
  | { kind: "degraded"; degraded: SourceName[] }
  | { kind: "ready" };

export type Mission = { readiness: MissionReadiness; model: MissionModel };

export type MosaicPaneState = "working" | "waiting-for-input" | "blocked-permission" | "idle-stale";
export type MosaicPaneAction =
  | { kind: "options"; pendingQuestion: MissionPendingQuestion }
  | { kind: "unanswerable"; pendingQuestion: MissionPendingQuestion }
  | { kind: "respond" }
  | { kind: "capsule-unanswerable" }
  | { kind: "open-pane"; capsuleEventId: number | null }
  | { kind: "none" };
export type StripTitle = { kind: "empty" } | { kind: "count"; count: number } | { kind: "unknown" };
export type StripWarning = { kind: "none" } | { kind: "skeleton" } | { kind: "source"; sources: SourceName[] };
export type StripPresentation = { title: StripTitle; warning: StripWarning };
export type MissionBucket = "needs-you" | "stuck" | "working" | "idle";
export type MissionCounts = Record<MissionBucket, number>;
export type MissionBucketSummary = { counts: MissionCounts; worst: MissionBucket } | { counts: null; worst: null };
export type PendingAction =
  | { kind: "question"; pendingQuestion: MissionPendingQuestion }
  | {
      kind: "freeform"; pane: string; eventId: number; capsuleStatus: "needs_input" | "blocked" | null;
      transport: "tmux" | "codex"; role: "lead" | "adhoc" | null; mergeAsk: number | null; question: string | null;
      answerable: boolean; mergeBranch?: string; mergeTarget?: string;
    };
export type CancelRequest = { url: "/api/workflow/cancel"; body: { run_id: string } };
export type TickerItem =
  | ({ source: "event"; dir: string; name: string } & MissionTimelineEntry)
  | { source: "commit"; dir: string; name: string; ts: string; author: string; message: string; hash: string }
  | { source: "pr"; dir: string; name: string; ts: string; number: number; url: string; ci: CiState; title: string; author?: string; reviewDecision?: string; isDraft?: boolean };

// ---- Ticker sentence (spec §9, Decisions 19/21) — a pure key lookup, EventTicker-only. -------
// TimelineEntryText (ProjectCard.tsx's own expanded timeline) is untouched — it renders raw
// field concatenation for an engineer-facing log; this is the ticker's human sentence.
export type TickerSentence = { key: string; values?: Record<string, string> };
export type LastLineResult = { key: "stuckLine"; declared: number; elapsed: number } | { key: "stuckLineFallback" | "gateWaitingLine"; elapsed: number } | null;
export type DispatchOption = "reviewSpec" | "reviewPlan" | "reviewDiff" | "build";
export type DispatchFields = {
  command: "review" | "build"; kind: "spec" | "plan" | "diff"; target: string; focus: string;
  plan: string; phase: string; branch: string; whitelist: string; verify: string; build: string; profile: "default" | "fallback";
};
export type DispatchRequestBody =
  | { project: string; command: "review"; kind: "spec" | "plan" | "diff"; target: string; focus?: string }
  | { project: string; command: "build"; plan: string; phase: string; branch: string; whitelist: string; verify: string; build?: string; profile: "default" | "fallback" };
