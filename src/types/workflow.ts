// Shared workflow-hub / execution DTOs. Deliberately pure: no Node or server imports
// (src/lib/* is client-safe).
import type { RUN_KINDS, RUNTIMES, ContractStatus, PaneRef, Role, Stage } from "@/lib/workflow";
import type { ExecutionRow } from "@/lib/executions";
import type { CodexTerminal } from "./mission";

export type ProjectPrefs = { pinned: boolean; hiddenAt: string | null };

export type Capsule = { status: string; minutes: number | null; declaredAt: string; eventId: number; mergeAsk: number | null; question: string | null; answerable?: boolean; mergeBranch?: string; mergeTarget?: string };

export type PendingQuestion = {
  eventId: number;
  pane: string;
  tmuxIncarnation: string;
  payload: Record<string, unknown>;
};

export type PaneRuntime = "claude" | "codex" | "agy" | "unknown";

export type HubPane = {
  pane: string;
  tmuxIncarnation: string;
  session: string | null;
  role: "lead" | "adhoc" | null;
  live: boolean;
  working: boolean;
  capsule: Capsule | null;
  pendingQuestion: PendingQuestion | null;
  lastEventTs: string;
  subagentCount: number;
  runtime: PaneRuntime;
  harnessSession?: string | null;
  capsuleSession?: string | null;
  questionSession?: string | null;
  questionAnswerable?: boolean;
};

export type HubCodexSession = {
  threadId: string;
  status: string;
  activeFlags: string[];
  sourceOk: boolean;
  working: boolean;
  attention: boolean;
  pendingAttention: boolean;
  runInFlight: boolean;
  capsule: Capsule | null;
  lastEventTs: string | null;
  subagentCount: number;
  terminal?: CodexTerminal;
};

export type HubCodexSource = "ok" | "failed" | "truncated" | "absent";
export type HubTmuxSource = "ok" | "failed";

export type HubTimelineEvent = {
  id: number;
  ts: string;
  type: string;
  pane: string | null;
  role: string | null;
  emitter: string;
  payload: unknown;
};

export type HubActiveRun = {
  runId: string;
  startedAt: string | null;
  kind: (typeof RUN_KINDS)[number] | null;
  runtime: (typeof RUNTIMES)[number] | null;
  target: string | null;
  count: number;
  lastStep: string | null;
  destinationProject?: string;
  ownershipUnknown?: boolean;
};

export type HubActiveRunSummary = {
  runId: string;
  role: Role;
  kind: (typeof RUN_KINDS)[number] | null;
  runtime: (typeof RUNTIMES)[number] | null;
  target: string | null;
  startedAt: string | null;
  destinationProject?: string;
  ownershipUnknown?: boolean;
};

export type HubLastRun = {
  runId: string;
  role: Role;
  kind: (typeof RUN_KINDS)[number] | null;
  runtime: (typeof RUNTIMES)[number] | null;
  target: string | null;
  finishedAt: string | null;
  outcome: string | null;
  contractStatus: ContractStatus;
  stage: Stage | null;
  diagnostic: string | null;
  headSha: string | null;
  findings: { high: number; medium: number; low: number } | null;
  runtimeModel: string | null;
  profileName: string | null;
  reportRel: string | null;
  targetRel: string | null;
  verifyCommand: string | null;
  buildCommand: string | null;
  destinationProject?: string;
  ownershipUnknown?: boolean;
};

export type HubSessionStatus = {
  latestKind: (typeof RUN_KINDS)[number] | null;
  latestTarget: string | null;
  lastSummary: string | null;
};

export type HubScopedActivity = {
  timeline: HubTimelineEvent[];
  activeRun: HubActiveRun | null;
  activeRuns: HubActiveRunSummary[];
  lastRun: HubLastRun | null;
  heartbeat: number[];
  lastAction: { tool: string; ts: string } | null;
  newestEventTs: string | null;
  status: HubSessionStatus | null;
};

export type HubSessionSeat = {
  sessionId: string | null;
  transport: "tmux" | "codex";
  panes: PaneRef[];
  name: string | null;
  activity: HubScopedActivity;
};

export type HubSessionSplit = {
  seats: HubSessionSeat[];
  unlinked: HubScopedActivity;
  unownedLastRun: HubLastRun | null;
  unlinkedOwnershipUnknown?: boolean;
};

export type HubProject = {
  panes: HubPane[];
  codexSessions: HubCodexSession[];
  codexUntracked: boolean;
  pendingQuestion: PendingQuestion | null;
  freshnessCount: number;
  newestEventTs: string | null;
  timeline: HubTimelineEvent[];
  activeRun?: HubActiveRun | null;
  activeRuns: HubActiveRunSummary[];
  lastRun?: HubLastRun | null;
  loopSummary?: LoopSummary | null;
  heartbeat: number[];
  lastAction: { tool: string; ts: string } | null;
  split?: HubSessionSplit;
};

export type HubEnvelopeData = {
  byProject: Record<string, HubProject>;
  historicalTruncated: boolean;
  codexSource: HubCodexSource;
  tmuxSource: HubTmuxSource;
  prefs: Record<string, ProjectPrefs>;
  settings: { archiveAfterDays: number };
};

export type LoopSummary = {
  specCount: number; planCount: number; buildCount: number; diffCount: number;
  rounds: number; approved: boolean; wallDays: number | null;
};

export type ExecutionPage = { rows: ExecutionRow[]; nextCursor: string | null };

// M3a inspection DTOs (moved from server/collectors/execution-*).
export type ArtifactLink = { rel: string };

export const WORKER_WARNINGS = [
  "tmux-unavailable",
  "session-unknown",
  "manifest-unverified",
  "launcher-unverified",
  "observation-timeout",
  "observation-ambiguous",
  "timestamp-unknown",
] as const;
export type WorkerWarning = (typeof WORKER_WARNINGS)[number];
export type WorkerStatus =
  | "observed"
  | "awaiting-confirmation"
  | "no-worker-observed"
  | "unknown"
  | "not-checked"
  | "updated-refresh-needed";
export type WorkerObservation = {
  status: WorkerStatus;
  warning?: WorkerWarning;
  lastGoodAt?: string;
  observedAt?: string;
  pid?: number;
};

export type InspectionSelector = {
  destination: string;
  runId: string;
  startEventId: number | null;
};

export type InspectionCurrent = {
  outcome: ExecutionRow["outcome"];
  terminal: boolean;
  finishEventId: number | null;
  finishedAt: string | null;
  contractStatus: ContractStatus | null;
  durationMs: number | null;
  warnings: ExecutionRow["warnings"];
};

export type InspectionRow = {
  destination: string;
  runId: string;
  branch: string | null;
  branchSource: "manifest" | null;
  report: ArtifactLink | null;
  tests: ArtifactLink | null;
  observation: WorkerObservation;
  refreshNeeded: boolean;
  current: InspectionCurrent | null;
  warnings: string[];
  artifactsChecked?: boolean;
};
