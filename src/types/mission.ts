// Shared project / mission DTOs (formerly declared under src/server/collectors|db).
// Deliberately pure: no Node or server imports.

export type ProjectStage = "spec" | "build" | "review" | "test" | "ship";
export type ProjectGate = "awaiting-approval" | "blocked";

export type Project = {
  dir: string;
  path?: string;
  name: string;
  stage: ProjectStage;
  gate: ProjectGate | null;
  legacyGateField: boolean;
  builder: string;
  branch: string;
  tmux?: string;
  flag?: string;
  updated: string;
  now: string;
  residuals: string[];
  statusMtime: string;
  archived: boolean;
};

export type ProjectScan = { projects: Project[]; skipped: number; reposRoot: string };

export type Commit = {
  repo: string;
  hash: string;
  author: string;
  message: string;
  epoch: number;
};

export type CiState = "green" | "pending" | "failing" | "none";
export type PrReviewState = "APPROVED" | "CHANGES_REQUESTED" | "REVIEW_REQUIRED" | "unknown/not reported";
export type PrMergeStateStatus =
  | "BEHIND" | "BLOCKED" | "CLEAN" | "DIRTY" | "DRAFT" | "HAS_HOOKS" | "UNKNOWN" | "UNSTABLE" | "unknown";

export type Pr = {
  number: number;
  title: string;
  isDraft: boolean;
  url: string;
  ciState: CiState;
  mergeReady: boolean;
  updatedAt: string;
  author: string;
  reviewDecision: PrReviewState;
  mergeStateStatus: PrMergeStateStatus;
};

export type PrResult = { ok: true; prs: Pr[]; truncated: boolean } | { ok: false; error: string };

export type RetainedWorktreeSession = { session: string | null; count: number };
export type WorktreeResult =
  | { ok: true; count: number; oldestAgeDays: number; sessions?: RetainedWorktreeSession[] }
  | { ok: false; error: string };

export type CodexTerminal = { pane: string; tmuxIncarnation: string; session: string };

export type Agent = {
  session: string;
  createdEpoch: number;
  attached: boolean;
  windows: number;
  path: string;
  project?: string;
  builder?: string;
};

export type MilestoneState = "pending" | "in-progress" | "done";
export type MissionMilestone = { title: string; state: MilestoneState };
export type UserMissionState = "active" | "done" | "cancelled";
export type UserMission = {
  id: number;
  name: string;
  goal: string;
  statusLine: string;
  state: UserMissionState;
  startedAt: string;
  endedAt: string | null;
  milestones: MissionMilestone[];
  autonomous: boolean;
};
