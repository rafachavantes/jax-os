// Shared token-intelligence DTOs. Deliberately pure: no Node or server imports.

export type RateWindow = { usedPercent: number; resetsAt: string | null };

export type ProviderUsage = {
  provider: "anthropic" | "codex" | "opencode" | "gemini";
  plan: string | null;
  fiveHour: RateWindow | null;
  weekly: RateWindow | null;
  monthly?: RateWindow | null;
  models: { name: string; weekly: RateWindow }[];
};

export type ProviderResult =
  | { ok: true; data: ProviderUsage; stale?: boolean }
  | { ok: false; error: string };

export type SubscriptionsPayload = {
  anthropic: ProviderResult;
  codex: ProviderResult;
  opencode: ProviderResult;
  gemini: ProviderResult;
};

export type SourceState = "available" | "empty" | "indexing" | "unavailable" | "disabled" | "incompatible";
export type Harness = "claude" | "codex" | "opencode" | "agy";

export type SourceCoverage = {
  source: Harness;
  state: SourceState;
  lastRefresh: number | null;
  progress: { filesDone: number; filesTotal: number } | null;
  warnings: string[];
};

export type UsageSlice = {
  name: string;
  allInput: number;
  allOutput: number;
  tokens: number;
  cost: number | null;
  currency: string | null;
  items: number;
};

export type ProjectTotal = { name: string; tokens: number; allInput: number; allOutput: number };

export type NativeUsageSnapshot = {
  period: number;
  startDay: string;
  endDay: string;
  totalInput: number;
  totalOutput: number;
  totalTokens: number;
  totalCacheRead: number | null;
  totalCacheWrite: number | null;
  totalReasoning: number | null;
  totalCost: number | null;
  costCurrency: string | null;
  costCoverage: { measured: number; total: number; unknownUnit: number };
  daily: { date: string; input: number; output: number; tokens: number }[];
  byModel: UsageSlice[];
  byAgent: UsageSlice[];
  byProject: UsageSlice[];
  projectTotals: ProjectTotal[];
  projectTotalsSince: string | null;
  sessions: { lead: number; child: number };
  sources: SourceCoverage[];
  filters: { agents: string[]; models: string[]; projects: string[] };
  mixedProjectionSessions: number;
  excludedV1Items: number;
  history: { cutoffDay: string; indexing: boolean; includesCurrentPartialDay: true };
  warnings: string[];
};

export type RangeKey = "7d" | "30d" | "90d";
