// Shared tools / inventory / rules DTOs. Deliberately pure: no Node or server imports.
import type { Percentile } from "@/lib/agent-settings";
import type { AppKey, RuleSourceRevisions, RuleStatus } from "@/lib/rules";

export type InventoryExecutor = "claude" | "codex" | "opencode" | "agy";
export type InventoryKind = "plugin" | "skill" | "agent";
export type InventoryChange = "disable" | "enable" | "remove-registration" | "remove-installation";

export type InventoryCapability = { available: boolean; reason: string | null };
export type InventoryItemOperation = {
  operationId: string;
  change: string;
  stage: string;
  effect: string | null;
  executor?: string;
  unavailable?: boolean;
};
export type InventoryRecovery = InventoryItemOperation & { itemId: string };
export type InventoryItem = {
  id: string;
  executor: InventoryExecutor;
  kind: InventoryKind;
  registration: string;
  name: string;
  description: string;
  path: string;
  scope: string;
  origin: string;
  parent: string | null;
  canonicalTarget: string | null;
  state: "enabled" | "disabled" | "restricted" | "parent-disabled" | "unknown" | "broken";
  capabilities: Partial<Record<InventoryChange, InventoryCapability>>;
  installedVersion?: string;
  cachePath?: string;
  operation?: InventoryItemOperation;
};

export type InventoryExecutorBucket = { ok: true; items: InventoryItem[] } | { ok: false; error: string; items: [] };
export type InventoryData = {
  executors: Record<InventoryExecutor, InventoryExecutorBucket>;
  recovery?: InventoryRecovery[];
};

export type InventoryPreview = {
  itemId: string;
  change: InventoryChange;
  revision: string;
  targets: string[];
  effect: string;
  recovery: string | null;
  requiresNewSession: boolean;
};

export type EndpointPrices = { prompt: number | null; completion: number | null };
export type EndpointWindow = Percentile & { window: "30m" };
export type EndpointRow = {
  tag: string | null;
  provider: string | null;
  prices: EndpointPrices;
  latency: EndpointWindow | null;
  throughput: EndpointWindow | null;
  supported_parameters: string[] | null;
  partial: boolean;
  eligible: boolean;
  quantization: string | null;
};
export type EndpointComparison = {
  connection: string;
  model: string;
  fetched_at: string;
  stale: boolean;
  error: string | null;
  endpoints: EndpointRow[];
};

export type AppRuleInfo =
  | { path: string; status: RuleStatus; disk: string | null; diskHash: string }
  | { path: string; error: string };

export type RulesData = {
  canonical: string;
  exceptions: Record<AppKey, string>;
  apps: Record<AppKey, AppRuleInfo>;
  sourceRevisions: RuleSourceRevisions;
};
