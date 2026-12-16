// Shared server-health / environment DTOs. Deliberately pure: no Node or server imports.

export type HealthRange = "1h" | "24h" | "7d" | "90d";
export type ServiceStatus = { units: Record<string, string>; containers: { name: string; state: string }[] };
export type MetricPoint = {
  ts: string;
  cpuPct: number | null;
  memUsedMb: number | null;
  diskUsedGb: number | null;
  load5: number | null;
};
export type HealthLatest = {
  ts: string; cpuPct: number | null; memUsedMb: number | null; memTotalMb: number | null;
  swapUsedMb: number | null; diskUsedGb: number | null; diskTotalGb: number | null;
  load1: number | null; load5: number | null; load15: number | null; uptimeS: number | null;
};
export type HealthLatestPayload = {
  latest: HealthLatest | null;
};
export type HealthPayload = {
  latest: HealthLatest | null;
  series: MetricPoint[];
  seriesMax: MetricPoint[] | null;
  spark: MetricPoint[];
  services: ServiceStatus | null;
  collectedAgoS: number | null;
  cores: number;
  hostname: string;
};

export type ZombieRow = { pid: number; ppid: number; ageSeconds: number; parentCommand: string | null };
export type PackageRow = { name: string; arch: string; key: string; fromVersion: string; toVersion: string; security: boolean };

export type AlertSource = "disk" | "load" | "zombies" | "packages";

export type Alert =
  | { kind: "disk"; mount: string; usedPercent: number }
  | { kind: "load"; load5: number; cores: number }
  | { kind: "zombies"; count: number; rows: ZombieRow[] }
  | { kind: "updates"; count: number; rows: PackageRow[] }
  | { kind: "source"; source: AlertSource; state: "failed" }
  | { kind: "source"; source: "packages"; state: "pending" };

export type ComponentId =
  | "database" | "projects" | "tmux" | "ttyd" | "github" | "linear"
  | "claude" | "codex" | "opencode" | "agy" | "metrics" | "host-probes" | "env-file";

export type ComponentState =
  | "healthy" | "needs-configuration" | "failed" | "disabled-default"
  | "disabled-explicit" | "unavailable" | "unknown" | "not-applicable";

export type ComponentResult = {
  id: ComponentId;
  state: ComponentState;
  detail: string | null;
  observedAt: string;
  lastGoodAt: string | null;
};

export type ComponentsSection = { observedAt: string; components: ComponentResult[] };

export type TmpCapacity = {
  path: string;
  mountPath: string;
  fsType: string;
  tmpfs: boolean;
  sharedRoot: boolean;
  usedGb: number;
  totalGb: number;
  availableGb: number;
};

export type ResourcesSection = {
  observedAt: string;
  lastGoodAt: string | null;
  state: "ok" | "unavailable";
  stale: boolean;
  tmp: TmpCapacity | null;
  warning: "mount-facts" | "statfs-failed" | null;
};

export type PackageCandidateReason = "held" | "selected-now" | "deferred-unknown" | "unknown";

export type NormalizedPackageCandidate = {
  key: string;
  name: string;
  arch: string;
  fromVersion: string;
  toVersion: string;
  security: boolean;
  held: boolean;
  selectedNow: boolean;
  conflict: boolean;
  reason: PackageCandidateReason;
};
export type PackageCandidate = NormalizedPackageCandidate;

export type PackageWarning =
  | "package-query-failed"
  | "candidates-unrecognized"
  | "hold-unavailable"
  | "simulation-unavailable"
  | "architecture-unavailable";

export type PackageCounts = {
  total: number;
  shown: number;
  remainder: number;
  selectedNow: number | null;
  held: number | null;
  deferred: number | null;
  unknown: number | null;
};

export type PackagesSection = {
  observedAt: string;
  lastGoodAt: string | null;
  state: "ok" | "partial" | "unavailable";
  candidates: PackageCandidate[];
  counts: PackageCounts | null;
  truncated: boolean;
  warnings: PackageWarning[];
};

export type OwnerReason = "no-pane" | "missing" | "cycle" | "cross-uid" | "race" | "budget" | "depth" | "tmux";
export type WorkloadOwner = { kind: "pane"; pane: string } | { kind: "unknown"; reason: OwnerReason };

export type WorkloadPid = {
  pid: number;
  ppid: number;
  state: string;
  ageSeconds: number;
  rssMb: number | null;
  parentCommand: string | null;
};

export type WorkloadGroup = {
  key: string;
  family: string;
  count: number;
  running: number;
  zombies: number;
  rssMb: number | null;
  maxAgeSeconds: number | null;
  owner: WorkloadOwner;
  project: string | null;
  session: string | null;
  contextObservedAt: string | null;
  purpose: "tmux-pane" | null;
  pids: WorkloadPid[];
  detailsTruncated: boolean;
};

export type WorkloadCoverage = {
  ownershipKnown: number;
  ownershipUnknown: number;
  partial: boolean;
  reasons: Partial<Record<OwnerReason, number>>;
};

export type WorkloadsSection = {
  observedAt: string;
  state: "ok" | "partial" | "unavailable";
  groups: WorkloadGroup[];
  totalProcesses: number;
  truncated: boolean;
  coverage: WorkloadCoverage;
  warning?: "tmux-unavailable" | "tmux-unverified" | null;
};
