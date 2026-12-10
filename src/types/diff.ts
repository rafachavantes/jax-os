// Client-safe Diff Viewer DTOs mirroring internal/executions/diff.go JSON payloads.

export type DiffFileStatus = "added" | "modified" | "deleted" | "renamed";

export type DiffUnavailableReason =
  | "commits-pruned"
  | "no-commits-yet"
  | "branch-not-found"
  | "no-base-branch"
  | "no-merge-base"
  | "no-commits"
  | "git-version-unsupported"
  | "repo-attributes-unsupported";

export type DiffFileEntry = {
  path: string;
  oldPath?: string;
  status: DiffFileStatus;
  added: number;
  deleted: number;
  binary: boolean;
  sensitive: boolean;
  unsupportedPath?: boolean;
};

export type DiffSummary = {
  project: string;
  runId?: string;
  runKind?: string;
  branch: string;
  baseRef?: string;
  baseSha: string;
  headSha: string;
  available: boolean;
  unavailableReason?: DiffUnavailableReason;
  totalAdded: number;
  totalDeleted: number;
  totalFiles: number;
  truncated: boolean;
  files: DiffFileEntry[];
};

export type DiffFileContent = {
  path: string;
  oldPath?: string;
  status: DiffFileStatus | "";
  original: string;
  modified: string;
  binary: boolean;
  sensitive: boolean;
  tooLarge: boolean;
  symlink?: boolean;
  stale?: boolean;
};
