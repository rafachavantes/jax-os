export type UpdateStatus =
  | "up_to_date"
  | "update_available"
  | "local_only"
  | "dev"
  | "not_installed"
  | "unavailable";

export type UpdateItem = {
  id: string;
  label: string;
  currentVersion: string | null;
  latestVersion: string | null;
  status: UpdateStatus;
  majorUpdate?: boolean;
  updateCommand: string;
  releaseUrl: string | null;
  error: string | null;
};

export type UpdateSnapshot = {
  checkedAt: string;
  throttled: boolean;
  updatesAvailable: number;
  jaxos: UpdateItem;
  agents: UpdateItem[];
};

export type UpdatesResult = { ok: true; data: UpdateSnapshot } | { ok: false; error: string };
