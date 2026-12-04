// Shared audit / mutations DTOs. Deliberately pure: no Node or server imports.

export type MutationEntry = Record<string, unknown>;
export type MutationRow = {
  id: number;
  ts: string;
  kind: string;
  ok: boolean | null;
  error: string | null;
  payload: unknown;
};
export type MutationCursor = { ts: string; id: number };
export type MutationQuery = { kind?: string; from?: string; to?: string; limit: number; cursor?: MutationCursor };
export type MutationPage = { rows: MutationRow[]; kinds: string[]; total: number; nextCursor: string | null };
