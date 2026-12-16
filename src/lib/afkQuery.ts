// Unified AFK settings cache + reconciliation. Both the toggle (enabled) and the
// forward-types checklist write into the SAME cache entry; overlapping writes are
// reconciled per-field so neither response clobbers its sibling.
import {
  useMutation,
  useQuery,
  useQueryClient,
  type QueryClient,
  type UseMutationOptions,
} from "@tanstack/react-query";
import { apiGetJson, apiPostJson } from "@/api/client";
import type { Envelope } from "@/types/api";
import type { EventType } from "@/lib/workflow";

export type AfkSettings = { enabled: boolean; forwardTypes: EventType[] };

export const AFK_QUERY_KEY = ["workflow", "afk"] as const;
export const AFK_MUTATION_KEY = ["workflow", "afk-write"] as const;

type AfkField = keyof AfkSettings;
type AfkPatch = Partial<AfkSettings>;

type PendingField = { seq: number; value: unknown; prior: unknown };
type ConfirmedField = { value: unknown; commitGen: number };

type AfkState = {
  gen: number;
  seq: number;
  inFlight: number;
  pending: Map<AfkField, PendingField>;
  confirmed: Map<AfkField, ConfirmedField>;
};

const states = new WeakMap<QueryClient, AfkState>();

function stateOf(queryClient: QueryClient): AfkState {
  let state = states.get(queryClient);
  if (!state) {
    state = { gen: 0, seq: 0, inFlight: 0, pending: new Map(), confirmed: new Map() };
    states.set(queryClient, state);
  }
  return state;
}

function fieldsOf(patch: AfkPatch): AfkField[] {
  return (Object.keys(patch) as AfkField[]).filter((field) => patch[field] !== undefined);
}

function envelopeData(queryClient: QueryClient): AfkSettings | undefined {
  const env = queryClient.getQueryData<Envelope<AfkSettings>>(AFK_QUERY_KEY);
  return env?.ok ? env.data : undefined;
}

function mergeFields(queryClient: QueryClient, fields: Record<string, unknown>): void {
  const env = queryClient.getQueryData<Envelope<AfkSettings>>(AFK_QUERY_KEY);
  if (!env?.ok) return;
  queryClient.setQueryData<Envelope<AfkSettings>>(AFK_QUERY_KEY, (current) => {
    if (!current?.ok) return current;
    return { ok: true, data: { ...current.data, ...fields } as AfkSettings };
  });
}

function patchFields(patch: AfkPatch): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const field of fieldsOf(patch)) out[field] = patch[field];
  return out;
}

export type AfkMutationContext = { seq: number; fields: AfkField[]; prior: Record<string, unknown> };

export async function beginAfkMutation(
  queryClient: QueryClient,
  patch: AfkPatch,
): Promise<AfkMutationContext> {
  const state = stateOf(queryClient);
  state.inFlight += 1;
  await queryClient.cancelQueries({ queryKey: AFK_QUERY_KEY });
  const seq = ++state.seq;
  const before = envelopeData(queryClient);
  const fields = fieldsOf(patch);
  const prior: Record<string, unknown> = {};
  for (const field of fields) {
    prior[field] = before?.[field];
    state.pending.set(field, { seq, value: patch[field], prior: before?.[field] });
  }
  mergeFields(queryClient, patchFields(patch));
  return { seq, fields, prior };
}

export function commitAfkMutation(
  queryClient: QueryClient,
  data: AfkSettings,
  context: AfkMutationContext,
): void {
  const state = stateOf(queryClient);
  const fields: Record<string, unknown> = {};
  for (const field of context.fields) {
    state.confirmed.set(field, { value: data[field], commitGen: ++state.gen });
    fields[field] = data[field];
  }
  mergeFields(queryClient, fields);
}

export function failAfkMutation(queryClient: QueryClient, context: AfkMutationContext): void {
  const state = stateOf(queryClient);
  const rollback: Record<string, unknown> = {};
  for (const field of context.fields) {
    const pending = state.pending.get(field);
    if (pending && pending.seq === context.seq) state.pending.delete(field);
    const confirmed = state.confirmed.get(field);
    rollback[field] = confirmed ? confirmed.value : context.prior[field];
  }
  mergeFields(queryClient, rollback);
}

export function settleAfkMutation(queryClient: QueryClient, context: AfkMutationContext): void {
  const state = stateOf(queryClient);
  for (const field of context.fields) {
    const pending = state.pending.get(field);
    if (pending && pending.seq === context.seq) state.pending.delete(field);
  }
  state.inFlight = Math.max(0, state.inFlight - 1);
  if (state.inFlight === 0) void queryClient.invalidateQueries({ queryKey: AFK_QUERY_KEY });
}

// Records when this GET started, then reconciles the response against any write
// that committed after it and any still-pending field, at the shared cache
// boundary. Confirmed values retire once a GET that started after them resolves.
export function reconcileAfkFetch(
  queryClient: QueryClient,
  fetchGen: number,
  data: AfkSettings,
): AfkSettings {
  const state = stateOf(queryClient);
  const merged: AfkSettings = { ...data };
  for (const [field, confirmed] of state.confirmed) {
    if (confirmed.commitGen > fetchGen) merged[field] = confirmed.value as never;
  }
  for (const [field, pending] of state.pending) merged[field] = pending.value as never;
  for (const [field, confirmed] of state.confirmed) {
    if (confirmed.commitGen <= fetchGen) state.confirmed.delete(field);
  }
  return merged;
}

export function beginAfkFetch(queryClient: QueryClient): number {
  return ++stateOf(queryClient).gen;
}

export async function fetchAfkSettings(
  queryClient: QueryClient,
  signal?: AbortSignal,
): Promise<{ ok: true; data: AfkSettings }> {
  const fetchGen = beginAfkFetch(queryClient);
  const env = await apiGetJson<Envelope<AfkSettings>>("/api/workflow/afk", { signal });
  if (!env.ok) throw new Error(env.error || "afk-unavailable");
  return { ok: true, data: reconcileAfkFetch(queryClient, fetchGen, env.data) };
}

export function useAfkSettings(refetchInterval?: number, enabled = true) {
  const queryClient = useQueryClient();
  return useQuery<Envelope<AfkSettings>>({
    queryKey: AFK_QUERY_KEY,
    queryFn: ({ signal }) => fetchAfkSettings(queryClient, signal),
    refetchInterval,
    enabled,
  });
}

export type AfkPatchOptions = {
  allowNonOkJson?: boolean;
  post?: (url: string, body: unknown) => Promise<Envelope<AfkSettings>>;
};

async function postAfkPatch(
  patch: AfkPatch,
  options: AfkPatchOptions | undefined,
): Promise<AfkSettings> {
  const post = options?.post ?? ((url, body) =>
    apiPostJson<Envelope<AfkSettings>>(url, body, { allowNonOkJson: options?.allowNonOkJson ?? true }));
  const result = await post("/api/workflow/afk", patch);
  if (!result || !result.ok) throw new Error(result?.error || "afk-write-failed");
  return result.data;
}

// Does the full optimistic lifecycle without React — used by the exported helper
// tests and by callers that cannot mount a hook.
export async function patchAfk(
  queryClient: QueryClient,
  patch: AfkPatch,
  options?: AfkPatchOptions,
): Promise<Envelope<AfkSettings>> {
  const context = await beginAfkMutation(queryClient, patch);
  try {
    const data = await postAfkPatch(patch, options);
    commitAfkMutation(queryClient, data, context);
    return { ok: true, data };
  } catch (error) {
    failAfkMutation(queryClient, context);
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  } finally {
    settleAfkMutation(queryClient, context);
  }
}

export function afkMutationOptions(
  queryClient: QueryClient,
  options?: AfkPatchOptions,
): UseMutationOptions<AfkSettings, Error, AfkPatch, AfkMutationContext> {
  return {
    mutationKey: AFK_MUTATION_KEY,
    mutationFn: (patch) => postAfkPatch(patch, options),
    onMutate: (patch) => beginAfkMutation(queryClient, patch),
    onSuccess: (data, _patch, context) => {
      if (context) commitAfkMutation(queryClient, data, context);
    },
    onError: (_error, _patch, context) => {
      if (context) failAfkMutation(queryClient, context);
    },
    onSettled: (_data, _error, _patch, context) => {
      if (context) settleAfkMutation(queryClient, context);
    },
  };
}

export function useAfkPatchMutation(options?: AfkPatchOptions) {
  const queryClient = useQueryClient();
  return useMutation(afkMutationOptions(queryClient, options));
}
