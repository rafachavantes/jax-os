import {
  useMutation,
  useQueryClient,
  type QueryClient,
  type UseMutationOptions,
} from "@tanstack/react-query";
import type { Envelope } from "@/lib/api";
import { postWorkflowAction } from "@/lib/mission";
import type { HubEnvelopeData, ProjectPrefs } from "@/types/workflow";

// Must match useMission's missionQueryKey("hub") exactly: ["mission", "hub", null].
export const HUB_QUERY_KEY = ["mission", "hub", null] as const;
export const PREFS_MUTATION_KEY = ["mission", "prefs-write"] as const;

type PrefsPatch = { pinned?: boolean; hidden?: boolean };
type PendingPatch = { seq: number; patch: PrefsPatch };
type ConfirmedEntry = { entry: ProjectPrefs | undefined; commitGen: number };

type PrefsState = {
  gen: number;
  seq: number;
  inFlight: number;
  confirmed: Map<string, ConfirmedEntry>;
  pending: Map<string, PendingPatch[]>;
  dirQueues: Map<string, Promise<unknown>>;
};

const states = new WeakMap<QueryClient, PrefsState>();

function stateOf(queryClient: QueryClient): PrefsState {
  let state = states.get(queryClient);
  if (!state) {
    state = { gen: 0, seq: 0, inFlight: 0, confirmed: new Map(), pending: new Map(), dirQueues: new Map() };
    states.set(queryClient, state);
  }
  return state;
}

// Serializes POST execution per project dir so Request 2 never starts on the
// wire until Request 1 settles, while optimistic UI updates stay immediate.
function enqueueDirPost<T>(queryClient: QueryClient, dir: string, task: () => Promise<T>): Promise<T> {
  const state = stateOf(queryClient);
  const prev = state.dirQueues.get(dir);
  const next = prev ? prev.then(task, task) : task();
  const tail = next.then(
    () => { if (state.dirQueues.get(dir) === tail) state.dirQueues.delete(dir); },
    () => { if (state.dirQueues.get(dir) === tail) state.dirQueues.delete(dir); },
  );
  state.dirQueues.set(dir, tail);
  return next;
}

// Mirrors setProjectPrefs' own patch semantics (src/server/db/workflows.ts) so the
// optimistic value matches what the server will actually persist.
export function nextPrefs(prev: ProjectPrefs, patch: PrefsPatch, now = new Date()): ProjectPrefs {
  return {
    pinned: patch.pinned ?? prev.pinned,
    hiddenAt: patch.hidden === undefined ? prev.hiddenAt : patch.hidden ? now.toISOString() : null,
  };
}

function cacheEnvelope(queryClient: QueryClient): Envelope<HubEnvelopeData> | undefined {
  return queryClient.getQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY);
}

function applyPatches(
  base: ProjectPrefs | undefined,
  patches: PendingPatch[],
  now?: Date,
): ProjectPrefs | undefined {
  let entry = base;
  for (const { patch } of patches) entry = nextPrefs(entry ?? { pinned: false, hiddenAt: null }, patch, now);
  return entry;
}

// Rebuilds ONLY prefs[dir] from the confirmed entry plus its still-active pending
// patches, preserving every other project and every newer hub field.
function writeDir(queryClient: QueryClient, dir: string): void {
  const state = stateOf(queryClient);
  const confirmed = state.confirmed.get(dir);
  const pending = state.pending.get(dir) ?? [];
  if (!confirmed && pending.length === 0) return;
  const entry = applyPatches(confirmed?.entry, pending);
  queryClient.setQueryData<Envelope<HubEnvelopeData>>(HUB_QUERY_KEY, (current) => {
    if (!current?.ok) return current;
    const prefs = { ...current.data.prefs };
    if (entry === undefined) delete prefs[dir];
    else prefs[dir] = entry;
    return { ok: true, data: { ...current.data, prefs } };
  });
}

function dropPending(state: PrefsState, dir: string, seq: number): void {
  const patches = state.pending.get(dir);
  if (!patches) return;
  const remaining = patches.filter((p) => p.seq !== seq);
  if (remaining.length === 0) state.pending.delete(dir);
  else state.pending.set(dir, remaining);
}

export type PrefsMutationContext = { dir: string; seq: number };

export async function beginPrefsMutation(
  queryClient: QueryClient,
  dir: string,
  patch: PrefsPatch,
): Promise<PrefsMutationContext> {
  const state = stateOf(queryClient);
  state.inFlight += 1;
  await queryClient.cancelQueries({ queryKey: HUB_QUERY_KEY });
  // Seed from the confirmed cache state, NEVER from another project's pending
  // optimistic write. commitGen 0 means "known before any in-flight GET".
  if (!state.confirmed.has(dir)) {
    const env = cacheEnvelope(queryClient);
    state.confirmed.set(dir, { entry: env?.ok ? env.data.prefs[dir] : undefined, commitGen: 0 });
  }
  const seq = ++state.seq;
  const patches = state.pending.get(dir) ?? [];
  patches.push({ seq, patch });
  state.pending.set(dir, patches);
  writeDir(queryClient, dir);
  return { dir, seq };
}

export function commitPrefsMutation(
  queryClient: QueryClient,
  context: PrefsMutationContext,
  entry: ProjectPrefs,
): void {
  const state = stateOf(queryClient);
  state.confirmed.set(context.dir, { entry, commitGen: ++state.gen });
  dropPending(state, context.dir, context.seq);
  writeDir(queryClient, context.dir);
}

export function failPrefsMutation(
  queryClient: QueryClient,
  context: PrefsMutationContext,
): void {
  const state = stateOf(queryClient);
  dropPending(state, context.dir, context.seq);
  writeDir(queryClient, context.dir);
}

export function settlePrefsMutation(
  queryClient: QueryClient,
  context: PrefsMutationContext,
): void {
  const state = stateOf(queryClient);
  dropPending(state, context.dir, context.seq);
  state.inFlight = Math.max(0, state.inFlight - 1);
  if (state.inFlight === 0 && state.pending.size === 0) {
    void queryClient.invalidateQueries({ queryKey: HUB_QUERY_KEY });
  }
}

// Record when a hub GET started so a write committed after it can win over the stale
// response. The GET's own queryFn calls reconcileHubEnvelope before the data enters
// the TanStack cache, so every consumer sees the reconciled state.
export function beginHubFetch(queryClient: QueryClient): number {
  return ++stateOf(queryClient).gen;
}

export function reconcileHubEnvelope(
  queryClient: QueryClient,
  fetchGen: number,
  env: Extract<Envelope<HubEnvelopeData>, { ok: true }>,
): Extract<Envelope<HubEnvelopeData>, { ok: true }> {
  const state = stateOf(queryClient);
  const prefs = { ...env.data.prefs };
  for (const [dir, confirmed] of state.confirmed) {
    if (confirmed.commitGen > fetchGen) {
      if (confirmed.entry === undefined) delete prefs[dir];
      else prefs[dir] = confirmed.entry;
    } else if (state.pending.has(dir)) {
      // Keep the confirmed baseline alive while writes for this dir are still
      // pending, refreshing it from the newer poll so a later rollback restores
      // the true server baseline instead of leaving the optimistic value stuck.
      state.confirmed.set(dir, { entry: env.data.prefs[dir], commitGen: fetchGen });
    } else {
      state.confirmed.delete(dir);
    }
  }
  for (const [dir, patches] of state.pending) {
    if (patches.length === 0) continue;
    const confirmed = state.confirmed.get(dir);
    const entry = applyPatches(confirmed ? confirmed.entry : prefs[dir], patches);
    if (entry === undefined) delete prefs[dir];
    else prefs[dir] = entry;
  }
  return { ok: true, data: { ...env.data, prefs } };
}

export type PrefsPost = (url: string, body: unknown) => Promise<Envelope<ProjectPrefs>>;

async function postPrefs(
  dir: string,
  patch: PrefsPatch,
  post: PrefsPost,
): Promise<ProjectPrefs> {
  const result = await post("/api/mission/prefs", { project: dir, ...patch });
  if (!result.ok) throw new Error(result.error || "unavailable");
  return result.data;
}

export function prefsMutationOptions(
  queryClient: QueryClient,
  dir: string,
  post: PrefsPost = postWorkflowAction,
): UseMutationOptions<ProjectPrefs, Error, PrefsPatch, PrefsMutationContext> {
  return {
    mutationKey: [...PREFS_MUTATION_KEY, dir],
    mutationFn: (patch) => enqueueDirPost(queryClient, dir, () => postPrefs(dir, patch, post)),
    onMutate: (patch) => beginPrefsMutation(queryClient, dir, patch),
    onSuccess: (entry, _patch, context) => {
      if (context) commitPrefsMutation(queryClient, context, entry);
    },
    onError: (_error, _patch, context) => {
      if (context) failPrefsMutation(queryClient, context);
    },
    onSettled: (_data, _error, _patch, context) => {
      if (context) settlePrefsMutation(queryClient, context);
    },
  };
}

export function useProjectPrefsMutation(
  dir: string,
  post: PrefsPost = postWorkflowAction,
) {
  const queryClient = useQueryClient();
  return useMutation(prefsMutationOptions(queryClient, dir, post));
}

// Backward-compatible helper used by the card tests: performs the exact same
// lifecycle without mounting a hook.
export async function postPrefsPatch(
  queryClient: QueryClient,
  dir: string,
  patch: PrefsPatch,
  post: PrefsPost = postWorkflowAction,
): Promise<Envelope<ProjectPrefs>> {
  const context = await beginPrefsMutation(queryClient, dir, patch);
  try {
    const entry = await enqueueDirPost(queryClient, dir, () => postPrefs(dir, patch, post));
    commitPrefsMutation(queryClient, context, entry);
    return { ok: true, data: entry };
  } catch (error) {
    failPrefsMutation(queryClient, context);
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  } finally {
    settlePrefsMutation(queryClient, context);
  }
}
