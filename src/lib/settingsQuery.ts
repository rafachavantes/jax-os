import { apiFetch } from "@/api/client";
import { type QueryClient, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { UPDATES_QUERY_KEY, bumpUpdatesGeneration } from "@/lib/updatesQuery";
import type { GeneralSettings, SubscriptionIntegrations } from "@/types/settings";
import type { EnvFileState } from "@/types/settings"; // type-only — erased at build, no runtime fs import in client code
import { effectiveSubscriptions } from "@/types/settings";

export type { GeneralSettings };

export const SETTINGS_QUERY_KEY = ["settings"];

// The route's `ok:true` response carries sibling fields the plain `Envelope<T>` shape doesn't
// have — `webhookConfigured`, `credentialsConfigured` and `envFileState`:
// read-only configured/missing status for NOTIFICATION_WEBHOOK_URL/NOTIFICATION_WEBHOOK_SECRET,
// for the native Claude/Codex/OpenCode GO credentials, and for $JAXOS_HOME/.env itself, never
// part of GeneralSettings (not persisted, not editable). `ok:false` stays the plain `Envelope`
// error shape.
export type GeneralSettingsResult =
  | { ok: true; data: GeneralSettings; webhookConfigured: boolean; credentialsConfigured: { claude: boolean; codex: boolean; opencodeGo: boolean; agy: boolean }; envFileState: EnvFileState }
  | { ok: false; error: string };

// A deep-partial PUT body: every dirty-field save sends ONLY what it changed (the server
// merges per key), while a malformed-file repair sends the full 6-key GeneralSettings.
export type GeneralSettingsPatch = {
  ownerName?: string;
  locale?: GeneralSettings["locale"];
  reposRoot?: string;
  vaultPath?: string | null;
  monitoredUnits?: Partial<GeneralSettings["monitoredUnits"]>;
  integrations?: Partial<Omit<GeneralSettings["integrations"], "agents" | "subscriptions">> & {
    agents?: Partial<GeneralSettings["integrations"]["agents"]>;
    subscriptions?: Partial<SubscriptionIntegrations>;
  };
};

export async function fetchGeneralSettings(): Promise<GeneralSettingsResult> {
  const res = await apiFetch("/api/settings");
  return res.json();
}

// Mirrors postArchiveAfterDays (MissionSettingsSection.tsx) — exported so a test can assert the
// exact PUT args without a simulated click (this codebase's static-markup convention).
export async function postGeneralSettings(
  patch: GeneralSettingsPatch, fetchImpl: typeof fetch = fetch,
): Promise<GeneralSettingsResult> {
  return apiFetch("/api/settings", {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch),
  }, fetchImpl).then((r) => r.json()).catch((e) => ({ ok: false as const, error: String(e) }));
}

// F2 (cold review e52d9e6dc555): the ONE vault-usability check every UI consumer shares — a flag
// on with no configured path is not usable, same rule the server's gateVaultRoot/gateVaultScope
// already enforce per-request.
export function vaultUsable(settings: GeneralSettingsResult | undefined): boolean {
  return settings?.ok === true && settings.data.integrations.vault === true && settings.data.vaultPath !== null;
}

// One shared hook for every consumer (Geral itself and Part 2's per-integration gates): React
// Query dedupes the underlying GET by queryKey however many components call it.
export function generalSettingsQueryOptions() {
  return {
    queryKey: SETTINGS_QUERY_KEY,
    queryFn: fetchGeneralSettings,
    // A cached error envelope must never stay fresh forever; a healthy snapshot is
    // stable until an explicit write invalidates it. Reconnect always refetches.
    staleTime: (query: { state: { data?: GeneralSettingsResult } }) =>
      (query.state.data && !query.state.data.ok ? 0 : Infinity),
    refetchOnReconnect: "always" as const,
  };
}

export function useGeneralSettings() {
  return useQuery<GeneralSettingsResult>(generalSettingsQueryOptions());
}

const sameSubscriptions = (a: SubscriptionIntegrations, b: SubscriptionIntegrations): boolean =>
  a.claude === b.claude && a.codex === b.codex && a.opencodeGo === b.opencodeGo && a.agy === b.agy;

const sameAgents = (a: Agents, b: Agents): boolean =>
  a.claude === b.claude && a.codex === b.codex && a.opencode === b.opencode && a.agy === b.agy;

type SettingsWriteState = {
  nextSeq: number;
  latestSeq: number;
  inFlight: number;
  subsChangedInBurst: boolean;
  agentsChangedInBurst: boolean;
};

// Shared per QueryClient so two mounted or remounted hook instances coordinate
// write ordering, burst settling, and subscription-meter cancellation together.
const writeStates = new WeakMap<QueryClient, SettingsWriteState>();

function getWriteState(queryClient: QueryClient): SettingsWriteState {
  let state = writeStates.get(queryClient);
  if (!state) {
    state = { nextSeq: 0, latestSeq: 0, inFlight: 0, subsChangedInBurst: false, agentsChangedInBurst: false };
    writeStates.set(queryClient, state);
  }
  return state;
}

// Save-with-cache-discipline:
//  - a stale out-of-order HTTP response can never overwrite a newer save (monotonic seq);
//  - a newly enabled/disabled meter cancels any in-flight subscriptions fetch BEFORE the
//    settings cache is updated, so a pre-save fetch cannot land afterwards and show a stale
//    "disabled" for the provider just enabled;
//  - once the WHOLE burst settles, an authoritative settings refetch converges the cache on
//    the server's persisted state, and the meter query is invalidated if providers changed.
export function useUpdateGeneralSettingsMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (patch: GeneralSettingsPatch) => postGeneralSettings(patch),
    onMutate: (patch: GeneralSettingsPatch) => {
      const ws = getWriteState(queryClient);
      ws.inFlight += 1;
      const seq = ++ws.nextSeq;
      ws.latestSeq = seq;
      const prior = queryClient.getQueryData<GeneralSettingsResult>(SETTINGS_QUERY_KEY);
      const priorSubs = prior?.ok ? effectiveSubscriptions(prior.data.integrations) : null;
      const priorAgents = prior?.ok ? prior.data.integrations.agents : null;
      if (patch.integrations?.agents !== undefined) {
        bumpUpdatesGeneration(queryClient);
      }
      return { seq, priorSubs, priorAgents };
    },
    onSuccess: async (result, _patch, context) => {
      const state = context as { seq: number; priorSubs: SubscriptionIntegrations | null; priorAgents: Agents | null } | undefined;
      if (!result.ok) return;
      const ws = getWriteState(queryClient);
      const nextSubs = effectiveSubscriptions(result.data.integrations);
      const changed = !state?.priorSubs || !sameSubscriptions(state.priorSubs, nextSubs);
      const agentsChanged = !state?.priorAgents || !sameAgents(state.priorAgents, result.data.integrations.agents);
      if (changed) {
        ws.subsChangedInBurst = true;
      }
      if (agentsChanged) {
        ws.agentsChangedInBurst = true;
        bumpUpdatesGeneration(queryClient);
      }
      if (state && state.seq === ws.latestSeq) {
        if (changed) {
          await queryClient.cancelQueries({ queryKey: ["tokens", "subscriptions"] });
        }
        if (agentsChanged) {
          await queryClient.cancelQueries({ queryKey: UPDATES_QUERY_KEY });
        }
        if (state.seq === ws.latestSeq) {
          queryClient.setQueryData(SETTINGS_QUERY_KEY, result);
        }
      }
    },
    onSettled: async () => {
      const ws = getWriteState(queryClient);
      ws.inFlight -= 1;
      if (ws.inFlight > 0) return;
      void queryClient.invalidateQueries({ queryKey: SETTINGS_QUERY_KEY });
      if (ws.subsChangedInBurst) {
        ws.subsChangedInBurst = false;
        void queryClient.invalidateQueries({ queryKey: ["tokens", "subscriptions"] });
      }
      if (ws.agentsChangedInBurst) {
        ws.agentsChangedInBurst = false;
        bumpUpdatesGeneration(queryClient);
        await queryClient.cancelQueries({ queryKey: UPDATES_QUERY_KEY });
        void queryClient.invalidateQueries({ queryKey: UPDATES_QUERY_KEY });
      }
    },
  });
}

export type Agents = GeneralSettings["integrations"]["agents"];
const ALL_AGENTS_ON: Agents = { claude: true, codex: true, opencode: true, agy: true };

// every client gate fails OPEN. While the settings query is loading, not ok, or the
// payload is not a settings payload at all, nothing is hidden: never hide configuration on unknown.
export function agentsOf(result: GeneralSettingsResult | undefined): Agents {
  return (result?.ok === true ? result.data?.integrations?.agents : undefined) ?? ALL_AGENTS_ON;
}
