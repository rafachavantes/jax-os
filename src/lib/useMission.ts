"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { fetchEnvelope } from "./api";
import type { Envelope } from "@/types/api";
import { beginHubFetch, reconcileHubEnvelope } from "./prefsAction";
import type { HubEnvelopeData } from "@/types/workflow";

export type MissionEndpoint = "projects" | "agents" | "activity" | "alerts" | "hub" | "prs" | "worktrees";

// `query` is a pre-built, non-interpolated query string (e.g. "scope=mine") that is part of the
// cache key, so one scope's result can never flash as another's (spec "Relevant PR scope").
export function missionQueryKey(endpoint: MissionEndpoint, query: string | null = null) {
  return ["mission", endpoint, query] as const;
}

export function missionEnvelope<T>(query: {
  data: Envelope<T> | undefined;
  isError?: boolean;
  error?: unknown;
  errorUpdatedAt?: number;
}): Envelope<T> | undefined {
  if (query.data !== undefined) return query.data;
  if (query.isError || (query.errorUpdatedAt ?? 0) > 0) {
    return {
      ok: false as const,
      error: query.error instanceof Error ? query.error.message : "unavailable",
    };
  }
  return undefined;
}

export function useMission<T>(endpoint: MissionEndpoint, refetchInterval: number, enabled = true, query: string | null = null) {
  const queryClient = useQueryClient();
  return useQuery({
    queryKey: missionQueryKey(endpoint, query),
    queryFn: async ({ signal }): Promise<Extract<Envelope<T>, { ok: true }>> => {
      const url = `/api/mission/${endpoint}${query ? `?${query}` : ""}`;
      if (endpoint === "hub") {
        const fetchGen = beginHubFetch(queryClient);
        const env = await fetchEnvelope<unknown>(url, signal);
        return reconcileHubEnvelope(
          queryClient,
          fetchGen,
          env as unknown as Extract<Envelope<HubEnvelopeData>, { ok: true }>,
        ) as Extract<Envelope<T>, { ok: true }>;
      }
      return fetchEnvelope<T>(url, signal);
    },
    refetchInterval,
    enabled,
  });
}
