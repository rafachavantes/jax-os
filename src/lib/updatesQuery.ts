import { apiGetJson, apiPostJson } from "@/api/client";
import { type QueryClient, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { UpdatesResult } from "@/types/updates";

export const UPDATES_QUERY_KEY = ["updates"] as const;

// Per-QueryClient monotonic generation: settings writes bump it so a stale
// in-flight "Check now" can never land an old agent mask.
const generations = new WeakMap<QueryClient, number>();

export function getUpdatesGeneration(queryClient: QueryClient): number {
  return generations.get(queryClient) ?? 0;
}

export function bumpUpdatesGeneration(queryClient: QueryClient): void {
  generations.set(queryClient, getUpdatesGeneration(queryClient) + 1);
}

export async function fetchUpdates(signal?: AbortSignal): Promise<UpdatesResult> {
  return apiGetJson<UpdatesResult>("/api/updates", { signal });
}

export async function checkUpdatesNow(): Promise<UpdatesResult> {
  return apiPostJson<UpdatesResult>("/api/updates/check", {});
}

export function useUpdates(enabled = true) {
  return useQuery<UpdatesResult>({
    queryKey: UPDATES_QUERY_KEY,
    queryFn: ({ signal }) => fetchUpdates(signal),
    staleTime: 5 * 60_000,
    refetchInterval: 15 * 60_000,
    retry: false,
    enabled,
  });
}

export function useCheckUpdatesMutation() {
  const queryClient = useQueryClient();
  return useMutation<UpdatesResult, Error, void, { gen: number }>({
    mutationFn: () => checkUpdatesNow(),
    onMutate: () => ({ gen: getUpdatesGeneration(queryClient) }),
    onSuccess: async (result, _variables, context) => {
      const gen = context?.gen ?? 0;
      if (!result.ok || getUpdatesGeneration(queryClient) !== gen) return;
      await queryClient.cancelQueries({ queryKey: UPDATES_QUERY_KEY });
      if (getUpdatesGeneration(queryClient) !== gen) return;
      queryClient.setQueryData(UPDATES_QUERY_KEY, result);
    },
  });
}
