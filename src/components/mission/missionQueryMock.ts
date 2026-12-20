import { vi } from "vitest";

export function useMutation() {
  return { mutate: vi.fn(), mutateAsync: vi.fn(), isPending: false, isError: false, error: null };
}

export function useQueryClient() {
  return { getQueryData: () => undefined, setQueryData: vi.fn(), cancelQueries: vi.fn().mockResolvedValue(undefined), invalidateQueries: vi.fn().mockResolvedValue(undefined), removeQueries: vi.fn() };
}

export function useQuery() {
  return { data: { ok: true, data: { integrations: { github: true } } } };
}
