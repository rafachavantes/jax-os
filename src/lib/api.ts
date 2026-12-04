import type { Envelope } from "@/types/api";
import { apiGetEnvelope } from "@/api/client";

export type { Envelope, TtydConfig } from "@/types/api";

export async function fetchEnvelope<T>(url: string, signal?: AbortSignal): Promise<Extract<Envelope<T>, { ok: true }>> {
  return apiGetEnvelope<T>(url, signal);
}

export function retainOkMeta<T>(
  previous: { data: T; updatedAt: number } | undefined,
  incoming: { ok: true; data: T } | { ok: false; error: string },
  now: number,
): { data: T | undefined; error: string | undefined; updatedAt: number | undefined } {
  if (incoming.ok) return { data: incoming.data, error: undefined, updatedAt: now };
  return { data: previous?.data, error: incoming.error, updatedAt: previous?.updatedAt };
}


