import type Database from "better-sqlite3";
import {
  NO_PROJECT_FILTER,
  queryNativeUsage,
  UNKNOWN_MODEL_FILTER,
  type NativeUsageSnapshot,
  type UsagePeriod,
  type UsageSlice,
} from "../db/native-usage";
import { utcDay } from "./native-usage";

export { NO_PROJECT_FILTER, UNKNOWN_MODEL_FILTER };
export type { NativeUsageSnapshot, UsagePeriod, UsageSlice };

export const RANGES = { "7d": 7, "30d": 30, "90d": 90 } as const;
import type { RangeKey } from "@/types/tokens";
export type { RangeKey };

export function isRange(value: string): value is RangeKey {
  return Object.prototype.hasOwnProperty.call(RANGES, value);
}

export type UsageParams = {
  range?: RangeKey;
  from?: string | null;
  to?: string | null;
  agent?: string | null;
  model?: string | null;
  project?: string | null;
};

const DAY_RE = /^\d{4}-\d{2}-\d{2}$/;
const isRealDay = (s: string) => {
  const d = new Date(`${s}T00:00:00Z`);
  return DAY_RE.test(s) && !Number.isNaN(d.getTime()) && d.toISOString().slice(0, 10) === s;
};

// null = no dates given, undefined = invalid, otherwise the validated inclusive UTC range.
export function parseDayRange(
  from: string | null,
  to: string | null,
  now: number,
): { from: string; to: string } | null | undefined {
  if (!from && !to) return null;
  if (!from || !to || !isRealDay(from) || !isRealDay(to) || from > to || to > utcDay(now)) return undefined;
  return { from, to };
}

export function getTokensUsage(
  db: Database.Database,
  params: UsageParams,
  now: number = Math.floor(Date.now() / 1000),
): NativeUsageSnapshot {
  const window =
    params.from && params.to
      ? { startDay: params.from, endDay: params.to }
      : { period: RANGES[params.range ?? "7d"] };
  return queryNativeUsage(db, {
    ...window,
    agent: params.agent ?? null,
    model: params.model ?? null,
    project: params.project ?? null,
    now,
  });
}
