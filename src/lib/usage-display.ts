export const STALE_AFTER_SECONDS = 300;

export function isCollectionStale(
  source: { state: string; lastRefresh: number | null },
  nowSeconds: number,
): boolean {
  if (source.state === "disabled" || source.lastRefresh === null) return false;
  return nowSeconds - source.lastRefresh > STALE_AFTER_SECONDS;
}

export function isUnresolvedModel(name: string): boolean {
  return /\/jaxflow-builder-(default|fallback)$/.test(name);
}

export const isValidUsageRange = (from: string, to: string, today: string) =>
  from !== "" && to !== "" && from <= to && to <= today;

export type RangePreset = "7d" | "30d" | "90d";
export type RangeSelection = {
  from: string; // text typed in the "start" input
  to: string; // text typed in the "end" input
  applied: { kind: "preset"; preset: RangePreset } | { kind: "dates"; from: string; to: string };
};
export type RangeAction =
  | { type: "pickPreset"; preset: RangePreset }
  | { type: "setFrom"; value: string }
  | { type: "setTo"; value: string };

export const initialRangeSelection: RangeSelection = { from: "", to: "", applied: { kind: "preset", preset: "7d" } };

// Pure state transition; `today` is the UTC day, injected so it is testable.
export function nextRangeSelection(state: RangeSelection, action: RangeAction, today: string): RangeSelection {
  if (action.type === "pickPreset") return { from: "", to: "", applied: { kind: "preset", preset: action.preset } };
  const next = { ...state, [action.type === "setFrom" ? "from" : "to"]: action.value };
  return isValidUsageRange(next.from, next.to, today)
    ? { ...next, applied: { kind: "dates", from: next.from, to: next.to } }
    : next; // incomplete or inverted: keep the previously applied request
}
