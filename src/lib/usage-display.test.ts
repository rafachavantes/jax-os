import { describe, expect, it } from "vitest";
import {
  initialRangeSelection,
  isCollectionStale,
  isValidUsageRange,
  isUnresolvedModel,
  nextRangeSelection,
  STALE_AFTER_SECONDS,
} from "./usage-display";

describe("isCollectionStale", () => {
  it("is stale only after the five-minute window", () => {
    expect(STALE_AFTER_SECONDS).toBe(300);
    expect(isCollectionStale({ state: "available", lastRefresh: 1000 }, 1301)).toBe(true);
    expect(isCollectionStale({ state: "available", lastRefresh: 1000 }, 1300)).toBe(false);
    expect(isCollectionStale({ state: "available", lastRefresh: null }, 99_999)).toBe(false);
    expect(isCollectionStale({ state: "disabled", lastRefresh: 1000 }, 99_999)).toBe(false);
  });
});

describe("isUnresolvedModel", () => {
  it("matches only the builder alias suffixes", () => {
    expect(isUnresolvedModel("opencode-go/jaxflow-builder-default")).toBe(true);
    expect(isUnresolvedModel("xai/jaxflow-builder-fallback")).toBe(true);
    expect(isUnresolvedModel("xai/grok-4.7")).toBe(false);
  });
});

describe("isValidUsageRange", () => {
  const today = "2026-11-18";

  it("accepts a complete ordered range ending today or earlier", () => {
    expect(isValidUsageRange("2026-11-10", "2026-11-18", today)).toBe(true);
    expect(isValidUsageRange(today, today, today)).toBe(true);
  });

  it("rejects incomplete, inverted and future-ended pairs", () => {
    expect(isValidUsageRange("", "2026-11-18", today)).toBe(false);
    expect(isValidUsageRange("2026-11-10", "", today)).toBe(false);
    expect(isValidUsageRange("", "", today)).toBe(false);
    expect(isValidUsageRange("2026-11-18", "2026-11-10", today)).toBe(false);
    expect(isValidUsageRange("2026-11-10", "2026-11-19", today)).toBe(false);
  });
});

describe("nextRangeSelection", () => {
  const today = "2026-11-18";

  it("starts on the 7d preset", () => {
    expect(initialRangeSelection).toEqual({ from: "", to: "", applied: { kind: "preset", preset: "7d" } });
  });

  it("keeps the applied request until both dates are valid", () => {
    const half = nextRangeSelection(initialRangeSelection, { type: "setFrom", value: "2026-11-01" }, today);
    expect(half.from).toBe("2026-11-01");
    expect(half.applied).toEqual({ kind: "preset", preset: "7d" });

    const applied = nextRangeSelection(half, { type: "setTo", value: "2026-11-10" }, today);
    expect(applied.applied).toEqual({ kind: "dates", from: "2026-11-01", to: "2026-11-10" });
  });

  it("keeps the last valid request while the typed pair is incomplete or invalid", () => {
    const base = { from: "2026-11-01", to: "2026-11-10", applied: { kind: "dates", from: "2026-11-01", to: "2026-11-10" } } as const;
    for (const value of ["", "2026-10-01", "2026-11-19"]) {
      const next = nextRangeSelection(base, { type: "setTo", value }, today);
      expect(next.to).toBe(value);
      expect(next.applied).toEqual(base.applied);
    }
  });

  it("applies a later valid edit", () => {
    const base = { from: "2026-11-01", to: "2026-11-10", applied: { kind: "dates", from: "2026-11-01", to: "2026-11-10" } } as const;
    const next = nextRangeSelection(base, { type: "setFrom", value: "2026-11-03" }, today);
    expect(next.applied).toEqual({ kind: "dates", from: "2026-11-03", to: "2026-11-10" });
  });

  it("clears the dates when a preset is picked", () => {
    const base = { from: "2026-11-01", to: "2026-11-10", applied: { kind: "dates", from: "2026-11-01", to: "2026-11-10" } } as const;
    expect(nextRangeSelection(base, { type: "pickPreset", preset: "30d" }, today)).toEqual({
      from: "",
      to: "",
      applied: { kind: "preset", preset: "30d" },
    });
    expect(nextRangeSelection(initialRangeSelection, { type: "pickPreset", preset: "90d" }, today).applied).toEqual({
      kind: "preset",
      preset: "90d",
    });
  });
});
