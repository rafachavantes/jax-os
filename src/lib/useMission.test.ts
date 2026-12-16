import { describe, expect, it } from "vitest";
import { HUB_QUERY_KEY } from "./prefsAction";
import { missionEnvelope, missionQueryKey } from "./useMission";

describe("missionQueryKey", () => {
  it("keeps hub reads on the shared HUB_QUERY_KEY", () => {
    expect(missionQueryKey("hub")).toEqual(HUB_QUERY_KEY);
  });
});

describe("missionEnvelope", () => {
  it("returns retained data when defined even if isError is true", () => {
    const data = { ok: true as const, data: { x: 1 } };
    expect(missionEnvelope({ data, isError: true, error: new Error("poll failed") })).toBe(data);
  });

  it("synthesizes { ok: false, error } on initial error with an Error instance", () => {
    expect(missionEnvelope({ data: undefined, isError: true, error: new Error("hub down") })).toEqual({
      ok: false,
      error: "hub down",
    });
  });

  it("falls back to 'unavailable' on initial error with a non-Error value", () => {
    expect(missionEnvelope({ data: undefined, isError: true, error: "boom" })).toEqual({
      ok: false,
      error: "unavailable",
    });
  });

  it("returns undefined while pending with no data and no error", () => {
    expect(missionEnvelope({ data: undefined, isError: false, error: null })).toBeUndefined();
  });

  it("keeps failed envelope during refetch retry when errorUpdatedAt > 0 and recovers once data arrives", () => {
    expect(
      missionEnvelope({ data: undefined, isError: false, error: null, errorUpdatedAt: 12345 }),
    ).toEqual({
      ok: false,
      error: "unavailable",
    });

    const recovered = { ok: true as const, data: { x: 2 } };
    expect(
      missionEnvelope({ data: recovered, isError: false, error: null, errorUpdatedAt: 12345 }),
    ).toBe(recovered);
  });
});
