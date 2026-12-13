import { describe, expect, it } from "vitest";
import { missionEnvelope } from "./useMission";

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
});
