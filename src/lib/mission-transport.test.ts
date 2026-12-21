import { afterEach, describe, expect, it, vi } from "vitest";
import { answerEventId, postWorkflowAction } from "./mission";

describe("postWorkflowAction (Task 9 — the one fetch wrapper the card's buttons use)", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("returns the parsed envelope, data included, on ok:true", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ json: async () => ({ ok: true, data: { run_id: "abc123def456" } }) }));
    const result = await postWorkflowAction("/api/workflow/dispatch", { project: "p1" });
    expect(result).toEqual({ ok: true, data: { run_id: "abc123def456" } });
  });

  it("passes an ok:false envelope through unchanged, including its code", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ json: async () => ({ ok: false, code: "mutation-rejected", error: "already-finished" }) }));
    const result = await postWorkflowAction("/api/workflow/cancel", { run_id: "x" });
    expect(result).toEqual({ ok: false, code: "mutation-rejected", error: "already-finished" });
  });

  it("never throws: a rejected fetch resolves to a network-error envelope", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("boom")));
    expect(await postWorkflowAction("/api/workflow/cancel", {})).toEqual({ ok: false, error: "network error" });
  });

  it("never throws: a non-JSON response resolves to an invalid-response envelope", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ json: async () => { throw new Error("not json"); } }));
    expect(await postWorkflowAction("/api/workflow/cancel", {})).toEqual({ ok: false, error: "invalid response" });
  });

  it("never throws: a shape with no ok field resolves to an unexpected-response envelope", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ json: async () => ({ weird: true }) }));
    expect(await postWorkflowAction("/api/workflow/cancel", {})).toEqual({ ok: false, error: "unexpected response" });
  });

  it("sends a JSON POST with the exact body given", async () => {
    const fetchMock = vi.fn().mockResolvedValue({ json: async () => ({ ok: true, data: {} }) });
    vi.stubGlobal("fetch", fetchMock);
    await postWorkflowAction("/api/workflow/answer", { project: "p1", branch: "feat/x" });
    expect(fetchMock).toHaveBeenCalledWith("/api/workflow/answer", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project: "p1", branch: "feat/x" }),
    });
  });
});

describe("answerEventId (merge-button-hide fix — keys the optimistic answered state)", () => {
  it("extracts the numeric event_id from an answer POST body", () => {
    expect(answerEventId({ event_id: 9, reply: "pode" })).toBe(9);
  });

  it("returns null for a body with no event_id (cancel/dispatch/prefs POSTs)", () => {
    expect(answerEventId({ run_id: "x" })).toBeNull();
    expect(answerEventId({ project: "p1", pinned: true })).toBeNull();
  });

  it("returns null for a non-numeric event_id, null, or a non-object body", () => {
    expect(answerEventId({ event_id: "9" })).toBeNull();
    expect(answerEventId(null)).toBeNull();
    expect(answerEventId(undefined)).toBeNull();
    expect(answerEventId("not an object")).toBeNull();
    expect(answerEventId([1, 2])).toBeNull();
  });
});
