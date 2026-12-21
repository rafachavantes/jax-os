import { describe, expect, it } from "vitest";
import { formatClock, tickerSentence, type MissionTimelineEntry } from "./mission";
import en from "../../messages/en-US.json";
import pt from "../../messages/pt-BR.json";

describe("tickerSentence (spec §9, Decisions 19/21, round-2 F4)", () => {
  const e = (over: Partial<MissionTimelineEntry> = {}): MissionTimelineEntry => ({
    ts: "2026-09-19T10:00:00.000Z", type: "run-finished", pane: null, capsuleStatus: null,
    outcome: null, contractStatus: null, stage: null, role: null, diagnostic: null, ...over,
  });
  it("non-run-finished types map one-to-one", () => {
    expect(tickerSentence(e({ type: "question" }))).toEqual({ key: "sentence.question" });
    expect(tickerSentence(e({ type: "question-resolved" }))).toEqual({ key: "sentence.questionResolved" });
    expect(tickerSentence(e({ type: "attention-needed" }))).toEqual({ key: "sentence.attentionNeeded" });
    expect(tickerSentence(e({ type: "merge-approved" }))).toEqual({ key: "sentence.mergeApproved" });
  });
  it("turn-stopped branches on capsuleStatus", () => {
    expect(tickerSentence(e({ type: "turn-stopped", capsuleStatus: "needs_input" }))).toEqual({ key: "sentence.turnStoppedNeedsInput" });
    expect(tickerSentence(e({ type: "turn-stopped", capsuleStatus: "blocked" }))).toEqual({ key: "sentence.turnStoppedBlocked" });
    expect(tickerSentence(e({ type: "turn-stopped", capsuleStatus: "done" }))).toEqual({ key: "sentence.turnStopped" });
    expect(tickerSentence(e({ type: "turn-stopped" }))).toEqual({ key: "sentence.turnStopped" });
  });
  it("run-finished: stage:worker beats everything (F3 precedence, row 1)", () => {
    expect(tickerSentence(e({ stage: "worker", outcome: "success", role: "builder" }))).toEqual({ key: "sentence.runFinishedInterrupted" });
    expect(tickerSentence(e({ stage: "worker", contractStatus: "cancelled" }))).toEqual({ key: "sentence.runFinishedInterrupted" });
  });
  it("run-finished: contractStatus:cancelled beats a non-null outcome (F3 precedence, row 2)", () => {
    expect(tickerSentence(e({ contractStatus: "cancelled", outcome: "success", role: "builder" }))).toEqual({ key: "sentence.runFinishedCancelled" });
  });
  it("run-finished: role gates the outcome-value rows (round-2 F4 — the exact collision F4 found)", () => {
    expect(tickerSentence(e({ role: "reviewer", outcome: "approve" }))).toEqual({ key: "sentence.reviewApprove" });
    expect(tickerSentence(e({ role: "reviewer", outcome: "approve-with-changes" }))).toEqual({ key: "sentence.reviewApproveChanges" });
    expect(tickerSentence(e({ role: "reviewer", outcome: "reject" }))).toEqual({ key: "sentence.reviewReject" });
    expect(tickerSentence(e({ role: "builder", outcome: "success" }))).toEqual({ key: "sentence.buildOk" });
    expect(tickerSentence(e({ role: "builder", outcome: "blocked" }))).toEqual({ key: "sentence.buildBlocked" });
    // The exact bug F4 found: a builder outcome equal to the literal "reject" must never
    // collide with the reviewer-only row now that role gates first.
    expect(tickerSentence(e({ role: "builder", outcome: "reject" }))).toEqual({ key: "sentence.buildFailed" });
    // And the inverse: a reviewer outcome the table doesn't name falls to the catch-all,
    // never to a builder row.
    expect(tickerSentence(e({ role: "reviewer", outcome: "success" }))).toEqual({ key: "sentence.runFinishedNoResult" });
  });
  it("run-finished: no outcome at all, or role neither reviewer nor builder, falls to the catch-all", () => {
    expect(tickerSentence(e({ role: "builder", outcome: null }))).toEqual({ key: "sentence.runFinishedNoResult" });
    expect(tickerSentence(e({ role: "lead", outcome: "success" }))).toEqual({ key: "sentence.runFinishedNoResult" });
    expect(tickerSentence(e({ role: null, outcome: null }))).toEqual({ key: "sentence.runFinishedNoResult" });
  });
  it("every key resolves in both locales", () => {
    const keys = ["question", "questionResolved", "attentionNeeded", "turnStoppedNeedsInput", "turnStoppedBlocked", "turnStopped",
      "runFinishedInterrupted", "runFinishedCancelled", "reviewApprove", "reviewApproveChanges", "reviewReject",
      "buildOk", "buildBlocked", "buildFailed", "runFinishedNoResult", "mergeApproved"] as const;
    for (const key of keys) {
      expect(typeof pt.mission.ticker.sentence[key]).toBe("string");
      expect(typeof en.mission.ticker.sentence[key]).toBe("string");
    }
  });
});

describe("formatClock (spec §9, Decision 20)", () => {
  // Round-2 F1: formatClock renders in the HOST's local timezone (no `timeZone` option —
  // the cockpit is single-user, host TZ America/Sao_Paulo, AGENTS.md) — that is the decision,
  // not UTC. Hardcoding an assumed UTC hour ("21:") broke under the real host offset
  // (18:41:12). Fixed by computing the expected string with the SAME Intl.DateTimeFormat call
  // the implementation uses, so the assertion holds under whatever TZ the test actually runs in.
  it("formats HH:MM:SS, hour12 false, in the host's local timezone, in both locales", () => {
    const ms = Date.parse("2026-09-19T21:41:12.000Z");
    const fmt = (locale: string) => new Intl.DateTimeFormat(locale, { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false }).format(ms);
    expect(formatClock(ms, "en-US")).toMatch(/^\d{2}:\d{2}:\d{2}$/);
    expect(formatClock(ms, "en-US")).toBe(fmt("en-US"));
    expect(formatClock(ms, "pt-BR")).toBe(fmt("pt-BR"));
  });
});
