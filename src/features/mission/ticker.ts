import type { CiState, Commit, PrResult } from "@/types/mission";
import type { MissionCard, MissionTimelineEntry, TickerItem, TickerSentence } from "./types";

// ---- Ticker (spec §9, Decisions 12/13) — a pure client-side merge, no new API route -----------
const TICKER_EVENT_TYPES = new Set(["question", "question-resolved", "attention-needed", "turn-stopped", "run-finished", "merge-approved"]);
// The activity feed grows unbounded — cap it to the last 7 days. 30 stays the
// total retained: at 10 items/page (EventTicker's paging) that's 3 pages, comfortably above what
// a 7-day window fills for this single-user cockpit.
const TICKER_WINDOW_MS = 7 * 24 * 60 * 60 * 1000;
const TICKER_CAP = 30;

// ---- Ticker sentence (spec §9, Decisions 19/21) — a pure key lookup, EventTicker-only. -------
// TimelineEntryText (ProjectCard.tsx's own expanded timeline) is untouched — it renders raw
// field concatenation for an engineer-facing log; this is the ticker's human sentence.
const TICKER_NS = "sentence.";

// F3 (round-1): run-finished's conditions overlap — checked top to bottom, first match wins.
// Round-2 F4: role is now the FIRST thing checked among the outcome-value rows, same precedence
// classifyLastRun already uses for the identical payload fields (mission.ts's own
// classifyLastRun) — a builder outcome can never match a reviewer-only row or vice versa.
export function tickerSentence(entry: Pick<MissionTimelineEntry, "type" | "capsuleStatus" | "outcome" | "contractStatus" | "stage" | "role">): TickerSentence {
  switch (entry.type) {
    case "question": return { key: TICKER_NS + "question" };
    case "question-resolved": return { key: TICKER_NS + "questionResolved" };
    case "attention-needed": return { key: TICKER_NS + "attentionNeeded" };
    case "merge-approved": return { key: TICKER_NS + "mergeApproved" };
    case "turn-stopped":
      if (entry.capsuleStatus === "needs_input") return { key: TICKER_NS + "turnStoppedNeedsInput" };
      if (entry.capsuleStatus === "blocked") return { key: TICKER_NS + "turnStoppedBlocked" };
      return { key: TICKER_NS + "turnStopped" };
    case "run-finished":
      if (entry.stage === "worker") return { key: TICKER_NS + "runFinishedInterrupted" };
      if (entry.contractStatus === "cancelled") return { key: TICKER_NS + "runFinishedCancelled" };
      if (entry.role === "reviewer" && entry.outcome === "approve") return { key: TICKER_NS + "reviewApprove" };
      if (entry.role === "reviewer" && entry.outcome === "approve-with-changes") return { key: TICKER_NS + "reviewApproveChanges" };
      if (entry.role === "reviewer" && entry.outcome === "reject") return { key: TICKER_NS + "reviewReject" };
      if (entry.role === "builder" && entry.outcome === "success") return { key: TICKER_NS + "buildOk" };
      if (entry.role === "builder" && entry.outcome === "blocked") return { key: TICKER_NS + "buildBlocked" };
      if (entry.role === "builder" && entry.outcome !== null) return { key: TICKER_NS + "buildFailed" };
      return { key: TICKER_NS + "runFinishedNoResult" };
    default: return { key: TICKER_NS + "runFinishedNoResult" };
  }
}

// Native Intl, same rung RelativeTime.tsx already uses for its own formatting — a mission-
// control operations feed reads better as a fixed clock than a locale-relative one.
// Round-2 F1: deliberately HOST-LOCAL time (no `timeZone` option) — the cockpit is
// single-user, host TZ America/Sao_Paulo (AGENTS.md) — never UTC.
export function formatClock(epochMs: number, locale: string): string {
  return new Intl.DateTimeFormat(locale, { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false }).format(epochMs);
}

export function buildTicker(
  cards: Pick<MissionCard, "dir" | "name" | "timeline">[],
  commits: Commit[],
  prsByProject: Record<string, PrResult>,
  nowMs: number = Date.now(),
): TickerItem[] {
  const items: TickerItem[] = [];
  for (const c of cards) {
    for (const e of c.timeline) {
      if (TICKER_EVENT_TYPES.has(e.type)) items.push({ source: "event", dir: c.dir, name: c.name, ...e });
    }
  }
  for (const commit of commits) {
    items.push({ source: "commit", dir: commit.repo, name: commit.repo, ts: new Date(commit.epoch * 1000).toISOString(),
      author: commit.author, message: commit.message, hash: commit.hash });
  }
  // One result feeds every Activity row (spec "Relevant PR scope"): dedupe the same provider
  // item before totals/ticker so a repeated project mapping can never double-count it.
  const seenPrs = new Set<string>();
  for (const c of cards) {
    const result = prsByProject[c.dir];
    if (!result || !result.ok) continue;
    for (const pr of result.prs) {
      // Provider identity, not a local directory: the same GitHub PR reached through two
      // worktrees must be one Activity row, while two repos sharing a number stay distinct.
      const identity = pr.url !== "" ? pr.url : `${c.dir}#${pr.number}`;
      if (seenPrs.has(identity)) continue;
      seenPrs.add(identity);
      items.push({
        source: "pr", dir: c.dir, name: c.name, ts: pr.updatedAt, number: pr.number, url: pr.url,
        ci: pr.ciState, title: pr.title, author: pr.author, reviewDecision: pr.reviewDecision, isDraft: pr.isDraft,
      });
    }
  }
  // Cutoff applied BEFORE sort/cap: an invalid `ts` (NaN) is dropped, never sorted as "current".
  const cutoffMs = nowMs - TICKER_WINDOW_MS;
  const withinWindow = items.filter((item) => {
    const ms = Date.parse(item.ts);
    return Number.isFinite(ms) && ms >= cutoffMs;
  });
  withinWindow.sort((a, b) => Date.parse(b.ts) - Date.parse(a.ts));
  return withinWindow.slice(0, TICKER_CAP);
}

// ---- Ticker paging (2026-09-19) — pure, unit-tested clamping math shared by EventTicker.
export function pageSlice<T>(items: T[], page: number, size: number): { items: T[]; page: number; pages: number } {
  const pages = Math.max(1, Math.ceil(items.length / size));
  const clamped = Math.min(Math.max(1, Math.trunc(page)), pages);
  return { items: items.slice((clamped - 1) * size, clamped * size), page: clamped, pages };
}
