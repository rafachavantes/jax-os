import { cardAccessPane, paneAccessSelector, type MissionCard, type MissionPane, type MissionState } from "@/lib/mission";
import { sessionAccessHref } from "@/lib/sessionAccess";

export function paneAccessHref(card: MissionCard, pane: MissionPane): string | null {
  const selector = paneAccessSelector(card.dir, pane);
  return selector ? sessionAccessHref(selector, "home") : null;
}

export function cardAccessHref(card: MissionCard): string | null {
  const pane = cardAccessPane(card);
  return pane ? paneAccessHref(card, pane) : null;
}

export const BTN = "rounded-md px-3 py-1.5 text-[12.5px] font-medium disabled:cursor-not-allowed disabled:opacity-50";
export const BTN_PRIMARY = `${BTN} border border-brand bg-brand-soft text-brand`;
export const BTN_DANGER = `${BTN} border border-danger bg-danger-soft text-danger`;
export const BTN_GHOST = `${BTN} border border-line`;

export const STATE_STYLES: Record<MissionState, { tag: string; dot: string }> = {
  "needs-you": { tag: "border-danger bg-danger-soft text-danger", dot: "bg-danger" },
  stuck: { tag: "border-warning bg-warning-soft text-warning", dot: "bg-warning" },
  working: { tag: "border-accent-soft-border bg-accent-soft text-accent", dot: "bg-accent" },
  waiting: { tag: "border-info bg-info-soft text-info", dot: "bg-info" },
  idle: { tag: "border-line bg-surface-3 text-muted", dot: "bg-muted" },
  unknown: { tag: "border-line bg-surface-3 text-muted", dot: "bg-muted" },
};

// Decision 9: only `working` animates (comet ring + breathe glow in globals.css); the
// other five are static. `needs-you` adds a soft glow (--danger-soft token). `idle` is
// the neutral border at 60% opacity; `unknown` is the same border at full opacity so a
// source-down card is never mistaken for a confident idle one.
export const BORDER_CLASS: Record<MissionState, string> = {
  "needs-you": "border-danger tile-ring state-needs-you",
  stuck: "border-warning tile-ring state-stuck",
  working: "border-line tile-ring state-working",
  waiting: "border-info",
  idle: "border-line/60",
  unknown: "border-line",
};

export const LAST_RUN_TONE_CLASS: Record<"success" | "danger" | "warning", string> = {
  success: "text-success", danger: "text-danger", warning: "text-warning",
};

// F4: the severity badge on the last-run line — high/medium get the same danger/warning
// tone pairing every other severity surface in this file uses; low keeps the pre-existing
// muted, borderless-fill look.
export const FINDING_SEVERITY_CLASS: Record<"high" | "medium" | "low", string> = {
  high: "border-danger bg-danger-soft text-danger",
  medium: "border-warning bg-warning-soft text-warning",
  low: "border-line text-muted",
};
