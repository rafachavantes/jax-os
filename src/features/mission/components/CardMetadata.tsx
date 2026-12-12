"use client";

import { Bot, Clock3, GitBranch, GitPullRequest, Hourglass, MoreHorizontal } from "lucide-react";
import { Link } from "react-router";
import { useTranslations } from "use-intl";
import {
  artifactRelForRun, elapsedMinutesSince, gateWaitingLine, heartbeatPath, stuckLine, worstFinding, worstPaneState,
  type MissionActiveRunSummary, type MissionCard, type MissionCardPr, type MissionLastRun, type MissionState,
} from "@/lib/mission";
import { diffUrl } from "@/lib/diffUrl";
import { outputUrl } from "@/lib/outputUrl";
import { useProjectPrefsMutation } from "@/lib/prefsAction";
import { serializeFileSelection } from "@/lib/filesUrl";
import { RelativeTime } from "@/components/RelativeTime";
import { FINDING_SEVERITY_CLASS, LAST_RUN_TONE_CLASS } from "./cardStyles";

const SESSION_LINES_CAP = 3;

// Item 4: one compact-face line per session (tmux group or native codex thread), capped with
// a trailing "+N". A tmux group's own display name is its session label; a codex row has no
// session name field, so it reuses the same 8-char thread-prefix convention ExpandedCard
// already renders (ProjectCard.tsx's own codex row, minus the trailing ellipsis).
// F1: the newest FINITE epoch across a set of timestamps — mirrors statusPillSuffix's own
// non-finite guard (F3), so an unparseable lastEventTs never blocks a later valid one.
function newestFiniteMs(timestamps: (string | null)[]): number | null {
  let best: number | null = null;
  for (const ts of timestamps) {
    if (!ts) continue;
    const ms = Date.parse(ts);
    if (Number.isFinite(ms) && (best === null || ms > best)) best = ms;
  }
  return best;
}

// M1 review F2/F6: the compact ownership-source warning shown beside an affected run/result.
// Same warning tokens as SourceWarning, sized for a line rather than a block.
export function OwnershipUnknownBadge() {
  const t = useTranslations("mission");
  return (
    <span className="rounded border border-warning px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-[.06em] text-warning">
      {t("board.ownershipUnknown")}
    </span>
  );
}

// One line per in-flight headless run (builder/reviewer — e.g. several parallel Codex
// reviews), rendered next to the tmux/codex session rows in both SessionLines (compact) and
// the expanded sessions section: stage · runtime · running · elapsed minutes. Shared so the
// two never drift on format.
// M3a: every recorded in-flight/finished run context opens the matching history scope.
export function ExecutionHistoryLink({ runId, destination }: { runId: string; destination: string }) {
  const t = useTranslations("mission");
  const params = new URLSearchParams({ project: destination, run: runId, period: "all" });
  return <a href={`/executions?${params.toString()}`} className="font-semibold text-brand">{t("executionsLink")}</a>;
}

export function ActiveRunLine({ run, destination }: { run: MissionActiveRunSummary; destination: string }) {
  const t = useTranslations("mission");
  const minutes = run.startedAt ? elapsedMinutesSince(run.startedAt, Date.now()) : null;
  return (
    <div className="truncate font-mono text-[11px] text-muted">
      {t("expanded.sessionLineNoRole", { name: run.stage ? t(`stages.${run.stage}`) : "", runtime: run.runtime ?? "?", state: t("activity.running") })}
      {minutes !== null ? t("pill.elapsed", { minutes }) : null}
      {run.destinationProject ? <> · {t("board.destination", { project: run.destinationProject })}</> : null}
      {run.ownershipUnknown ? <> · <OwnershipUnknownBadge /></> : null}
      {destination ? <> · <ExecutionHistoryLink runId={run.runId} destination={destination} /></> : null}
      {destination && run.runId ? <> · <Link to={outputUrl({ project: destination, run: run.runId })} state={{ from: "/" }} className="font-semibold text-brand">{t("actions.liveOutput")}</Link></> : null}
    </div>
  );
}

export function SessionLines({ sessions, activeRuns, builder, destination }: { sessions: MissionCard["sessions"]; activeRuns: MissionCard["activeRuns"]; builder: string; destination: string }) {
  const t = useTranslations("mission");
  const runs = activeRuns ?? [];
  if (sessions.length === 0 && runs.length === 0) return null;
  const visible = sessions.slice(0, SESSION_LINES_CAP);
  const hidden = sessions.length - visible.length;
  return (
    <div className="flex flex-col gap-0.5">
      {visible.map((s) => {
        if (s.transport === "codex") {
          const ms = newestFiniteMs([s.lastEventTs]);
          return (
            <div key={`codex-${s.threadId}`} className="truncate font-mono text-[11px] text-muted">
              {t("expanded.sessionLineNoRole", { name: `${t("codexSession")} ${s.threadId.slice(0, 8)}`, runtime: "codex", state: t(`states.${s.state}`) })}
              {ms !== null ? <> · <RelativeTime epochMs={ms} /></> : null}
            </div>
          );
        }
        const p0 = s.panes[0];
        // F2: the session line's state is the WORST across every pane, not just the first.
        const state = worstPaneState(s.panes);
        // F1: same for the timestamp — the newest pane wins, not always the first.
        const ms = newestFiniteMs(s.panes.map((p) => p.lastEventTs));
        // Session-runtime-label fix: the PANE's own harness, not the project-level card.builder
        // (which names the project's assigned build runtime, e.g. "codex", and can legitimately
        // differ from whoever's actually sitting in this tmux pane). Falls back to card.builder
        // only when the pane's runtime can't be derived (session-registration-only pane).
        const runtime = p0.runtime && p0.runtime !== "unknown" ? p0.runtime : builder;
        return (
          <div key={`${p0.pane}:${p0.tmuxIncarnation}`} className="truncate font-mono text-[11px] text-muted">
            {t("expanded.sessionLine", { name: s.session, runtime, role: t(`roles.${p0.role}`), state: t(`states.${state}`) })}
            {ms !== null ? <> · <RelativeTime epochMs={ms} /></> : null}
          </div>
        );
      })}
      {runs.map((run) => <ActiveRunLine key={run.runId} run={run} destination={run.destinationProject ?? destination} />)}
      {hidden > 0 ? <span className="text-[11px] text-muted">+{hidden}</span> : null}
    </div>
  );
}

const RUNTIME_AVATAR: Record<string, { letter: string; cls: string }> = {
  claude: { letter: "C", cls: "bg-brand" }, "claude-code": { letter: "C", cls: "bg-brand" },
  codex: { letter: "X", cls: "bg-info" }, opencode: { letter: "O", cls: "bg-muted" },
  agy: { letter: "A", cls: "bg-accent" },
};

export function RuntimeAvatar({ builder }: { builder: string }) {
  const entry = RUNTIME_AVATAR[builder.toLowerCase()];
  if (!entry) return null;
  return <span className={`flex h-4 w-4 flex-none items-center justify-center rounded-sm text-[9px] font-bold text-ink ${entry.cls}`}>{entry.letter}</span>;
}

// M2 factual labels only: known GitHub review/merge states are shown as facts; the unknown
// sentinels get explicit copy, never an implied approval or merge permission.
export function prReviewLabel(t: (key: string) => string, value: string | undefined): string | null {
  if (value === "APPROVED") return t("prFields.reviewApproved");
  if (value === "CHANGES_REQUESTED") return t("prFields.reviewChanges");
  if (value === "REVIEW_REQUIRED") return t("prFields.reviewRequired");
  if (value === "unknown/not reported") return t("prFields.reviewUnknown");
  return null;
}

export function prMergeLabel(t: (key: string) => string, value: string | undefined): string | null {
  switch (value) {
    case "CLEAN": return t("prFields.mergeCLEAN");
    case "BLOCKED": return t("prFields.mergeBLOCKED");
    case "BEHIND": return t("prFields.mergeBEHIND");
    case "DIRTY": return t("prFields.mergeDIRTY");
    case "DRAFT": return t("prFields.mergeDRAFT");
    case "HAS_HOOKS": return t("prFields.mergeHAS_HOOKS");
    case "UNSTABLE": return t("prFields.mergeUNSTABLE");
    case "UNKNOWN":
    case "unknown": return t("prFields.mergeUNKNOWN");
    default: return null;
  }
}

// The PR + CI line, shared by the plain card footer and the group header (spec §7.1, §12).
export function PrSummary({ pr, githubEnabled }: { pr: MissionCardPr; githubEnabled: boolean }) {
  const t = useTranslations("mission");
  if (!githubEnabled) return null;
  if (pr.status === "ok" && pr.newest) {
    const review = prReviewLabel((key) => t(key), pr.newest.reviewDecision);
    const merge = prMergeLabel((key) => t(key), pr.newest.mergeStateStatus);
    return (
      <span className="flex min-w-0 flex-wrap items-center gap-1.5">
        <GitPullRequest className="h-3.5 w-3.5 flex-none" />
        PR #{pr.newest.number} · {t(`card.ci.${pr.newest.ci}`)}
        {pr.newest.isDraft ? <> · {t("prFields.draft")}</> : null}
        {pr.newest.author ? <> · {pr.newest.author === "unknown author" ? t("prFields.authorUnknown") : `@${pr.newest.author}`}</> : null}
        {review ? <> · {review}</> : null}
        {merge ? <> · {merge}</> : null}
        {pr.count > 1 ? ` ${t(pr.truncated ? "prMoreTruncated" : "prMore", { count: pr.count - 1 })}` : ""}
      </span>
    );
  }
  if (pr.status === "loading" || pr.status === "unknown") return <span className="h-3.5 w-20 animate-pulse rounded bg-surface-2" />;
  if (pr.status === "error") return <span className="text-warning">{t("prUnavailable")}</span>;
  return null;
}

// `rootAttrs`: group mode stamps the card's own data-card-key / grid span here, because the card
// is a direct child of the board entry's cards container (no wrapper element of its own).
const HEARTBEAT_STROKE: Record<MissionState, string> = {
  "needs-you": "stroke-danger", stuck: "stroke-warning", working: "stroke-accent",
  waiting: "stroke-info", idle: "stroke-muted", unknown: "stroke-muted",
};

export function Heartbeat({ minutes, headline }: { minutes: number[]; headline: MissionState }) {
  const path = heartbeatPath(minutes);
  return (
    <div data-testid="heartbeat" className="min-w-0 flex-1" aria-hidden>
      <svg viewBox="0 0 200 26" className="h-4 w-full" preserveAspectRatio="none">
        <path
          d={path} fill="none" strokeWidth="2" pathLength={1}
          className={`${HEARTBEAT_STROKE[headline]} ${headline === "working" ? "hb-draw" : ""}`}
        />
      </svg>
    </div>
  );
}

// Plan review round 1 F4: the pure bucket→patch mapping, factored out so it has its own
// test with no DOM/click involved ("pure handler tests, no jsdom") — a hidden management
// row's one recovery action is unhide; an autoHidden row's is pin (there is no `hidden_at`
// to clear there, since the visibility ladder — mission.ts — only reaches "autoHidden" for
// an unpinned, un-hidden card, spec §10).
export function bucketPrefsPatch(bucket: "hidden" | "autoHidden"): { hidden?: boolean; pinned?: boolean } {
  return bucket === "hidden" ? { hidden: false } : { pinned: true };
}

const MENU_ITEM = "rounded px-2 py-1.5 text-left text-[12px] font-medium text-body-ink hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50";

// Item 1 (mobile hide/pin UX): the header's own "···" trigger + dropdown, replacing the old
// two-icon pair — pure/stateless so its markup has a direct, no-jsdom renderToStaticMarkup
// test, same split as PendingActionButtons above. the
// trigger drops its border and shrinks from a bordered 44px box to a plain 32px (h-8/w-8)
// icon-only square, `text-muted` → `hover:text-ink` — still a comfortable tap target (the box
// is well past the 16px icon it centers), just visually lighter. Both items always render,
// labels only swap per state (pinned/hidden). `pending`/`error` (item 2) drive aria-busy/
// disabled and the failure text; PrefsButtons owns that state and passes it down.
// Bug fix (card-hidden-menu): the hide label used to read `prefs.hiddenAt !== null` directly.
// mission.ts's visibility ladder clears the effective hidden state on new activity WITHOUT
// clearing the stored `hiddenAt` — a card that auto-returns still carries a non-null
// `hiddenAt`, so the raw check kept showing "Show" on an already-visible card. `hidden` is
// the caller's `card.visibility === "hidden"` — the same predicate the board itself uses to
// decide whether the card is shown — so the menu can never disagree with the board.
export function PrefsMenu({
  prefs, hidden, pending, error, onPin, onHide,
}: { prefs: MissionCard["prefs"]; hidden: boolean; pending: boolean; error: string | null; onPin?: () => void; onHide: () => void }) {
  const t = useTranslations("mission");
  return (
    <details className="relative flex-none">
      <summary
        aria-label={t("actions.more")}
        className="flex h-8 w-8 list-none items-center justify-center rounded text-muted transition-colors hover:text-ink [&::-webkit-details-marker]:hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <MoreHorizontal className="h-4 w-4" aria-hidden />
      </summary>
      <div aria-busy={pending} className={`absolute right-0 z-10 mt-1 flex w-36 flex-col gap-1 rounded-md border border-line bg-surface p-1.5 shadow-lg ${pending ? "opacity-60" : ""}`}>
        {onPin ? <button type="button" disabled={pending} className={MENU_ITEM} onClick={(e) => { e.stopPropagation(); onPin(); }}>
          {prefs.pinned ? t("actions.unpin") : t("actions.pin")}
        </button> : null}
        <button type="button" disabled={pending} className={MENU_ITEM} onClick={(e) => { e.stopPropagation(); onHide(); }}>
          {hidden ? t("actions.show") : t("actions.hide")}
        </button>
        {error ? <span className="text-[10px] text-danger">{t("actions.actionFailed", { error })}</span> : null}
      </div>
    </details>
  );
}

// Exported (round 1 F4): Task 8 reuses this same component, unchanged, inside
// `ProjectsColumn.tsx`'s hidden/autoHidden management rows via the `bucket` prop — one
// component, three contexts, instead of duplicating button markup per bucket.
// Item 2 (optimistic hide/pin): owns the pending/error state and drives postPrefsPatch
// (src/lib/prefsAction.ts), which patches the hub query cache immediately, POSTs, then
// invalidates (success) or rolls back (failure) — reusing this file's own actionError-paragraph
// pattern for the failure surface (ProjectCard.runAction below) rather than the kanban board's
// heavier WriteGuidance machinery, which exists for Linear's richer write-conflict states that
// don't apply to a boolean prefs flag.
export function PrefsButtons({ dir, prefs, bucket, visibility, hideOnly = false }: { dir: string; prefs: MissionCard["prefs"]; bucket?: "hidden" | "autoHidden"; visibility?: MissionCard["visibility"]; hideOnly?: boolean }) {
  const t = useTranslations("mission");
  const prefsMutation = useProjectPrefsMutation(dir);
  const pending = prefsMutation.isPending;
  const error = prefsMutation.isError
    ? (prefsMutation.error instanceof Error ? prefsMutation.error.message : String(prefsMutation.error))
    : null;

  function act(patch: { pinned?: boolean; hidden?: boolean }) {
    if (pending) return; // guard against double clicks while a request is in flight
    prefsMutation.mutate(patch);
  }

  if (bucket) {
    return (
      <div className="flex flex-col items-end gap-1">
        <button
          type="button" aria-busy={pending} disabled={pending}
          className={`rounded border border-line-strong px-1.5 py-0.5 text-[10.5px] font-semibold text-body-ink disabled:cursor-not-allowed ${pending ? "opacity-60" : ""}`}
          onClick={(e) => { e.stopPropagation(); void act(bucketPrefsPatch(bucket)); }}
        >
          {t(bucket === "hidden" ? "actions.show" : "actions.pin")}
        </button>
        {error ? <span className="text-[10px] text-danger">{t("actions.actionFailed", { error })}</span> : null}
      </div>
    );
  }
  const hidden = visibility === "hidden";
  return (
    <PrefsMenu
      prefs={prefs} hidden={hidden} pending={pending} error={error}
      onPin={hideOnly ? undefined : () => void act({ pinned: !prefs.pinned })}
      onHide={() => void act({ hidden: !hidden })}
    />
  );
}

export function LastRecord({ card }: { card: MissionCard }) {
  const t = useTranslations("mission");
  const updatedMs = Date.parse(card.updated);

  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-[11px] font-bold uppercase tracking-[.08em] text-muted">{t("activity.lastRecord")}</h3>
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
        <span className="flex min-w-0 max-w-full flex-wrap items-center gap-3">
          <span>{t(`stages.${card.stage}`)}</span>
          {card.branch ? (
            <span className="flex min-w-0 max-w-full items-center gap-1">
              <GitBranch className="h-3.5 w-3.5 flex-none" aria-hidden />
              <span className="min-w-0 [overflow-wrap:anywhere]">{card.branch}</span>
            </span>
          ) : null}
          {card.builder ? <span className="flex items-center gap-1"><Bot className="h-3.5 w-3.5" aria-hidden />{card.builder}</span> : null}
        </span>
        {Number.isFinite(updatedMs) ? (
          <span className="flex flex-none items-center gap-1.5"><Clock3 className="h-3.5 w-3.5" aria-hidden /><RelativeTime epochMs={updatedMs} /></span>
        ) : null}
      </div>
      {card.freshnessCount !== null && card.freshnessCount > 0 ? (
        <div className={`flex items-center gap-1.5 text-xs ${card.freshnessWarning ? "font-semibold text-warning" : "text-muted"}`}>
          <Hourglass className="h-3.5 w-3.5" aria-hidden />
          {t("freshness", { count: card.freshnessCount })}
        </div>
      ) : null}
      {card.now ? <p className="min-w-0 max-w-full [overflow-wrap:anywhere] text-[12.5px] italic text-body-ink">&ldquo;{card.now}&rdquo;</p> : null}
    </div>
  );
}

export function LastRunLine({ card, run = card.lastRun }: { card: MissionCard; run?: MissionLastRun | null }) {
  const t = useTranslations("mission");
  const lastRun = run;
  if (!lastRun) return null;
  const showReportProblem = lastRun.contractStatus === "missing" || lastRun.contractStatus === "invalid";
  return (
    // `gap-x-2` (not `gap-2`, which also adds row-gap on wrap) — outcome ·
    // model · report link read as one line; wrapping only kicks in on true overflow.
    <div className={`flex flex-wrap items-center gap-x-2 text-xs ${LAST_RUN_TONE_CLASS[lastRun.tone]}`}>
      <span className="font-semibold">{t(`lastRun.${lastRun.labelKey}`)}</span>
      {lastRun.labelKey === "buildOk" && lastRun.headSha ? (
        <span className="font-mono text-muted">· {lastRun.headSha.slice(0, 7)}</span>
      ) : null}
      {lastRun.destinationProject ? <span className="text-muted">· {t("board.destination", { project: lastRun.destinationProject })}</span> : null}
      {lastRun.ownershipUnknown ? <OwnershipUnknownBadge /> : null}
      {lastRun.stage || lastRun.diagnostic ? (
        <span className="text-muted">
          · {lastRun.stage ? t(`lastRun.stage.${lastRun.stage}`) : null} — {lastRun.diagnostic ?? t("lastRun.noCause")}
        </span>
      ) : null}
      {worstFinding(lastRun.findings) ? (
        <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase ${FINDING_SEVERITY_CLASS[worstFinding(lastRun.findings)!.severity]}`}>
          {worstFinding(lastRun.findings)!.count} {t(`lastRun.severity.${worstFinding(lastRun.findings)!.severity}`)}
        </span>
      ) : null}
      {showReportProblem ? <span className="text-muted">{t("lastRun.reportProblem", { status: lastRun.contractStatus })}</span> : null}
      {lastRun.runtimeModel ? (
        <span className="flex items-center gap-1 text-muted">
          <Bot className="h-3.5 w-3.5" aria-hidden />
          {lastRun.runtimeModel}
          {/* Plan review round 1 F5: profileName is builder-only (spec §11/AC12) — gating on
              role here, not just presence, since a stored row can carry a stale value. */}
          {lastRun.profileName && lastRun.role === "builder" ? <span>· {lastRun.profileName}</span> : null}
        </span>
      ) : null}
      {lastRun.reportRel ? (
        <a href={`/files?${serializeFileSelection(new URLSearchParams(), { root: "repos", rel: artifactRelForRun(card, lastRun, lastRun.reportRel) }).toString()}`} className="font-semibold text-brand">
          {t("expanded.openReport")}
        </a>
      ) : null}
      {lastRun.targetRel ? (
        <a href={`/files?${serializeFileSelection(new URLSearchParams(), { root: "repos", rel: artifactRelForRun(card, lastRun, lastRun.targetRel) }).toString()}`} className="font-semibold text-brand">
          {t("expanded.openDocument")}
        </a>
      ) : null}
      {lastRun.runId && (lastRun.kind === "build" || lastRun.kind === "diff") ? (
        <Link
          to={diffUrl({ project: lastRun.destinationProject ?? card.dir, run: lastRun.runId })}
          state={{ from: "/" }}
          className="font-semibold text-brand"
        >
          {t("actions.viewDiff")}
        </Link>
      ) : null}
      {lastRun.runId ? <ExecutionHistoryLink runId={lastRun.runId} destination={lastRun.destinationProject ?? card.dir} /> : null}
      {lastRun.runId ? (
        <Link
          to={outputUrl({ project: lastRun.destinationProject ?? card.dir, run: lastRun.runId })}
          state={{ from: "/" }}
          className="font-semibold text-brand"
        >
          {t("actions.viewOutput")}
        </Link>
      ) : null}
    </div>
  );
}

// Item 5: the stuck/needs-you headlines get a free-precedence "last" line instead of
// LastRunLine — every other headline is unaffected.
export function LastLine({ card }: { card: MissionCard }) {
  const t = useTranslations("mission");
  const nowMs = Date.now();
  if (card.headline === "stuck") {
    const line = stuckLine(card, nowMs);
    if (!line) return null;
    return <span className="text-xs text-muted">{line.key === "stuckLine" ? t("expanded.stuckLine", { declared: line.declared, elapsed: line.elapsed }) : t("expanded.stuckLineFallback", { elapsed: line.elapsed })}</span>;
  }
  if (card.headline === "needs-you" && card.gate === "awaiting-approval") {
    const line = gateWaitingLine(card, nowMs);
    if (!line) return null;
    return <span className="text-xs text-muted">{t("expanded.gateWaitingLine", { elapsed: line.elapsed })}</span>;
  }
  return <LastRunLine card={card} />;
}
