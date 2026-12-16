"use client";

import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Bot, ChevronDown, ChevronRight, Clock3, File, FolderGit2, GitBranch, Hourglass } from "lucide-react";
import { useTranslations } from "use-intl";
import {
  answerEventId, cardKey, liveSessions, PIPELINE_STAGES, postWorkflowAction, sessionDisplay, stageDotIndex, statusPillSuffix,
  type MissionCard,
} from "@/lib/mission";
import { settleAnswer, useAnswerDraftStore } from "@/components/mission/AnswerDrafts";
import { useGeneralSettings } from "@/lib/settingsQuery";
import { HUB_QUERY_KEY } from "@/lib/prefsAction";
import { RelativeTime } from "@/components/RelativeTime";
import { ActiveRunLine, Heartbeat, LastLine, LastRunLine, PrefsButtons, PrSummary, RuntimeAvatar, SessionLines } from "./CardMetadata";
import { ActionRow, actionEventId, pendingUiAction } from "./PendingActions";
import { ExpandedCard } from "./ExpandedCard";
import { BORDER_CLASS, STATE_STYLES } from "./cardStyles";

export function ProjectCard({ card, issues, expanded, onToggle, rootAttrs }: { card: MissionCard; issues?: number; expanded: boolean; onToggle: () => void; rootAttrs?: { "data-card-key": string; className: string } }) {
  const t = useTranslations("mission");
  const queryClient = useQueryClient();
  const { data: settings } = useGeneralSettings();
  // F1/F3 (diff review e52d9e6dc555): loading/error settings keep the pre-fetch assumed-enabled
  // behavior — only an explicit ok:true with github off suppresses the PR section.
  const githubEnabled = settings?.ok === true ? settings.data.integrations.github : true;
  // Fail-open: only an explicit integrations.ttyd === false removes tmux affordances.
  const ttydEnabled = settings?.ok === true ? settings.data?.integrations?.ttyd !== false : true;
  const styles = STATE_STYLES[card.headline];
  const sessionScope = card.scope?.kind === "session" ? card.scope : null;
  const unlinkedScope = card.scope?.kind === "unlinked";
  const scoped = card.scope !== undefined;
  const display = sessionScope ? sessionDisplay(sessionScope) : null;
  const location = sessionScope
    ? sessionScope.panes.length > 0
      ? t("board.location", { session: sessionScope.tmuxSessions.join(", "), pane: sessionScope.panes.join(" ") })
      : sessionScope.transport === "codex" ? t("codexSession") : null
    : null;
  const startedMs = card.activeRun?.startedAt ? Date.parse(card.activeRun.startedAt) : NaN;
  const actionMutation = useMutation({
    mutationFn: ({ url, body }: { url: string; body: unknown }) => postWorkflowAction<unknown>(url, body),
  });
  const busy = actionMutation.isPending;
  const [actionError, setActionError] = useState<string | null>(null);
  // merge-button-hide fix: the eventId of the last answer POST that succeeded — compared against
  // actionEventId(action) below, so the confirmation only shows for the question it actually
  // answered and clears itself once the hub poll moves the card on to something else.
  const [answeredEventId, setAnsweredEventId] = useState<number | null>(null);
  const drafts = useAnswerDraftStore();
  const action = pendingUiAction(card, undefined, t);
  const answered = answeredEventId !== null && answeredEventId === actionEventId(action);
  // an all-zero heartbeat means nothing has been recorded yet — render no
  // block at all rather than a near-zero-height sparkline that reads as a dashed line.
  const hasHeartbeat = card.heartbeat.some((n) => n > 0);
  const pillSuffix = statusPillSuffix(card, Date.now());

  async function runAction(url: string, body: unknown) {
    setActionError(null);
    const result = await actionMutation.mutateAsync({ url, body });
    settleAnswer(drafts, result.ok, body);
    if (!result.ok) { setActionError(result.error); return; }
    const eventId = answerEventId(body);
    if (eventId !== null) setAnsweredEventId(eventId);
    void queryClient.invalidateQueries({ queryKey: HUB_QUERY_KEY, exact: true });
  }

  return (
    <div data-card-key={rootAttrs?.["data-card-key"]} className={`relative flex min-w-0 w-full flex-col gap-2.5 rounded-lg border bg-surface px-5 py-[18px] ${BORDER_CLASS[card.headline]}${unlinkedScope ? " border-dashed" : ""}${rootAttrs ? ` ${rootAttrs.className}` : ""}`}>
      {/* header — clicking the expand toggle expands the card in place (§2.3), no navigation.
          F4 (diff review): the toggle is its own <button>, a sibling of the "···" menu's
          buttons — not their ancestor — so no interactive control ever nests inside another.
          Row 1 icon + name (the toggle button, `flex-1`
          so it grows to fill the row and pushes the following siblings to the right edge) then
          the "···" menu trigger + chevron, all inline. Row 2: stage word + pipeline dots +
          status pill, inline on one line (data-testid="card-stage-row") — no more dedicated
          row for the pill (round 1's `card-status-row`, dropped after visual review). */}
      {sessionScope ? (
        <div data-testid="card-header-row" className="flex min-w-0 items-center gap-3 text-left">
          <button type="button" onClick={onToggle} aria-expanded={expanded} className="flex min-w-0 flex-1 items-center gap-3 text-left">
            <RuntimeAvatar builder={sessionScope.transport === "codex" ? "codex" : sessionScope.runtime} />
            <span className="min-w-0 flex-1 truncate text-[15px] font-semibold text-ink">
              {/* A lone session card is titled by its project; the session name rides along muted. */}
              {card.projectContext ? <>{card.name}<span className="ml-1.5 text-[12px] font-normal text-muted">{display!.text ?? t("board.newSession")}</span></> : display!.kind === "name" ? (
                <>
                  {display!.text}
                  {sessionScope.sessionId ? <span className="ml-1.5 font-mono text-[10.5px] font-normal text-muted" title={sessionScope.sessionId}>{sessionScope.sessionId.slice(0, 8)}</span> : null}
                </>
              ) : display!.kind === "short" ? (
                <span className="font-mono" title={sessionScope.sessionId ?? undefined}>{display!.text}</span>
              ) : t("board.newSession")}
            </span>
            {location ? <span className="flex-none truncate font-mono text-[11px] font-normal text-muted">{location}</span> : null}
          </button>
          <PrefsButtons dir={cardKey(card)} prefs={card.prefs} visibility={card.visibility} hideOnly />
          {expanded ? <ChevronDown className="h-4 w-4 flex-none text-muted" /> : <ChevronRight className="h-4 w-4 flex-none text-muted" />}
        </div>
      ) : unlinkedScope ? (
        <div data-testid="card-header-row" className="flex min-w-0 items-center gap-3 text-left">
          <button type="button" onClick={onToggle} aria-expanded={expanded} className="flex min-w-0 flex-1 items-center gap-3 text-left">
            <span className="flex h-9 w-9 flex-none items-center justify-center rounded-md border border-dashed border-line text-muted">
              <Hourglass className="h-[18px] w-[18px]" />
            </span>
            <span className="flex min-w-0 flex-1 flex-col">
              <span className="truncate text-[15px] font-semibold text-ink">{t(card.ownershipUnknown ? "board.unlinkedUnknownTitle" : "board.unlinkedTitle")}</span>
              <span className="truncate text-[11px] text-muted">{t(card.ownershipUnknown ? "board.unlinkedUnknownHint" : "board.unlinkedHint")}</span>
            </span>
          </button>
          {expanded ? <ChevronDown className="h-4 w-4 flex-none text-muted" /> : <ChevronRight className="h-4 w-4 flex-none text-muted" />}
        </div>
      ) : (
        <div data-testid="card-header-row" className="flex min-w-0 items-center gap-3 text-left">
          <button type="button" onClick={onToggle} aria-expanded={expanded} className="flex min-w-0 flex-1 items-center gap-3 text-left">
            <span className="flex h-9 w-9 flex-none items-center justify-center rounded-md bg-brand-soft text-brand">
              <FolderGit2 className="h-[18px] w-[18px]" />
            </span>
            <span className="min-w-0 flex-1 truncate text-[15px] font-semibold text-ink">{card.name}</span>
            {card.flag ? (
              <span className="flex-none rounded-full border border-brand-soft-border bg-brand-soft px-[7px] py-0.5 text-[10px] font-bold uppercase tracking-[.06em] text-brand">
                {card.flag}
              </span>
            ) : null}
          </button>
          <PrefsButtons dir={card.dir} prefs={card.prefs} visibility={card.visibility} />
          {expanded ? <ChevronDown className="h-4 w-4 flex-none text-muted" /> : <ChevronRight className="h-4 w-4 flex-none text-muted" />}
        </div>
      )}
      <div data-testid="card-stage-row" className="flex flex-wrap items-center gap-1.5">
        {!scoped || card.sessionStatus ? (
          <>
            <span className="rounded-full border border-line px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-[.06em] text-muted">{t(`stages.${card.stage}`)}</span>
            <div className="flex items-center gap-1.5" aria-hidden>
              {PIPELINE_STAGES.map((s, i) => (
                <span
                  key={s}
                  // round-2 F2: dedicated test marker — `bg-brand-soft` (the flag pill above) also matches a `/bg-brand/` substring regex.
                  data-active={i === stageDotIndex(card.stage) ? "true" : undefined}
                  className={`h-1.5 w-1.5 rounded-full ${i === stageDotIndex(card.stage) ? "bg-brand" : "bg-surface-3"}`}
                />
              ))}
            </div>
          </>
        ) : null}
        {/* T1: the pill can be as narrow as its container demands (min-w-0/max-w-full) — a
            long "trabalhando · subagente ×1 · 0 min" line truncates inside it instead of
            overflowing the card; `flex-wrap` on the row above lets the whole pill drop to its
            own line first, truncate is the last resort. */}
        <span className={`flex min-w-0 max-w-full flex-none items-center gap-1.5 rounded-full border px-2 py-1 text-[11px] font-semibold ${styles.tag}`}>
          <span className={`h-1.5 w-1.5 flex-none rounded-full ${styles.dot} [animation:jax-pulse_1.6s_infinite]`} />
          <span className="truncate">
            {t(`states.${card.headline}`)}
            {pillSuffix.subagentCount > 0 ? t("pill.subagents", { count: pillSuffix.subagentCount }) : null}
            {pillSuffix.minutes !== null ? t("pill.elapsed", { minutes: pillSuffix.minutes }) : null}
          </span>
        </span>
        {scoped && card.sessionStatus?.branch ? (
          <span className="flex min-w-0 items-center gap-1 text-[11.5px] text-muted">
            <GitBranch className="h-3.5 w-3.5 flex-none" aria-hidden />
            <span className="truncate">{card.sessionStatus.branch}</span>
          </span>
        ) : null}
        {scoped && card.sessionStatus?.now ? (
          <span className="min-w-0 truncate text-[11.5px] italic text-body-ink">&ldquo;{card.sessionStatus.now}&rdquo;</span>
        ) : null}
      </div>

      {/* no icon-column indent below the header — body rows use the card's
          full width from its own left padding. No heartbeat block at all below `md:` (mobile),
          and nothing at all (not even on desktop) when card.heartbeat has no data. */}
      {hasHeartbeat ? (
        <div className="hidden items-center justify-between gap-3 md:flex">
          <Heartbeat minutes={card.heartbeat} headline={card.headline} />
          {card.lastAction ? (
            <span className="flex-none text-[11px] text-muted">
              {t("expanded.lastActionLine", { tool: card.lastAction.tool })} · <RelativeTime epochMs={Date.parse(card.lastAction.ts)} />
            </span>
          ) : null}
        </div>
      ) : null}

      {card.legacyGateField && !scoped ? <span className="text-[11px] italic text-muted">{t("legacyGateHint")}</span> : null}

      {card.activeRun ? (
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
          <span className="flex min-w-0 max-w-full flex-wrap items-center gap-3">
            {card.activeRun.stage ? <span>{t(`stages.${card.activeRun.stage}`)}</span> : null}
            {card.activeRun.target ? (
              <span className="flex min-w-0 max-w-full items-center gap-1">
                {card.activeRun.targetKind === "document" ? <File className="h-3.5 w-3.5 flex-none" aria-hidden /> : null}
                {card.activeRun.targetKind === "branch" ? <GitBranch className="h-3.5 w-3.5 flex-none" aria-hidden /> : null}
                <span className="min-w-0 [overflow-wrap:anywhere]">{card.activeRun.target}</span>
              </span>
            ) : null}
            {card.activeRun.runtime ? <span className="flex items-center gap-1"><Bot className="h-3.5 w-3.5" aria-hidden />{card.activeRun.runtime}</span> : null}
            {card.activeRun.destinationProject ? <span>{t("board.destination", { project: card.activeRun.destinationProject })}</span> : null}
            <span>{t(`activity.${card.activeRun.descriptionKey}`)}</span>
            {card.activeRun.count > 1 ? <span>{t("activity.otherRuns", { count: card.activeRun.count - 1 })}</span> : null}
            {card.activeRun.kind === "build" && card.activeRun.lastStep ? (
              <span className="min-w-0 [overflow-wrap:anywhere]">· {card.activeRun.lastStep}</span>
            ) : null}
          </span>
          {Number.isFinite(startedMs) ? (
            <span className="flex flex-none items-center gap-1.5">
              {t("activity.started")}
              <Clock3 className="h-3.5 w-3.5" aria-hidden />
              <RelativeTime epochMs={startedMs} />
            </span>
          ) : null}
        </div>
      ) : null}
      <div className="flex flex-col gap-1.5">
        {!scoped ? (
          <>
            <SessionLines sessions={liveSessions(card.sessions)} activeRuns={card.activeRuns} builder={card.builder} destination={card.dir} />
            <LastLine card={card} />
          </>
        ) : null}
        {scoped && card.lastRun ? <LastRunLine card={card} /> : null}
        {unlinkedScope ? (card.activeRuns ?? []).map((run) => <ActiveRunLine key={run.runId} run={run} destination={run.destinationProject ?? card.dir} />) : null}
      </div>

      {!scoped ? (<div className="flex flex-wrap items-center gap-4 border-t border-line-subtle pt-[13px] text-xs text-muted">
        {card.builder ? <span className="flex items-center gap-1"><RuntimeAvatar builder={card.builder} />{card.builder}</span> : null}
        {card.branch ? <span className="flex items-center gap-1"><GitBranch className="h-3.5 w-3.5" aria-hidden />{card.branch}</span> : null}
        {typeof issues === "number" ? <span>{t("projects.issueCount", { count: issues })}</span> : null}
        <PrSummary pr={card.pr} githubEnabled={githubEnabled} />
      </div>) : card.projectContext ? (
        // A lone open session: project facts stay reachable as PROJECT context — never
        // as this session's builder/branch. Pin/hide here targets the project (card.dir); the
        // header's own hide targets only this session (cardKey).
        <div data-testid="project-context" className="flex flex-col gap-1.5 border-t border-line-subtle pt-[13px] text-xs text-muted">
          <div className="flex flex-wrap items-center gap-4">
            {typeof issues === "number" ? <span>{t("projects.issueCount", { count: issues })}</span> : null}
            <PrSummary pr={card.pr} githubEnabled={githubEnabled} />
            <PrefsButtons dir={card.dir} prefs={card.projectContext.prefs} visibility={card.visibility} />
          </div>
          {card.projectContext.retainedWorktrees != null ? (
            <span>{t("board.footerNoSession")} · {t("board.footerWorktrees", { count: card.projectContext.retainedWorktrees })}</span>
          ) : null}
          {card.projectContext.lastRun ? (
            <div className="flex flex-col gap-0.5">
              <span className="text-[11px] uppercase tracking-[.06em]">{t("board.projectActivity")}</span>
              <LastRunLine card={card} run={card.projectContext.lastRun} />
            </div>
          ) : null}
        </div>
      ) : null}

      <ActionRow card={card} action={action} busy={busy} answered={answered} expanded={expanded} ttydEnabled={ttydEnabled} onExpand={onToggle} onAction={runAction} />
      {actionError ? <p className="text-[11.5px] text-danger">{t("actions.actionFailed", { error: actionError })}</p> : null}
      {expanded ? <ExpandedCard card={card} action={action} busy={busy} ttydEnabled={ttydEnabled} onAction={runAction} /> : null}
    </div>
  );
}
