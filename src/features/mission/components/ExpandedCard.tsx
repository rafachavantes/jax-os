"use client";

import { Link } from "react-router";
import { ChevronRight } from "lucide-react";
import { useTranslations } from "use-intl";
import { liveSessions, physicalSessionPanes, type MissionCard } from "@/lib/mission";
import { RelativeTime } from "@/components/RelativeTime";
import { TimelineEntryText } from "@/components/mission/TimelineEntryText";
import { ActiveRunLine, LastRecord } from "./CardMetadata";
import { DispatchForm } from "./DispatchForm";
import { FreeformForm, GenericQuestionForm } from "./QuestionForms";
import { STATE_STYLES, cardAccessHref, paneAccessHref } from "./cardStyles";
import type { PendingUiAction } from "./PendingActions";

export function ExpandedCard({
  card, action, busy, ttydEnabled = true, onAction,
}: { card: MissionCard; action: PendingUiAction; busy: boolean; ttydEnabled?: boolean; onAction: (url: string, body: unknown) => void }) {
  const t = useTranslations("mission");
  const scoped = card.scope !== undefined;
  const unlinked = card.scope?.kind === "unlinked";
  const accessHref = cardAccessHref(card);

  return (
    <div className="flex flex-col gap-4 border-t border-line-subtle pt-[15px]">
      {!scoped ? <LastRecord card={card} /> : null}
      {unlinked ? null : (
      <section className="flex flex-col gap-2">
        <h3 className="text-[11px] font-bold uppercase tracking-[.08em] text-muted">{t("expanded.sessions")}</h3>
        {!card.hubReady ? (
          <span className="text-[12.5px] text-muted">{t("expanded.unknown")}</span>
        ) : liveSessions(card.sessions).length === 0 && (card.activeRuns ?? []).length === 0 ? (
          <span className="text-[12.5px] text-muted">{t("expanded.noSessions")}</span>
        ) : (
          <>
          {liveSessions(card.sessions).map((s) => {
            // native Codex rows have no pane — no tmux action, no fabricated pane id.
            // Key tmux groups by the first pane+incarnation, not the display label (mission.ts
            // Finding 2); key native rows by threadId.
            if (s.transport === "codex") {
              const paneStyles = STATE_STYLES[s.state];
              const terminalPane = physicalSessionPanes(s)[0];
              const href = terminalPane ? paneAccessHref(card, terminalPane) : null;
              return (
                <div key={`codex-${s.threadId}`} className="flex flex-col gap-1">
                  <span className="flex items-center gap-1.5 text-[12.5px] font-semibold text-body-ink">
                    <ChevronRight className="h-3.5 w-3.5 text-muted" />
                    {t("codexSession")}
                  </span>
                  <div className="flex items-center gap-2.5 pl-5 text-[12.5px]">
                    <span className="font-mono text-muted" title={s.threadId}>{s.threadId.slice(0, 8)}…</span>
                    <span className={`rounded-full border px-2 py-0.5 text-[10.5px] font-semibold ${paneStyles.tag}`}>{t(`states.${s.state}`)}</span>
                    {terminalPane ? <span className="font-mono text-muted">{terminalPane.tmuxSession}</span> : null}
                    {s.subagentCount > 0 ? <span className="text-[10.5px] text-muted">{t("expanded.subagentSuffix", { count: s.subagentCount })}</span> : null}
                    {s.lastEventTs ? (
                      <span className="ml-auto flex-none text-[11px] text-muted"><RelativeTime epochMs={Date.parse(s.lastEventTs)} /></span>
                    ) : null}
                    {ttydEnabled && href ? (
                      <Link to={href} className="flex-none rounded border border-line-strong px-1.5 py-0.5 text-[10.5px] font-semibold text-body-ink">
                        {t("expanded.openInTmux")}
                      </Link>
                    ) : null}
                  </div>
                </div>
              );
            }
            return (
            <div key={`${s.panes[0].pane}:${s.panes[0].tmuxIncarnation}`} className="flex flex-col gap-1">
              <span className="flex items-center gap-1.5 text-[12.5px] font-semibold text-body-ink">
                <ChevronRight className="h-3.5 w-3.5 text-muted" />
                {s.session}
              </span>
              {s.panes.map((p) => {
                const paneStyles = STATE_STYLES[p.state];
                const paneMs = p.lastEventTs ? Date.parse(p.lastEventTs) : NaN;
                const href = paneAccessHref(card, p);
                return (
                  <div key={`${p.pane}:${p.tmuxIncarnation}`} className="flex items-center gap-2.5 pl-5 text-[12.5px]">
                    <span className="font-mono text-muted">{p.pane}</span>
                    <span className="text-muted">{t(`roles.${p.role}`)}</span>
                    <span className={`rounded-full border px-2 py-0.5 text-[10.5px] font-semibold ${paneStyles.tag}`}>{t(`states.${p.state}`)}</span>
                    {p.subagentCount > 0 ? <span className="text-[10.5px] text-muted">{t("expanded.subagentSuffix", { count: p.subagentCount })}</span> : null}
                    {Number.isFinite(paneMs) ? (
                      <span className="ml-auto flex-none text-[11px] text-muted"><RelativeTime epochMs={paneMs} /></span>
                    ) : null}
                    {!ttydEnabled ? null : href ? (
                      <Link to={href} className="flex-none rounded border border-line-strong px-1.5 py-0.5 text-[10.5px] font-semibold text-body-ink">
                        {t("expanded.openInTmux")}
                      </Link>
                    ) : (
                      <span className="flex-none text-[10.5px] text-muted">{t("expanded.openUnavailable")}</span>
                    )}
                  </div>
                );
              })}
            </div>
            );
          })}
          {(card.activeRuns ?? []).map((run) => <ActiveRunLine key={run.runId} run={run} destination={run.destinationProject ?? card.dir} />)}
          </>
        )}
      </section>
      )}

      <section className="flex flex-col gap-2">
        <h3 className="text-[11px] font-bold uppercase tracking-[.08em] text-muted">{t("expanded.pendingQuestion")}</h3>
        {!card.hubReady ? (
          <span className="text-[12.5px] text-muted">{t("expanded.unknown")}</span>
        ) : card.pendingQuestions.length === 0 && action?.kind !== "freeform" ? (
          <span className="text-[12.5px] text-muted">{t("expanded.noPendingQuestion")}</span>
        ) : (
          <>
            {/* round-1 F8: only pendingQuestions[0] — the same pane pendingUiAction already
                targets — gets a detail block here. Any other pane's pending question is reachable
                only via its own tmux link in the Sessions section above; no second detail block,
                no second action row (spec §9). */}
            {card.pendingQuestions[0] ? (
              <div key={card.pendingQuestions[0].eventId} className="flex flex-col gap-2 rounded-md border border-danger bg-danger-soft px-3 py-2.5">
                <span className="font-mono text-[11px] text-muted">{card.pendingQuestions[0].pane}</span>
                {card.pendingQuestions[0].questions.map((sub, i) => (
                  <div key={i} className="flex flex-col gap-1.5">
                    <span className="text-[12.5px] text-body-ink">{sub.question}</span>
                    <span className="text-[11px] text-muted">{sub.multiSelect ? t("expanded.multiSelect") : null}</span>
                  </div>
                ))}
                {card.pendingQuestions[0].answerable === false ? (
                  <span className="block text-[11px] text-danger">{t("actions.questionFromEarlierSession")}</span>
                ) : action?.kind === "generic" && !(action.pendingQuestion.questions.length === 1 && !action.pendingQuestion.questions[0].multiSelect) ? (
                  <GenericQuestionForm key={action.pendingQuestion.eventId} pendingQuestion={action.pendingQuestion} busy={busy} onAction={onAction} />
                ) : null}
                <span className="text-[11px] text-muted">
                  {t("expanded.answerHint")}
                  {ttydEnabled ? (
                    <>{" "}
                      {accessHref ? (
                        <Link to={accessHref} className="font-semibold text-brand">{t("expanded.openInTmux")}</Link>
                      ) : (
                        <span className="font-semibold text-muted">{t("expanded.openUnavailable")}</span>
                      )}
                    </>
                  ) : null}
                </span>
              </div>
            ) : null}
            {action?.kind === "freeform" ? <FreeformForm key={action.eventId} eventId={action.eventId} answerable={action.answerable} busy={busy} onAction={onAction} /> : null}
          </>
        )}
      </section>

      {!scoped && (card.headline === "idle" || card.headline === "stuck") ? <DispatchForm card={card} busy={busy} onAction={onAction} /> : null}

      <section className="flex flex-col gap-1.5">
        <h3 className="text-[11px] font-bold uppercase tracking-[.08em] text-muted">{t("expanded.timeline")}</h3>
        {!scoped && card.loopSummary && (card.loopSummary.buildCount > 0 || card.loopSummary.diffCount > 0 || card.loopSummary.specCount > 0 || card.loopSummary.planCount > 0) ? (
          <span className="text-[11px] text-muted">
            {t("expanded.loopSummary", { specCount: card.loopSummary.specCount, planCount: card.loopSummary.planCount,
              buildCount: card.loopSummary.buildCount, diffCount: card.loopSummary.diffCount, rounds: card.loopSummary.rounds })}
            {card.loopSummary.wallDays !== null
              ? ` · ${t("expanded.loopWallTime", { days: Math.round(card.loopSummary.wallDays) })}` : ""}
          </span>
        ) : null}
        {!card.hubReady ? (
          <span className="text-[12.5px] text-muted">{t("expanded.unknown")}</span>
        ) : card.timeline.length === 0 ? (
          <span className="text-[12.5px] text-muted">{t("expanded.noTimeline")}</span>
        ) : (
          <ul className="flex flex-col gap-1 font-mono text-[11.5px] text-muted">
            {card.timeline.map((e, i) => {
              const ms = Date.parse(e.ts);
              return (
                <li key={i} className="flex items-center gap-2.5">
                  {Number.isFinite(ms) ? <RelativeTime epochMs={ms} /> : e.ts}
                  <TimelineEntryText entry={e} />
                </li>
              );
            })}
          </ul>
        )}
      </section>

      {!scoped ? (
        <section className="flex flex-col gap-1.5">
          <div className="flex items-center gap-2">
            <h3 className="text-[11px] font-bold uppercase tracking-[.08em] text-muted">{t("expanded.residuals")}</h3>
            {card.residuals.length > 0 ? <span className="text-[11px] text-muted">{card.residuals.length}</span> : null}
          </div>
          {card.residuals.length === 0 ? (
            <span className="text-[12.5px] text-muted">{t("expanded.noResiduals")}</span>
          ) : (
            <ul className="flex flex-col gap-1 text-[12.5px] text-body-ink">
              {card.residuals.map((r, i) => <li key={i}>• {r}</li>)}
            </ul>
          )}
        </section>
      ) : null}

      {typeof card.retainedWorktrees === "number" && card.retainedWorktrees > 0 ? (
        <section className="flex flex-col gap-1.5">
          <div className="flex items-center gap-2">
            <h3 className="text-[11px] font-bold uppercase tracking-[.08em] text-muted">{t("expanded.retainedWorktrees")}</h3>
            <span className="text-[11px] text-muted">{card.retainedWorktrees}</span>
          </div>
        </section>
      ) : null}
    </div>
  );
}
