"use client";

import { AlertCircle, Flag, GitPullRequest, HelpCircle } from "lucide-react";
import { useTranslations } from "use-intl";
import { Link } from "react-router";
import { sessionAccessHref } from "@/lib/sessionAccess";
import { answerEventId, attentionRespondTarget, boardCardKeyFor, cancelAction, cardKey, confirmCancel, paneAccessSelector, postWorkflowAction, sessionDisplay, stripPresentation, stuckBoardCards, type InboxRow, type Mission, type MissionCard, type MissionPane } from "@/lib/mission";
import { RelativeTime } from "@/components/RelativeTime";
import { SourceWarning } from "./SourceWarning";
import { actionEventId, bareCapsuleStatus, CancelDialog, mergeApprovalDiffHref, pendingUiAction, PendingActionButtons } from "./ProjectCard";
import { useState } from "react";

type Props = {
  mission: Mission;
  onExpand: (dir: string) => void;
  // Fail-open default: only an explicit integrations.ttyd === false removes tmux links.
  ttydEnabled?: boolean;
};

// M3b: the row's own live tmux pane AND the event it names, with its proven harness identity, is
// the ONLY terminal target — never a display session string, never a superseded/foreign event on a
// reused pane. A question row has no incarnation of its own: only the pane's CURRENT pending
// question with the same event proves ownership. Missing, unanswerable or ambiguous ownership
// yields no link (the caller keeps generic sessions navigation).
type InboxOwnerRow =
  | { kind: "question"; pane: string; eventId: number }
  | { kind: "attention"; pane: string; tmuxIncarnation: string; capsuleEventId: number | null };

function inboxOwnerPane(card: MissionCard, row: InboxOwnerRow): MissionPane | null {
  const matches: MissionPane[] = [];
  for (const session of card.sessions) {
    if (session.transport !== "tmux") continue;
    for (const p of session.panes) {
      if (p.pane !== row.pane || p.live !== true || p.harnessSession === undefined) continue;
      if (row.kind === "question") {
        const q = p.pendingQuestion;
        if (q !== null && q.eventId === row.eventId && q.pane === row.pane && q.answerable !== false) matches.push(p);
      } else if (
        p.tmuxIncarnation === row.tmuxIncarnation
        && row.capsuleEventId !== null
        && p.capsuleEventId === row.capsuleEventId
        && p.capsuleAnswerable !== false
      ) {
        matches.push(p);
      }
    }
  }
  return matches.length === 1 ? matches[0] : null;
}

function inboxAccessHref(card: MissionCard | undefined, row: InboxRow): string | null {
  if (!card) return null;
  if (row.kind !== "question" && row.kind !== "attention") return null;
  if (row.kind === "attention" && row.transport !== "tmux") return null;
  const pane = inboxOwnerPane(card, row);
  if (!pane) return null;
  const selector = paneAccessSelector(card.dir, pane);
  return selector ? sessionAccessHref(selector, "home") : null;
}

function RowIcon({ kind }: { kind: InboxRow["kind"] }) {
  if (kind === "gate") return <Flag className="h-4 w-4 flex-none text-brand" />;
  if (kind === "question") return <HelpCircle className="h-4 w-4 flex-none text-danger" />;
  if (kind === "attention") return <AlertCircle className="h-4 w-4 flex-none text-warning" />;
  return <GitPullRequest className="h-4 w-4 flex-none text-info" />;
}

// Decision 13b: expand the target card and scroll it into view via the data-card-key attribute
// ProjectsColumn stamps on every board card.
export function expandAndScroll(key: string, onExpand: (key: string) => void) {
  onExpand(key);
  const value = key.replace(/["\\]/g, "\\$&");
  document.querySelector(`[data-card-key="${value}"]`)?.scrollIntoView({ behavior: "smooth", block: "center" });
}
// merge-button-hide fix: reports success (and the answered eventId) back to the caller instead
// of a bare fire-and-forget POST, so the row can hide its buttons for a confirmation state right
// away instead of waiting for the next hub poll to prove the answer landed.
export async function runQuestionAction(url: string, body: unknown, setBusy: (b: boolean) => void, setAnsweredEventId?: (id: number) => void) {
  setBusy(true);
  const result = await postWorkflowAction(url, body);
  setBusy(false);
  if (result.ok) {
    const id = answerEventId(body);
    if (id !== null) setAnsweredEventId?.(id);
  }
}
// Decision 9: each row looks up its own card, computes pendingUiAction, and reuses the SAME button component the compact face uses.
// F2: `eventId` (the row's own event) is passed for question rows so a card with multiple pending
// questions doesn't have every row answer pendingQuestions[0]; gate rows omit it (unchanged default).
function QuestionRowActions({ card, eventId, onExpand }: { card: MissionCard; eventId?: number; onExpand: (key: string) => void }) {
  const [busy, setBusy] = useState(false);
  const [answeredEventId, setAnsweredEventId] = useState<number | null>(null);
  return (
    <QuestionRowButtons
      card={card} eventId={eventId} busy={busy} answeredEventId={answeredEventId} onExpand={onExpand}
      onAction={(url, body) => runQuestionAction(url, body, setBusy, setAnsweredEventId)}
    />
  );
}

// The stateless part of a question/gate row's actions (exported so tests can drive the real
// handlers): the exact pending action for this row's event, its answer buttons, and "Respond" —
// which opens the board card carrying THIS question. With no holder there is no Respond.
export function QuestionRowButtons({
  card, eventId, busy, answeredEventId, onExpand, onAction,
}: {
  card: MissionCard; eventId?: number; busy: boolean; answeredEventId: number | null;
  onExpand: (key: string) => void; onAction: (url: string, body: unknown) => void;
}) {
  const t = useTranslations("mission");
  const action = pendingUiAction(card, eventId, t);
  if (!(action?.kind === "generic" || action?.kind === "approve")) return null;
  if (action.kind === "generic" && action.pendingQuestion.answerable === false) {
    return <span className="text-[11.5px] text-danger">{t("actions.questionFromEarlierSession")}</span>;
  }
  const answered = answeredEventId !== null && answeredEventId === actionEventId(action);
  const target = boardCardKeyFor(card, actionEventId(action));
  return (
    <PendingActionButtons
      action={action} busy={busy} answered={answered}
      diffHref={mergeApprovalDiffHref(card, action)}
      onExpand={target !== null ? () => expandAndScroll(target, onExpand) : undefined}
      onAction={onAction}
    />
  );
}
// The stuck row's confirmation: posts the id pinned when its dialog opened, and only while that
// run is still in flight (spec §10) — same rule as the card action row.
export async function runStuckCancel(
  pinnedRunId: string, card: MissionCard, setBusy: (b: boolean) => void, setConfirming: (c: boolean) => void,
) {
  const request = confirmCancel(pinnedRunId, card);
  if (!request) { setConfirming(false); return; }
  setBusy(true);
  await postWorkflowAction(request.url, request.body);
  setBusy(false);
  setConfirming(false);
}
// Decision 10: standalone cancel trigger for a stuck row — reuses CancelDialog exactly as ActionRow does.
function StuckRowActions({ card }: { card: MissionCard }) {
  const t = useTranslations("mission");
  const [busy, setBusy] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [pinnedRunId, setPinnedRunId] = useState<string | null>(null);
  const cancel = cancelAction(card);
  if (!cancel) return null;
  return (
    <>
      <button type="button" className="rounded-full border border-danger bg-danger-soft px-2.5 py-0.5 text-[11px] font-semibold text-danger" disabled={busy}
        onClick={() => { setPinnedRunId(cancel.body.run_id); setConfirming(true); }}>
        {t("actions.cancel")}
      </button>
      {confirming && pinnedRunId !== null ? <CancelDialog busy={busy} onDismiss={() => setConfirming(false)} onConfirm={() => void runStuckCancel(pinnedRunId, card, setBusy, setConfirming)} /> : null}
    </>
  );
}

function InboxLine({ row, card, onExpand, ttydEnabled }: { row: InboxRow; card: MissionCard | undefined; onExpand: (key: string) => void; ttydEnabled: boolean }) {
  const t = useTranslations("mission.inbox");
  const tMission = useTranslations("mission");
  const accessHref = inboxAccessHref(card, row);
  if (row.kind === "gate") {
    const updatedMs = Date.parse(row.updated);
    return (
      <div className="flex flex-wrap items-center gap-2.5 text-[13px]">
        <RowIcon kind="gate" />
        <span className="truncate font-semibold text-ink">{row.name}</span>
        <span className="text-body-ink">{t(row.gate === "blocked" ? "blocked" : "approvalPending")}</span>
        {card ? <QuestionRowActions card={card} onExpand={onExpand} /> : null}
        {Number.isFinite(updatedMs) ? (
          <span className="ml-auto flex-none text-[11px] text-muted"><RelativeTime epochMs={updatedMs} /></span>
        ) : null}
      </div>
    );
  }
  if (row.kind === "question") {
    if (row.question.trim().length === 0) {
      const status = card ? bareCapsuleStatus(card) : null;
      return (
        <div className="flex flex-wrap items-center gap-2.5 text-[13px]">
          <RowIcon kind="question" /><span className="truncate font-semibold text-ink">{row.name}</span>
          <span className="text-body-ink">{t(status === "blocked" ? "blocked" : "needsInput")}</span>
          {!ttydEnabled ? null : accessHref ? (
            <Link to={accessHref} className="ml-auto flex-none rounded-full border border-line-strong px-2.5 py-0.5 text-[11px] font-semibold text-body-ink">{t("openTmux")}</Link>
          ) : (
            // No proven exact owner: plain navigation to the sessions page, never a target claim.
            <a href="/tmux" className="ml-auto flex-none rounded-full border border-line-strong px-2.5 py-0.5 text-[11px] font-semibold text-body-ink">{t("openTmux")}</a>
          )}
        </div>
      );
    }
    return (
      <div className="flex flex-wrap items-center gap-2.5 text-[13px]">
        <RowIcon kind="question" />
        <span className="truncate font-semibold text-ink">{row.name}</span>
        <span className="truncate text-body-ink">&ldquo;{row.question}&rdquo;</span>
        {card ? <QuestionRowActions card={card} eventId={row.eventId} onExpand={onExpand} /> : null}
        <span className="ml-auto flex-none font-mono text-[11px] text-muted">{row.pane}</span>
        {!ttydEnabled ? null : accessHref ? (
          <Link to={accessHref} className="flex-none rounded-full border border-line-strong px-2.5 py-0.5 text-[11px] font-semibold text-body-ink">
            {t("openTmux")}
          </Link>
        ) : (
          <a href="/tmux" className="flex-none rounded-full border border-line-strong px-2.5 py-0.5 text-[11px] font-semibold text-body-ink">
            {t("openTmux")}
          </a>
        )}
      </div>
    );
  }
  if (row.kind === "attention") {
    // Cold review round 3, Finding 3: a pane whose last capsule is blocked/needs_input but has no
    // PARSED pending question (the "question" branch above) used to surface only as a needs-you
    // CARD, with nothing in the strip at all — this row is that same signal, at the same place
    // every other "waiting on you" item lives. A native
    // session needing attention has no pane and therefore no tmux action.
    const respondKey = card ? attentionRespondTarget(card, row.capsuleEventId) : null;
    const respond = respondKey !== null ? (
      <button type="button" className="flex-none rounded-full border border-line-strong px-2.5 py-0.5 text-[11px] font-semibold text-body-ink"
        onClick={() => expandAndScroll(respondKey, onExpand)}>
        {tMission("actions.respond")}
      </button>
    ) : null;
    if (row.transport === "tmux") {
      return (
        <div className="flex flex-wrap items-center gap-2.5 text-[13px]">
          <RowIcon kind="attention" />
          <span className="min-w-0 max-w-full truncate font-semibold text-ink">{row.name}</span>
          <span className="flex-none whitespace-nowrap text-body-ink">{t(row.status === "blocked" ? "blocked" : "needsInput")}</span>
          {respond}
          <span className="ml-auto flex-none font-mono text-[11px] text-muted">{row.pane}</span>
          {!ttydEnabled ? null : accessHref ? (
            <Link to={accessHref} className="flex-none rounded-full border border-line-strong px-2.5 py-0.5 text-[11px] font-semibold text-body-ink">
              {t("openTmux")}
            </Link>
          ) : (
            <a href="/tmux" className="flex-none rounded-full border border-line-strong px-2.5 py-0.5 text-[11px] font-semibold text-body-ink">
              {t("openTmux")}
            </a>
          )}
        </div>
      );
    }
    return (
      <div className="flex flex-wrap items-center gap-2.5 text-[13px]">
        <RowIcon kind="attention" />
        <span className="min-w-0 max-w-full truncate font-semibold text-ink">{row.name}</span>
        <span className="flex-none whitespace-nowrap text-body-ink">{t("needsInput")}</span>
        {respond}
        <span className="ml-auto flex-none font-mono text-[11px] text-muted" title={row.threadId}>{t("codexSession")}</span>
      </div>
    );
  }
  return (
    <div className="flex items-center gap-2.5 text-[13px]">
      <RowIcon kind="pr" />
      <span className="truncate font-semibold text-ink">{row.name}</span>
      <span className="text-body-ink">{t("prLabel", { number: row.number })} · {t(`ci.${row.ci}`)}</span>
      <a href={row.url} target="_blank" rel="noreferrer" className="ml-auto flex-none text-[11px] font-semibold text-brand">
        {t("openGithub")}
      </a>
    </div>
  );
}

function inboxRowKey(row: InboxRow): string {
  if (row.kind === "pr") return `pr-${row.dir}-${row.number}`;
  if (row.kind === "question") return `question-${row.dir}-${row.eventId}`;
  if (row.kind === "attention") return row.transport === "tmux"
    ? `attention-${row.dir}-${row.pane}-${row.tmuxIncarnation}`
    : `attention-${row.dir}-${row.threadId}`;
  return `gate-${row.dir}`;
}

const PREVIEW_CAP = 3;

export function InboxStrip({ mission, onExpand, ttydEnabled = true }: Props) {
  const t = useTranslations("mission.inbox");
  const tSource = useTranslations("mission.source");
  const { readiness, model } = mission;
  // Several requests get a bounded preview and access to the full set; the count above always
  // describes the exact same dataset, never a sample (M2 plan Task 5).
  const [showAll, setShowAll] = useState(false);
  const shownInbox = showAll ? model.inbox : model.inbox.slice(0, PREVIEW_CAP);

  // Title AND the source-warning/skeleton branch below are both decided by the pure
  // `stripPresentation` helper (mission.ts, Finding 8). M2 plan F1: attention membership comes
  // only from projects/hub, so a PR-only pending (`loading` naming just `prs`) or degraded PR
  // source is attention-ready — `titleEmpty` ("NOTHING WAITS ON YOU") is allowed when PRs are the
  // only unresolved/failed source and no known request exists. A genuinely pending projects/hub
  // source reads the neutral `titleUnknown` ("WAITING ON YOU", no count) + skeleton, and a failed
  // projects/hub one reads `titleUnknown` + the source warning; a PR outage alone never renders a
  // warning here (the per-card PR line carries it).
  const presentation = stripPresentation(readiness, model);
  const cardsByDir = new Map(model.cards.map((c) => [c.dir, c]));
  const stuckCards = stuckBoardCards(model);

  // Round-1 F6: presentation.title.count (mission.ts:620, Part 1) folds in PR rows; Decision 8 excludes them — computed here from model.inbox instead of editing Part 1's own type.
  const needsYouCount = model.inbox.filter((row) => row.kind !== "pr").length;
  const baseTitle =
    presentation.title.kind === "empty"
      ? t("titleEmpty")
      : presentation.title.kind === "count"
        ? t("title", { count: needsYouCount })
        : t("titleUnknown");

  // Nothing waits on the owner and no source warning applies — the confident empty state, the stuck
  // rail and the source/skeleton banner above all have nothing to say, so the strip itself stays
  // out of the layout instead of showing an empty card.
  // Still loading with nothing known yet: stay out of the layout too, instead of flashing an empty skeleton card.
  if (presentation.warning.kind === "skeleton" && stuckCards.length === 0) return null;
  if (presentation.title.kind === "empty" && stuckCards.length === 0 && presentation.warning.kind === "none") {
    return null;
  }

  return (
    <section className="flex flex-col gap-3.5 rounded-lg border border-brand-soft-border bg-surface px-5 py-[18px] shadow-[var(--glow-soft)]">
      <div className="flex items-center gap-3">
        <span className="text-sm font-bold text-ink">
          {needsYouCount === 0 && stuckCards.length > 0
            ? t("stuckTitle", { count: stuckCards.length })
            : `${baseTitle}${stuckCards.length > 0 ? t("stuckSuffix", { count: stuckCards.length }) : ""}`}
        </span>
      </div>
      {presentation.warning.kind === "source" ? (
        // Additional, never a replacement (Finding 5): `model.inbox` below still renders whatever
        // rows the OTHER, non-failed source(s) already resolved — a failed source no longer erases
        // known rows the way the old two-function design did. Only projects/hub reach this branch
        // now: a PR-only failure is carried by each card's own PR line (M2 plan F1).
        <SourceWarning label={t("unavailable")} detail={presentation.warning.sources.map((s) => tSource(s)).join(", ")} />
      ) : presentation.warning.kind === "skeleton" ? (
        <div className="h-6 animate-pulse rounded bg-surface-2" />
      ) : null}
      {model.inbox.length > 0 ? (
        <div className="flex flex-col gap-2">
          {
            // The "question" key uses eventId, not pane — two tmux incarnations of the same pane
            // id can each have a pending question at once (cold review Finding 8). This plain //
            // comment sits before the map call rather than inside its returned JSX, since a JSX
            // comment can't be a bare sibling next to <InboxLine> inside a parenthesized (not
            // fragment-wrapped) arrow body (cold review Finding 4).
            shownInbox.map((row) => <InboxLine key={inboxRowKey(row)} row={row} card={cardsByDir.get(row.dir)} onExpand={onExpand} ttydEnabled={ttydEnabled} />)
          }
          {model.inbox.length > PREVIEW_CAP ? (
            <button type="button" className="self-start text-[11px] font-semibold text-body-ink underline" onClick={() => setShowAll((s) => !s)}>
              {showAll ? t("showLess") : t("showAll", { count: model.inbox.length })}
            </button>
          ) : null}
          {model.inboxPrRemainder > 0 ? (
            // Finding 5 (branch review, MEDIUM): the remainder is counted from each project's own
            // fetched PR sample — if any contributing project's fetch was itself truncated
            // (github.ts's PR-count cap), the true remainder can exceed this count. `prTruncatedAny`
            // picks the "at least" phrasing instead of claiming an exact number in that case.
            <span className="text-[11px] text-muted">
              {t(model.prTruncatedAny ? "prRemainderAtLeast" : "prRemainder", { count: model.inboxPrRemainder })}
            </span>
          ) : null}
        </div>
      ) : null}
      {stuckCards.length > 0 ? (
        <div className="flex flex-col gap-2 border-t border-line-subtle pt-3">
          {stuckCards.map((c) => {
            const scopeLabel = c.scope?.kind === "unlinked"
              ? t("board.unlinkedTitle")
              : c.scope?.kind === "session" ? (sessionDisplay(c.scope).text ?? t("board.newSession")) : null;
            return (
              <div key={cardKey(c)} className="flex items-center gap-2.5 text-[13px]">
                <span className="truncate font-semibold text-ink">{c.name}</span>
                {scopeLabel !== null ? <span className="truncate text-muted">· {scopeLabel}</span> : null}
                <span className="text-body-ink">{t("stuckTitle", { count: 1 }).replace(/\s*·\s*1$/, "")}</span>
                <StuckRowActions card={c} />
              </div>
            );
          })}
        </div>
      ) : null}
    </section>
  );
}
