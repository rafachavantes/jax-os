"use client";

import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { useTranslations } from "use-intl";
import {
  cancelAction, composeIndexedReply, confirmCancel, hasQuestionText, isMergeAskEligible, selectPendingAction,
  type MissionCard, type MissionPendingQuestion,
} from "@/lib/mission";
import { diffUrl } from "@/lib/diffUrl";
import { BTN_DANGER, BTN_GHOST, BTN_PRIMARY, cardAccessHref } from "./cardStyles";

export type PendingUiAction =
  | { kind: "generic"; pendingQuestion: MissionPendingQuestion }
  | { kind: "freeform"; pane: string; eventId: number; answerable: boolean }
  | { kind: "approve"; eventId: number; question: string | null; replyYes: string; replyNo: string; answerable: boolean; branch?: string; target?: string }
  | null;

// One place both the compact row and ExpandedCard's detail block read from, so they always
// agree on which single interaction (spec §9, round-3 F4) is live for this card. `eventId` (F2)
// lets a specific inbox row target its own pendingQuestion instead of always card.pendingQuestions[0].
export function pendingUiAction(
  card: MissionCard,
  eventId?: number,
  t?: (key: string, vars?: Record<string, string | number>) => string,
): PendingUiAction {
  const pending = selectPendingAction(card, eventId);
  if (pending?.kind === "question") {
    // Round-2 F3: an empty structured question renders nothing — hasQuestionText is the ONE place both card and strip (Task 9) check this, so they can't drift.
    if (!hasQuestionText({ pendingQuestions: [pending.pendingQuestion] })) return null;
    return { kind: "generic", pendingQuestion: pending.pendingQuestion };
  }
  // Native-answer-delivery spec D2/D4: both triggers below fire for ANY transport now (native
  // Codex included — the old transport==="tmux" guard is gone). isMergeAskEligible and the
  // role/gate check already only admit a real signal; `answerable` rides along so the card can
  // render the pair DISABLED instead of hiding it outright when delivery is known-impossible.
  if (pending?.kind === "freeform" && pending.capsuleStatus === "needs_input") {
    if (isMergeAskEligible(pending.mergeAsk, pending.mergeBranch)) {
      return {
        kind: "approve", eventId: pending.eventId, question: pending.question,
        replyYes: t?.("actions.replyMergeAsk") ?? "pode", replyNo: t?.("actions.replyDeny") ?? "não", answerable: pending.answerable,
        branch: pending.mergeBranch, target: pending.mergeTarget,
      };
    }
    // Gate fallback only when the classifier gave no score (null); a scored non-merge ask must not get a merge button.
    if (pending.mergeAsk === null && pending.role === "lead" && card.gate === "awaiting-approval" && card.headline === "needs-you"
      && card.scope === undefined && card.group === undefined) {
      return {
        kind: "approve", eventId: pending.eventId, question: pending.question,
        replyYes: card.branch
          ? (t?.("actions.replyMergeBranch", { branch: card.branch }) ?? `pode fazer o merge de ${card.branch}`)
          : (t?.("actions.replyMerge") ?? "pode fazer o merge"),
        replyNo: t?.("actions.replyDeny") ?? "não", answerable: pending.answerable,
      };
    }
  }
  if (pending?.kind === "freeform") return { kind: "freeform", pane: pending.pane, eventId: pending.eventId, answerable: pending.answerable };
  return null;
}

// merge-button-hide fix: the eventId a rendered "generic"/"approve" action would answer — the
// same key answerEventId (lib/mission.ts) pulls out of that click's own POST body, so a caller
// can tell "the action currently on screen" and "the one I just successfully answered" apart.
// null for freeform (no button here) or no action at all.
export function actionEventId(action: PendingUiAction): number | null {
  if (action?.kind === "generic") return action.pendingQuestion.eventId;
  if (action?.kind === "approve") return action.eventId;
  return null;
}

// Decision 11a: bare-capsule status source — walks the same order selectPendingAction walks (tmux panes then codex sessions, first needs-you wins), covering both the freeform and guarded-empty-question cases with one function. ponytail: simpler than threading capsuleStatus a second time through PendingUiAction's freeform variant for a value this function already resolves.
export function bareCapsuleStatus(card: MissionCard): "needs_input" | "blocked" | null {
  for (const s of card.sessions) {
    if (s.transport === "tmux") {
      for (const p of s.panes) if (p.state === "needs-you") return p.capsuleStatus;
    } else if (s.state === "needs-you") return s.capsuleStatus;
  }
  return null;
}

export function mergeApprovalDiffHref(
  card: Pick<MissionCard, "dir">,
  action: PendingUiAction,
): string | undefined {
  if (action?.kind !== "approve") return undefined;
  const branch = action.branch?.trim();
  const target = action.target?.trim();
  if (!branch || !target) return undefined;
  return diffUrl({ project: card.dir, branch, base: target });
}

// Decision 9: the merge/generic/approve button set, shared by ActionRow (compact face) and InboxStrip's question/gate rows (Task 9) — one source of truth. Freeform renders nothing here (Decision 12).
export function PendingActionButtons({
  action, busy, answered = false, diffHref, onExpand, onAction,
}: { action: PendingUiAction; busy: boolean; answered?: boolean; diffHref?: string; onExpand?: () => void; onAction: (url: string, body: unknown) => void }) {
  const t = useTranslations("mission");
  // merge-button-hide fix: a successful POST for THIS action's eventId hides the buttons right
  // away instead of waiting for the next hub poll to prove it — the caller sets `answered` from
  // its own optimistic local state, keyed to that eventId (round-trips through actionEventId).
  if (answered) return <span className="text-[11.5px] text-muted">{t("actions.answerSent")}</span>;
  if (action?.kind === "generic") {
    // The question can no longer be answered (an earlier conversation in its pane asked it):
    // say why and offer nothing. Every surface uses this same early return.
    if (action.pendingQuestion.answerable === false) {
      return <span className="text-[11.5px] text-danger">{t("actions.questionFromEarlierSession")}</span>;
    }
    const single = action.pendingQuestion.questions.length === 1 && !action.pendingQuestion.questions[0].multiSelect;
    if (single) {
      return (
        <>
          {action.pendingQuestion.questions[0].options.map((opt, i) => (
            <button key={opt.label} type="button" className={BTN_GHOST} disabled={busy}
              onClick={() => onAction("/api/workflow/answer", { event_id: action.pendingQuestion.eventId, reply: composeIndexedReply(action.pendingQuestion, [[i + 1]]) })}>
              {opt.label}
            </button>
          ))}
        </>
      );
    }
    return onExpand ? <button type="button" className={BTN_GHOST} disabled={busy} onClick={onExpand}>{t("actions.respond")}</button> : null;
  }
  if (action?.kind === "approve") {
    return (
      <>
        <button key="approve" type="button" className={BTN_PRIMARY} disabled={busy || !action.answerable}
          onClick={() => onAction("/api/workflow/answer", { event_id: action.eventId, reply: action.replyYes })}>
          {t("actions.approveMerge")}
        </button>
        <button key="deny" type="button" className={BTN_GHOST} disabled={busy || !action.answerable}
          onClick={() => onAction("/api/workflow/answer", { event_id: action.eventId, reply: action.replyNo })}>
          {t("actions.deny")}
        </button>
        {diffHref ? (
          <Link key="diff" to={diffHref} state={{ from: "/" }} className={BTN_GHOST}>
            {t("actions.viewBranchDiff")}
          </Link>
        ) : null}
      </>
    );
  }
  return null;
}

// Item 2: the question text itself, shown above the button row for merge/generic/approve actions.
export function QuestionLine({ action }: { action: PendingUiAction }) {
  const t = useTranslations("mission");
  if (action?.kind === "approve") {
    return (
      <>
        {action.branch && action.target ? <span className="block truncate font-mono text-[11px] text-muted">{t("actions.mergeTarget", { branch: action.branch, target: action.target })}</span> : null}
        {action.question ? <span className="block truncate font-mono text-[11px] text-muted">? &quot;{action.question}&quot;</span> : null}
        {!action.answerable ? <span className="block text-[11px] text-danger">{t("actions.answerUnreachable")}</span> : null}
      </>
    );
  }
  if (action?.kind !== "generic") return null;
  const question = action.pendingQuestion.questions[0]?.question;
  if (!question) return null;
  return <span className="block truncate font-mono text-[11px] text-muted">? &quot;{question}&quot;</span>;
}

export function ActionRow({
  card, action, busy, answered, expanded, ttydEnabled = true, onExpand, onAction,
}: {
  card: MissionCard; action: PendingUiAction; busy: boolean; answered: boolean; expanded: boolean;
  ttydEnabled?: boolean;
  onExpand: () => void; onAction: (url: string, body: unknown) => void;
}) {
  const t = useTranslations("mission");
  const cancel = cancelAction(card);
  const showCancel = cancel !== null;
  const [confirmingCancel, setConfirmingCancel] = useState(false);
  // The run id pinned when the dialog opened — the confirm posts THIS id, never the card's
  // current run (which may have finished or been replaced, spec §10).
  const [pinnedRunId, setPinnedRunId] = useState<string | null>(null);
  const isActionable = action?.kind === "generic" || action?.kind === "approve";
  // F3: the bare-capsule fallback needs an actual capsule (a freeform pane/session with capsuleStatus)
  // or a structured pending question to describe — a blocked/awaiting gate with neither is not a
  // capsule at all, and used to get this same misleading needs-you label + tmux link regardless.
  const status = card.headline === "needs-you" && !isActionable ? bareCapsuleStatus(card) : null;
  const bareCapsule = card.headline === "needs-you" && !isActionable && (status !== null || card.pendingQuestions.length > 0);
  const accessHref = bareCapsule && ttydEnabled ? cardAccessHref(card) : null;
  if (!isActionable && !showCancel && !bareCapsule) return null;
  return (
    <div className="flex flex-col gap-1">
      <QuestionLine action={action} />
      <div className="flex flex-wrap items-center gap-1.5">
        {isActionable ? <PendingActionButtons action={action} busy={busy} answered={answered} diffHref={mergeApprovalDiffHref(card, action)} onExpand={onExpand} onAction={onAction} /> : null}
        {bareCapsule ? (
          <span className="flex items-center gap-1.5 text-[11.5px] text-muted">
            {t(status === "blocked" ? "inbox.blocked" : status === "needs_input" ? "inbox.needsInput" : "states.needs-you")}
            {!ttydEnabled ? null : accessHref ? (
              <Link to={accessHref} className="font-semibold text-body-ink">{t("expanded.openInTmux")}</Link>
            ) : (
              <span className="font-semibold text-muted">{t("expanded.openUnavailable")}</span>
            )}
          </span>
        ) : null}
        {showCancel ? (
          <button key="cancel" type="button" className={BTN_DANGER} disabled={busy} onClick={() => { setPinnedRunId(cancel?.body.run_id ?? null); setConfirmingCancel(true); }}>{t("actions.cancel")}</button>
        ) : null}
        {confirmingCancel ? (
          <CancelDialog
            busy={busy}
            onDismiss={() => setConfirmingCancel(false)}
            onConfirm={() => onConfirmCancel(pinnedRunId, card, onAction, () => setConfirmingCancel(false))}
          />
        ) : null}
      </div>
    </div>
  );
}

// F1 (diff review 240482904e68): Escape fires the dialog's 'cancel' then 'close' event. `onCancel`
// below already preventDefault()s while busy, so `onClose` only ever runs once the browser actually
// closed the dialog — exactly the case that used to leave `confirmingCancel` stuck true (the native
// dialog closed but the button's own state never reset, so a second click found it already mounted
// and the mount-only showModal() effect never ran again). Exported as a pure function so a no-jsdom
// test can assert the dismiss path fires without simulating a real dialog close event.
export function handleCancelDialogClose(busy: boolean, onDismiss: () => void) {
  if (!busy) onDismiss();
}

export function CancelDialog({ busy, onConfirm, onDismiss }: { busy: boolean; onConfirm: () => void; onDismiss: () => void }) {
  const t = useTranslations("mission");
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (ref.current && typeof ref.current.showModal === "function") ref.current.showModal();
  }, []);
  return (
    <dialog ref={ref} className="rounded-lg border border-line bg-surface p-5 backdrop:bg-base/60"
      onCancel={(e) => { if (busy) e.preventDefault(); }}
      onClose={() => handleCancelDialogClose(busy, onDismiss)}>
      <p className="text-[13px] text-body-ink">{t("actions.cancelTitle")}</p>
      <p className="mt-1 text-[12px] text-muted">{t("actions.cancelBody")}</p>
      <div className="mt-4 flex justify-end gap-2">
        <button type="button" disabled={busy} className={BTN_GHOST} onClick={onDismiss}>{t("actions.cancelDismiss")}</button>
        <button type="button" disabled={busy} className={BTN_DANGER} onClick={onConfirm}>{t("actions.cancelConfirm")}</button>
      </div>
    </dialog>
  );
}

// The cancel confirmation's whole decision, exported so tests drive it without a DOM: post the
// pinned id only while it is still in flight; close the dialog either way.
export function onConfirmCancel(
  pinnedRunId: string | null, card: MissionCard, post: (url: string, body: unknown) => void, close: () => void,
) {
  const request = pinnedRunId !== null ? confirmCancel(pinnedRunId, card) : null;
  close();
  if (request) post(request.url, request.body);
}
