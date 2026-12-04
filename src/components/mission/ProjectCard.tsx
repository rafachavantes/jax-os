"use client";

import { useEffect, useId, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { useQueryClient } from "@tanstack/react-query";
import { Bot, ChevronDown, ChevronRight, Clock3, File, FolderGit2, GitBranch, GitPullRequest, Hourglass, MoreHorizontal } from "lucide-react";
import { useTranslations } from "use-intl";
import Link from "next/link";
import {
  answerEventId, artifactRelForRun, cancelAction, cardAccessPane, cardKey, paneAccessSelector, composeIndexedReply, confirmCancel, liveSessions, dispatchBodyFor, elapsedMinutesSince, hasQuestionText, isMergeAskEligible, physicalSessionPanes, PIPELINE_STAGES, postWorkflowAction, selectPendingAction, sessionDisplay, stageDotIndex, statusPillSuffix,
  stuckLine, gateWaitingLine, heartbeatPath, worstFinding, worstPaneState,
  type MissionActiveRunSummary, type MissionCard, type MissionCardPr, type MissionLastRun, type MissionPane, type MissionPendingQuestion, type MissionState,
} from "@/lib/mission";
import { sessionAccessHref } from "@/lib/sessionAccess";
import { useProjectPrefsMutation } from "@/lib/prefsAction";
import { useGeneralSettings } from "@/lib/settingsQuery";
import {
  LIMITS, RUN_ID_RE, validOptionalFocus, validPhaseToken, validRefName, validSingleLineCommand,
} from "@/lib/workflow";
import { RelativeTime } from "@/components/RelativeTime";
import { draftKeys, settleAnswer, useAnswerDraft, useAnswerDraftStore } from "@/components/mission/AnswerDrafts";
import { serializeFileSelection } from "@/lib/filesUrl";
import { TimelineEntryText } from "@/components/mission/TimelineEntryText";

// M3b: ONE shared link builder for every card/pane terminal action.
function paneAccessHref(card: MissionCard, pane: MissionPane): string | null {
  const selector = paneAccessSelector(card.dir, pane);
  return selector ? sessionAccessHref(selector, "home") : null;
}

function cardAccessHref(card: MissionCard): string | null {
  const pane = cardAccessPane(card);
  return pane ? paneAccessHref(card, pane) : null;
}

const BTN = "rounded-md px-3 py-1.5 text-[12.5px] font-medium disabled:cursor-not-allowed disabled:opacity-50";
const BTN_PRIMARY = `${BTN} border border-brand bg-brand-soft text-brand`;
const BTN_DANGER = `${BTN} border border-danger bg-danger-soft text-danger`;
const BTN_GHOST = `${BTN} border border-line`;

const STATE_STYLES: Record<MissionState, { tag: string; dot: string }> = {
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
const BORDER_CLASS: Record<MissionState, string> = {
  "needs-you": "border-danger tile-ring state-needs-you",
  stuck: "border-warning tile-ring state-stuck",
  working: "border-line tile-ring state-working",
  waiting: "border-info",
  idle: "border-line/60",
  unknown: "border-line",
};

const LAST_RUN_TONE_CLASS: Record<"success" | "danger" | "warning", string> = {
  success: "text-success", danger: "text-danger", warning: "text-warning",
};

// F4: the severity badge on the last-run line — high/medium get the same danger/warning
// tone pairing every other severity surface in this file uses; low keeps the pre-existing
// muted, borderless-fill look.
const FINDING_SEVERITY_CLASS: Record<"high" | "medium" | "low", string> = {
  high: "border-danger bg-danger-soft text-danger",
  medium: "border-warning bg-warning-soft text-warning",
  low: "border-line text-muted",
};

type PendingUiAction =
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

// Decision 9: the merge/generic/approve button set, shared by ActionRow (compact face) and InboxStrip's question/gate rows (Task 9) — one source of truth. Freeform renders nothing here (Decision 12).
export function PendingActionButtons({
  action, busy, answered = false, onExpand, onAction,
}: { action: PendingUiAction; busy: boolean; answered?: boolean; onExpand?: () => void; onAction: (url: string, body: unknown) => void }) {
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
      </>
    );
  }
  return null;
}

// Item 2: the question text itself, shown above the button row for merge/generic/approve actions.
function QuestionLine({ action }: { action: PendingUiAction }) {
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

function ActionRow({
  card, action, busy, answered, expanded, onExpand, onAction,
}: {
  card: MissionCard; action: PendingUiAction; busy: boolean; answered: boolean; expanded: boolean;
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
  const accessHref = bareCapsule ? cardAccessHref(card) : null;
  if (!isActionable && !showCancel && !bareCapsule) return null;
  return (
    <div className="flex flex-col gap-1">
      <QuestionLine action={action} />
      <div className="flex flex-wrap items-center gap-1.5">
        {isActionable ? <PendingActionButtons action={action} busy={busy} answered={answered} onExpand={onExpand} onAction={onAction} /> : null}
        {bareCapsule ? (
          <span className="flex items-center gap-1.5 text-[11.5px] text-muted">
            {t(status === "blocked" ? "inbox.blocked" : status === "needs_input" ? "inbox.needsInput" : "states.needs-you")}
            {accessHref ? (
              <Link href={accessHref} className="font-semibold text-body-ink">{t("expanded.openInTmux")}</Link>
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

function FreeformForm({ eventId, answerable, busy, onAction }: { eventId: number; answerable: boolean; busy: boolean; onAction: (url: string, body: unknown) => void }) {
  const t = useTranslations("mission");
  const [reply, setReply] = useAnswerDraft(draftKeys.freeform(eventId), () => "");
  // round-2 F1: LIMITS.freeformReply (2000) is pre-existing in src/lib/workflow.ts (spec
  // §4.6.2 guard 6, commit 3f08724) — Part 1's own LIMITS edit only appends checks/focus/
  // whitelist, it never touches this field. Already imported above with the rest of LIMITS.
  const valid = reply.trim().length > 0 && reply.length <= LIMITS.freeformReply;
  return (
    <div className="flex flex-col gap-1.5">
      <textarea
        className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]"
        placeholder={t("actions.freeformPlaceholder")} maxLength={LIMITS.freeformReply}
        value={reply} onChange={(e) => setReply(e.target.value)} disabled={!answerable}
      />
      <button type="button" className={BTN_PRIMARY} disabled={busy || !valid || !answerable}
        onClick={() => onAction("/api/workflow/answer", { event_id: eventId, reply })}>
        {t("actions.submit")}
      </button>
      {!answerable ? <span className="block text-[11px] text-danger">{t("actions.answerUnreachable")}</span> : null}
    </div>
  );
}

function GenericQuestionForm({ pendingQuestion, busy, onAction }: { pendingQuestion: MissionPendingQuestion; busy: boolean; onAction: (url: string, body: unknown) => void }) {
  const t = useTranslations("mission");
  const [stored, setSelections] = useAnswerDraft<number[][]>(draftKeys.question(pendingQuestion.eventId), () => pendingQuestion.questions.map(() => []));
  // A stored selection from a different question shape is ignored, never half-applied.
  const selections = stored.length === pendingQuestion.questions.length ? stored : pendingQuestion.questions.map(() => []);
  const valid = selections.every((s) => s.length > 0);
  function toggle(qIdx: number, optIdx: number, multi: boolean) {
    setSelections(selections.map((sel, i) => {
      if (i !== qIdx) return sel;
      if (!multi) return [optIdx];
      return sel.includes(optIdx) ? sel.filter((v) => v !== optIdx) : [...sel, optIdx].sort((a, b) => a - b);
    }));
  }
  return (
    <div className="flex flex-col gap-2">
      {pendingQuestion.questions.map((q, qIdx) => (
        <div key={qIdx} className="flex flex-col gap-1">
          <span className="text-[11.5px] text-muted">{q.question}</span>
          <div className="flex flex-wrap gap-1">
            {q.options.map((opt, optIdx) => (
              <button key={opt.label} type="button" disabled={busy}
                className={selections[qIdx]?.includes(optIdx + 1) ? BTN_PRIMARY : BTN_GHOST}
                onClick={() => toggle(qIdx, optIdx + 1, q.multiSelect)}>
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      ))}
      <button type="button" className={BTN_PRIMARY} disabled={busy || !valid}
        onClick={() => onAction("/api/workflow/answer", { event_id: pendingQuestion.eventId, reply: composeIndexedReply(pendingQuestion, selections) })}>
        {t("actions.submit")}
      </button>
    </div>
  );
}

function Hint({ show }: { show: boolean }) {
  const t = useTranslations("mission");
  return show ? <span className="text-[11px] text-danger">{t("actions.hintInvalid")}</span> : null;
}

// F2 (diff review 240482904e68): every dispatch/merge control relied on its placeholder alone —
// no label at all for the selects. `sr-only` reuses the codebase's existing visually-hidden-label
// pattern (Shell.tsx skip link, page <h1>s) so the compact placeholder-driven layout is unchanged.
function FieldLabel({ htmlFor, children }: { htmlFor: string; children: React.ReactNode }) {
  return <label htmlFor={htmlFor} className="sr-only">{children}</label>;
}

type DispatchFields = {
  command: "review" | "build"; kind: "spec" | "plan" | "diff"; target: string; focus: string;
  plan: string; phase: string; branch: string; whitelist: string; verify: string; build: string; profile: "default" | "fallback";
};
const EMPTY_DISPATCH: DispatchFields = { command: "review", kind: "diff", target: "", focus: "", plan: "", phase: "", branch: "", whitelist: "", verify: "", build: "", profile: "default" };

// round-2 F2: a spec/plan review target was only checked for non-empty, never against
// LIMITS.target (512, spec §7.4's own merge-target bound, reused here since no separate
// bound is declared for a review target). Exported so ProjectCard.test.tsx can assert this
// boolean directly — the field's OWN useState starts at "" with no card-derived prefill,
// so there is no non-empty-but-invalid value a static render can observe without simulating
// typing (Global Constraints ban that);
// a direct call is the only way to exercise the overlong-target branch at all.
export function dispatchValid(f: DispatchFields): boolean {
  if (f.command === "review") {
    return (f.kind === "diff" ? RUN_ID_RE.test(f.target) : f.target.trim().length > 0 && f.target.length <= LIMITS.target) && validOptionalFocus(f.focus || undefined);
  }
  return f.plan.trim().length > 0 && validPhaseToken(f.phase) && validRefName(f.branch)
    && validSingleLineCommand(f.whitelist, LIMITS.whitelist) && validSingleLineCommand(f.verify, LIMITS.verify)
    && (f.build === "" || validSingleLineCommand(f.build, LIMITS.build));
}

const DISPATCH_OPTIONS = ["reviewSpec", "reviewPlan", "reviewDiff", "build"] as const;
type DispatchOptionUi = (typeof DISPATCH_OPTIONS)[number];

export function DispatchForm({ card, busy, onAction }: { card: MissionCard; busy: boolean; onAction: (url: string, body: unknown) => void }) {
  const t = useTranslations("mission");
  const uid = useId();
  const [f, setF] = useState<DispatchFields>(EMPTY_DISPATCH);
  const [option, setOption] = useState<DispatchOptionUi>("reviewSpec");
  const set = <K extends keyof DispatchFields>(k: K, v: DispatchFields[K]) => setF((prev) => ({ ...prev, [k]: v }));
  // The local DispatchFields{command,kind} pair still drives dispatchValid unchanged; keep it
  // synced from the 4-way option so validation stays byte-identical to the pre-reflow form.
  const kind: DispatchFields["kind"] = option === "reviewPlan" ? "plan" : option === "reviewSpec" ? "spec" : "diff";
  const command: DispatchFields["command"] = option === "build" ? "build" : "review";
  const effectiveF: DispatchFields = { ...f, command, kind };
  const valid = dispatchValid(effectiveF);
  const targetValid = kind === "diff" ? RUN_ID_RE.test(f.target) : f.target.trim().length > 0 && f.target.length <= LIMITS.target;
  const focusValid = validOptionalFocus(f.focus || undefined);
  const phaseValid = validPhaseToken(f.phase);
  const branchValid = validRefName(f.branch);
  const whitelistValid = validSingleLineCommand(f.whitelist, LIMITS.whitelist);
  const verifyValid = validSingleLineCommand(f.verify, LIMITS.verify);
  const buildValid = f.build === "" || validSingleLineCommand(f.build, LIMITS.build);
  const hasExtraValue = f.focus !== "" || f.phase !== "" || f.branch !== "" || f.whitelist !== "" || f.verify !== "" || f.build !== "";
  function submit() {
    onAction("/api/workflow/dispatch", dispatchBodyFor(option, effectiveF, card.dir));
  }
  return (
    <section className="flex flex-col gap-2">
      <h3 className="text-[11px] font-bold uppercase tracking-[.08em] text-muted">{t("actions.dispatch")}</h3>
      {/* F3 (cold review 1a4d1da24d88): every primary control — command, target/plan, the
          build-only profile select, and the submit button — shares ONE flex-wrap row. Only
          the rarely-touched extras (focus, or phase/branch/whitelist/verify/build) live
          inside <details> below it. */}
      <div data-testid="dispatch-row" className="flex flex-wrap items-center gap-2">
        <FieldLabel htmlFor={`${uid}-option`}>{t("actions.dispatchCommand")}</FieldLabel>
        <select id={`${uid}-option`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" value={option} onChange={(e) => setOption(e.target.value as DispatchOptionUi)}>
          {DISPATCH_OPTIONS.map((o) => <option key={o} value={o}>{t(`actions.dispatchOption.${o}`)}</option>)}
        </select>
        <FieldLabel htmlFor={`${uid}-target`}>{option === "build" ? t("actions.dispatchPlan") : t("actions.dispatchTarget")}</FieldLabel>
        <input
          id={`${uid}-target`}
          className="min-w-0 flex-1 rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]"
          placeholder={option === "build" ? t("actions.dispatchPlan") : t("actions.dispatchTarget")}
          value={option === "build" ? f.plan : f.target}
          onChange={(e) => set(option === "build" ? "plan" : "target", e.target.value)}
        />
        {option === "build" ? (
          <>
            <FieldLabel htmlFor={`${uid}-profile`}>{t("actions.dispatchProfile")}</FieldLabel>
            <select id={`${uid}-profile`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" value={f.profile} onChange={(e) => set("profile", e.target.value as DispatchFields["profile"])}>
              <option value="default">{t("actions.dispatchProfileDefault")}</option>
              <option value="fallback">{t("actions.dispatchProfileFallback")}</option>
            </select>
          </>
        ) : null}
        <button type="button" className={BTN_PRIMARY} disabled={busy || !valid} onClick={submit}>{t("actions.dispatch")}</button>
      </div>
      {option === "build" ? null : <Hint show={f.target.length > 0 && !targetValid} />}
      <details open={hasExtraValue}>
        <summary className="cursor-pointer text-[11px] font-semibold text-body-ink">{t("actions.moreOptions")}</summary>
        <div className="flex flex-col gap-2 pt-2">
          {option !== "build" ? (
            <>
              <FieldLabel htmlFor={`${uid}-focus`}>{t("actions.dispatchFocus")}</FieldLabel>
              <input id={`${uid}-focus`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchFocus")} value={f.focus} onChange={(e) => set("focus", e.target.value)} />
              <Hint show={f.focus.length > 0 && !focusValid} />
            </>
          ) : (
            <>
              <FieldLabel htmlFor={`${uid}-phase`}>{t("actions.dispatchPhase")}</FieldLabel>
              <input id={`${uid}-phase`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchPhase")} value={f.phase} onChange={(e) => set("phase", e.target.value)} />
              <Hint show={f.phase.length > 0 && !phaseValid} />
              <FieldLabel htmlFor={`${uid}-branch`}>{t("actions.dispatchBranch")}</FieldLabel>
              <input id={`${uid}-branch`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchBranch")} value={f.branch} onChange={(e) => set("branch", e.target.value)} />
              <Hint show={f.branch.length > 0 && !branchValid} />
              <FieldLabel htmlFor={`${uid}-whitelist`}>{t("actions.dispatchWhitelist")}</FieldLabel>
              <input id={`${uid}-whitelist`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchWhitelist")} value={f.whitelist} onChange={(e) => set("whitelist", e.target.value)} />
              <Hint show={f.whitelist.length > 0 && !whitelistValid} />
              <FieldLabel htmlFor={`${uid}-verify`}>{t("actions.dispatchVerify")}</FieldLabel>
              <input id={`${uid}-verify`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchVerify")} value={f.verify} onChange={(e) => set("verify", e.target.value)} />
              <Hint show={f.verify.length > 0 && !verifyValid} />
              <FieldLabel htmlFor={`${uid}-build`}>{t("actions.dispatchBuild")}</FieldLabel>
              <input id={`${uid}-build`} className="rounded-md border border-line bg-surface px-2 py-1.5 text-[12.5px]" placeholder={t("actions.dispatchBuild")} value={f.build} onChange={(e) => set("build", e.target.value)} />
              <Hint show={f.build.length > 0 && !buildValid} />
            </>
          )}
        </div>
      </details>
    </section>
  );
}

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
function ExecutionHistoryLink({ runId, destination }: { runId: string; destination: string }) {
  const t = useTranslations("mission");
  const params = new URLSearchParams({ project: destination, run: runId, period: "all" });
  return <a href={`/executions?${params.toString()}`} className="font-semibold text-brand">{t("executionsLink")}</a>;
}

function ActiveRunLine({ run, destination }: { run: MissionActiveRunSummary; destination: string }) {
  const t = useTranslations("mission");
  const minutes = run.startedAt ? elapsedMinutesSince(run.startedAt, Date.now()) : null;
  return (
    <div className="truncate font-mono text-[11px] text-muted">
      {t("expanded.sessionLineNoRole", { name: run.stage ? t(`stages.${run.stage}`) : "", runtime: run.runtime ?? "?", state: t("activity.running") })}
      {minutes !== null ? t("pill.elapsed", { minutes }) : null}
      {run.destinationProject ? <> · {t("board.destination", { project: run.destinationProject })}</> : null}
      {run.ownershipUnknown ? <> · <OwnershipUnknownBadge /></> : null}
      {destination ? <> · <ExecutionHistoryLink runId={run.runId} destination={destination} /></> : null}
    </div>
  );
}

function SessionLines({ sessions, activeRuns, builder, destination }: { sessions: MissionCard["sessions"]; activeRuns: MissionCard["activeRuns"]; builder: string; destination: string }) {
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

function RuntimeAvatar({ builder }: { builder: string }) {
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
export function ProjectCard({ card, issues, expanded, onToggle, rootAttrs }: { card: MissionCard; issues?: number; expanded: boolean; onToggle: () => void; rootAttrs?: { "data-card-key": string; className: string } }) {
  const t = useTranslations("mission");
  const { data: settings } = useGeneralSettings();
  // F1/F3 (diff review e52d9e6dc555): loading/error settings keep the pre-fetch assumed-enabled
  // behavior — only an explicit ok:true with github off suppresses the PR section.
  const githubEnabled = settings?.ok === true ? settings.data.integrations.github : true;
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

      <ActionRow card={card} action={action} busy={busy} answered={answered} expanded={expanded} onExpand={onToggle} onAction={runAction} />
      {actionError ? <p className="text-[11.5px] text-danger">{t("actions.actionFailed", { error: actionError })}</p> : null}
      {expanded ? <ExpandedCard card={card} action={action} busy={busy} onAction={runAction} /> : null}
    </div>
  );
}

const HEARTBEAT_STROKE: Record<MissionState, string> = {
  "needs-you": "stroke-danger", stuck: "stroke-warning", working: "stroke-accent",
  waiting: "stroke-info", idle: "stroke-muted", unknown: "stroke-muted",
};

function Heartbeat({ minutes, headline }: { minutes: number[]; headline: MissionState }) {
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

function LastRecord({ card }: { card: MissionCard }) {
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

function LastRunLine({ card, run = card.lastRun }: { card: MissionCard; run?: MissionLastRun | null }) {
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
      {lastRun.runId ? <ExecutionHistoryLink runId={lastRun.runId} destination={lastRun.destinationProject ?? card.dir} /> : null}
    </div>
  );
}

// Item 5: the stuck/needs-you headlines get a free-precedence "last" line instead of
// LastRunLine — every other headline is unaffected.
function LastLine({ card }: { card: MissionCard }) {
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

function ExpandedCard({
  card, action, busy, onAction,
}: { card: MissionCard; action: PendingUiAction; busy: boolean; onAction: (url: string, body: unknown) => void }) {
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
                    {href ? (
                      <Link href={href} className="flex-none rounded border border-line-strong px-1.5 py-0.5 text-[10.5px] font-semibold text-body-ink">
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
                    {href ? (
                      <Link href={href} className="flex-none rounded border border-line-strong px-1.5 py-0.5 text-[10.5px] font-semibold text-body-ink">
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
                  {t("expanded.answerHint")}{" "}
                  {accessHref ? (
                    <Link href={accessHref} className="font-semibold text-brand">{t("expanded.openInTmux")}</Link>
                  ) : (
                    <span className="font-semibold text-muted">{t("expanded.openUnavailable")}</span>
                  )}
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
