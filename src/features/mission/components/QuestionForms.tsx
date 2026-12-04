"use client";

import { useTranslations } from "use-intl";
import { composeIndexedReply, type MissionPendingQuestion } from "@/lib/mission";
import { LIMITS } from "@/lib/workflow";
import { draftKeys, useAnswerDraft } from "@/components/mission/AnswerDrafts";
import { BTN_GHOST, BTN_PRIMARY } from "./cardStyles";

export function FreeformForm({ eventId, answerable, busy, onAction }: { eventId: number; answerable: boolean; busy: boolean; onAction: (url: string, body: unknown) => void }) {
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

export function GenericQuestionForm({ pendingQuestion, busy, onAction }: { pendingQuestion: MissionPendingQuestion; busy: boolean; onAction: (url: string, body: unknown) => void }) {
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
