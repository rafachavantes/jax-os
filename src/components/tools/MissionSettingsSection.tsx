"use client";
import { apiFetch } from "@/api/client";

import { useState } from "react";
import type { QueryClient } from "@tanstack/react-query";
import { useTranslations } from "use-intl";
import type { Envelope } from "@/lib/api";
import { FORWARDABLE_EVENT_TYPES } from "@/lib/workflow";
import type { EventType } from "@/lib/workflow";
import { AFK_QUERY_KEY, patchAfk, useAfkPatchMutation, useAfkSettings } from "@/lib/afkQuery";

type AfkSettings = { enabled: boolean; forwardTypes: EventType[] };

export { AFK_QUERY_KEY };

// Mirrors postPrefsPatch's own optimistic-cache
// pattern exactly (src/lib/prefsAction.ts) — snapshot the afk query cache, patch forwardTypes
// optimistically so the checklist re-renders this same tick, POST, invalidate on success, roll
// back the pre-patch snapshot on failure. Resolves a plain boolean, not the Envelope — the
// component only needs a pass/fail flag for its one useState<boolean> (round 2 F3).
export type PostForwardTypesFn = (url: string, body: unknown) => Promise<Envelope<AfkSettings>>;

// review 3c7b4f9f1da2 F1: the injected `post` can reject (network failure) or throw during JSON
// parsing, not just resolve `{ok:false}` — wrap the call so any of those roll back the optimistic
// patch and resolve `false` the same way a server-reported failure does.
export async function postForwardTypes(
  queryClient: QueryClient,
  next: EventType[],
  post: PostForwardTypesFn = (url, body) =>
    apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((r) => r.json()),
): Promise<boolean> {
  const result = await patchAfk(queryClient, { forwardTypes: next }, { post });
  return result.ok;
}

// Pure add/remove — exported so the checkbox wiring is testable without a simulated DOM event
// (this codebase's component tests render static markup only, no jsdom/RTL).
export function computeForwardTypesToggle(current: EventType[], type: EventType, checked: boolean): EventType[] {
  if (checked) return current.includes(type) ? current : [...current, type];
  return current.filter((t) => t !== type);
}

// Exported (review 3c7b4f9f1da2 F3): the checkbox's own onChange wiring, pulled out so a test can
// invoke it directly and assert the POST body, the optimistic patch, and rollback on both
// `{ok:false}` and a rejected `post` — a static-markup render can't simulate a click to reach it.
export async function handleForwardTypeToggle(
  deps: { queryClient: QueryClient; current: EventType[]; type: EventType; checked: boolean; post?: PostForwardTypesFn },
  setSaving: (v: boolean) => void,
  setFailed: (v: boolean) => void,
): Promise<void> {
  const next = computeForwardTypesToggle(deps.current, deps.type, deps.checked);
  setSaving(true);
  try {
    setFailed(!(await postForwardTypes(deps.queryClient, next, deps.post)));
  } finally {
    setSaving(false);
  }
}

// Exported (plan review round 2 F3): isolates the failed-save caption's conditional render so a
// renderToStaticMarkup test can force both branches directly — the flag itself lives in the
// parent's own useState<boolean>, set from postForwardTypes' resolved boolean.
export function ForwardTypesFailedCaption({ failed, t }: { failed: boolean; t: (key: string) => string }) {
  return failed ? <span className="text-[11px] text-danger">{t("forwardTypesSaveFailed")}</span> : null;
}

// label key per forwardable type. FORWARDABLE_EVENT_TYPES stays the single
// source of which SIX types exist and their render order — this map only adds the copy key.
const FORWARD_TYPE_LABEL_KEYS: Partial<Record<EventType, string>> = {
  question: "forwardTypeQuestion",
  "attention-needed": "forwardTypeAttentionNeeded",
  "mission-finished": "forwardTypeMissionFinished",
  "run-finished": "forwardTypeRunFinished",
  "merge-approved": "forwardTypeMergeApproved",
  "mission-status-updated": "forwardTypeMissionStatusUpdated",
};

export function MissionSettingsSection({ initialForwardSaving = false, active = true }: { initialForwardSaving?: boolean; active?: boolean }) {
  const t = useTranslations("tools");

  const afkQuery = useAfkSettings(30_000, active);
  // No component-local draft (plan review round 2 F2): the checklist reads straight off the
  // query cache, which postForwardTypes patches optimistically and rolls back on failure.
  const forwardTypes = afkQuery.data?.ok ? afkQuery.data.data.forwardTypes : null;
  const [forwardFailed, setForwardFailed] = useState(false);
  // review 3c7b4f9f1da2 F2: disables the whole checklist for the duration of a save so overlapping
  // toggles can't commit out of order (each POST writes the complete array).
  const [forwardSaving, setForwardSaving] = useState(initialForwardSaving);

  const afkMutation = useAfkPatchMutation();

  function toggleForwardType(type: EventType, checked: boolean) {
    if (forwardTypes === null) return;
    setForwardSaving(true);
    setForwardFailed(false);
    afkMutation.mutate(
      { forwardTypes: computeForwardTypesToggle(forwardTypes, type, checked) },
      {
        onSuccess: () => setForwardSaving(false),
        onError: () => { setForwardSaving(false); setForwardFailed(true); },
      },
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-[.08em] text-muted">{t("forwardTypesTitle")}</span>
        <div className="flex flex-col gap-1">
          {FORWARDABLE_EVENT_TYPES.map((type) => {
            const labelKey = FORWARD_TYPE_LABEL_KEYS[type];
            if (!labelKey) return null;
            return (
              <label key={type} className="flex items-center gap-2 text-[12.5px]">
                <input type="checkbox" data-forward-type={type} checked={forwardTypes?.includes(type) ?? false}
                  disabled={afkQuery.isError || forwardTypes === null || forwardSaving}
                  onChange={(e) => void toggleForwardType(type, e.target.checked)} />
                {t(labelKey)}
              </label>
            );
          })}
        </div>
        <ForwardTypesFailedCaption failed={forwardFailed} t={t} />
      </div>
    </div>
  );
}
