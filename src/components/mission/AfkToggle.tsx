"use client";
import { apiFetch } from "@/api/client";

import { useTranslations } from "use-intl";
import { TriangleAlert } from "lucide-react";
import { useAfkPatchMutation, useAfkSettings } from "@/lib/afkQuery";
import { Switch } from "@/components/Switch";

// The one write on the whole dashboard (spec §2.4). POST /api/workflow/afk already audits its
// previous value as `workflow-afk-toggle` (setAfk, src/server/db/workflows.ts) — nothing here
// duplicates that.
export function AfkToggle() {
  const t = useTranslations("mission.afk");
  const query = useAfkSettings(10_000);
  // Strict HTTP status failure (allowNonOkJson: false) preserves the toggle's
  // original POST contract.
  const mutation = useAfkPatchMutation({ allowNonOkJson: false });
  const pending = mutation.isPending;
  const toggleFailed = mutation.isError;
  // `undefined` (GET still in flight), `query.isError` (GET failed at the HTTP/network level),
  // and `{ok:false}` (GET succeeded but the route itself reported failure) used to collapse into
  // the same `enabled === null`, so a failed source read looked identical to "loading" (hard rule
  // 3, cold review Finding 7, sharpened by round 3 Finding 9) — `isError` must win here too, not
  // just the `{ok:false}` envelope case.
  const sourceFailed = query.isError || (query.data !== undefined && !query.data.ok);
  const enabled = query.data?.ok ? query.data.data.enabled : null;

  function toggle() {
    if (enabled === null || pending) return;
    mutation.mutate({ enabled: !enabled });
  }

  const failed = sourceFailed || toggleFailed;
  const statusLabel = sourceFailed ? t("unavailable") : toggleFailed ? t("toggleFailed") : enabled === null ? t("loading") : null; // on/off: no caption, the switch says it (tooltip keeps t("on")/t("off"))

  return (
    <div className="flex items-center gap-2">
      <span className="text-[11px] font-semibold uppercase tracking-[.08em] text-muted">{t("label")}</span>
      <Switch
        checked={enabled === true}
        disabled={enabled === null || pending || sourceFailed}
        onChange={toggle}
        title={sourceFailed ? t("unavailable") : enabled === true ? t("on") : t("off")}
        aria-label={t("label")}
      />
      {failed ? <TriangleAlert className="h-3.5 w-3.5 flex-none text-warning" aria-hidden="true" /> : null}
      {statusLabel === null ? null : <span
        role="status"
        aria-live="polite"
        className={`text-[11px] font-bold ${failed ? "text-warning" : enabled ? "text-brand" : "text-muted"}`}
      >
        {statusLabel}
      </span>}
    </div>
  );
}
