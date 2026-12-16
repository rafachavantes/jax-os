"use client";

import { useEffect, useState } from "react";
import { useLocale, useTranslations } from "use-intl";
import { Copy, ExternalLink } from "lucide-react";
import { SourceWarning } from "@/components/mission/SourceWarning";
import { toolStyles as css } from "@/components/tools/toolStyles";
import { useCheckUpdatesMutation, useUpdates } from "@/lib/updatesQuery";
import type { UpdateItem, UpdateSnapshot, UpdateStatus } from "@/types/updates";

const STATUS_LABEL: Record<UpdateStatus, string> = {
  up_to_date: "statusUpToDate",
  update_available: "statusUpdateAvailable",
  local_only: "statusLocalOnly",
  dev: "statusDev",
  not_installed: "statusNotInstalled",
  unavailable: "statusUnavailable",
};

const STATUS_CLASS: Record<UpdateStatus, string> = {
  up_to_date: "border-success bg-success/15 text-success",
  update_available: "border-warning bg-warning/15 text-warning",
  local_only: "border-line bg-surface-2 text-muted",
  dev: "border-line bg-surface-2 text-muted",
  not_installed: "border-line bg-surface-2 text-muted",
  unavailable: "border-line bg-surface-2 text-muted",
};

export function formatUpdateVersion(value: string | null): string {
  if (!value) return "—";
  if (value === "dev") return "dev";
  return value.startsWith("v") ? value : `v${value}`;
}

function formatCheckedAt(value: string, locale: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  try {
    return new Intl.DateTimeFormat(locale, { dateStyle: "medium", timeStyle: "short" }).format(date);
  } catch {
    return date.toISOString();
  }
}

export function UpdatesSection({ active = true }: { active?: boolean } = {}) {
  const t = useTranslations("tools.updates");
  const locale = useLocale();
  const updates = useUpdates(active);
  const check = useCheckUpdatesMutation();
  const [checkFailed, setCheckFailed] = useState(false);
  const [copied, setCopied] = useState<string | null>(null);

  const result = updates.data;
  const snapshot: UpdateSnapshot | null = result?.ok ? (result.data ?? null) : null;
  const unavailable = updates.isError || (result !== undefined && snapshot === null);
  const dataUpdatedAt = updates.dataUpdatedAt;

  useEffect(() => {
    if (dataUpdatedAt > 0 && updates.data?.ok) setCheckFailed(false);
  }, [dataUpdatedAt, updates.data]);

  const copy = async (command: string) => {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(command);
      setTimeout(() => setCopied(null), 1500);
    } catch {
      setCopied(null);
    }
  };

  const items: UpdateItem[] = snapshot ? [snapshot.jaxos, ...snapshot.agents] : [];
  const lastChecked = snapshot ? formatCheckedAt(snapshot.checkedAt, locale) : "";

  return (
    <section id="updates" className={css.sectionHeadingGap}>
      <div className={css.sectionHeading}>
        <div>
          <h2>{t("heading")}</h2>
          <p>{t("subtitle")}</p>
        </div>
        <button
          type="button"
          onClick={() =>
            check.mutate(undefined, {
              onSuccess: (value) => setCheckFailed(!value.ok),
              onError: () => setCheckFailed(true),
            })
          }
          disabled={check.isPending}
          className={css.primaryButton}
        >
          {check.isPending ? t("checking") : t("checkNow")}
        </button>
      </div>

      {unavailable ? <SourceWarning label={t("unavailableError")} /> : null}
      {checkFailed ? (
        <div role="alert" className={css.statusError}>
          {t("checkFailed")}
        </div>
      ) : null}
      {snapshot?.throttled ? <p className={css.hint}>{t("throttledNote")}</p> : null}

      {snapshot ? (
        <div className={css.card}>
          <div className="grid grid-cols-1 gap-2 p-4 text-[12px] text-ink min-[761px]:grid-cols-[minmax(0,1.2fr)_110px_110px_150px_minmax(0,1fr)] min-[761px]:items-center">
            <span className="hidden text-[11px] uppercase tracking-wide text-muted min-[761px]:block">{t("columnApp")}</span>
            <span className="hidden text-[11px] uppercase tracking-wide text-muted min-[761px]:block">{t("columnInstalled")}</span>
            <span className="hidden text-[11px] uppercase tracking-wide text-muted min-[761px]:block">{t("columnLatest")}</span>
            <span className="hidden text-[11px] uppercase tracking-wide text-muted min-[761px]:block">{t("columnStatus")}</span>
            <span className="hidden text-[11px] uppercase tracking-wide text-muted min-[761px]:block">{t("columnCommand")}</span>
            {items.map((item) => (
              <div key={item.id} className="contents">
                <span className="font-medium">{item.label}</span>
                <span className="font-mono text-[11.5px] text-body-ink">{formatUpdateVersion(item.currentVersion)}</span>
                <span className="font-mono text-[11.5px] text-body-ink">{formatUpdateVersion(item.latestVersion)}</span>
                <span className="flex flex-wrap items-center gap-1.5">
                  <span className={`inline-block w-fit rounded-full border px-2 py-0.5 text-[11px] ${STATUS_CLASS[item.status]}`}>
                    {t(STATUS_LABEL[item.status])}
                  </span>
                  {item.status === "update_available" && item.majorUpdate ? (
                    <span className="inline-block w-fit rounded-full border border-danger/30 bg-danger/15 px-2 py-0.5 text-[11px] text-danger">
                      {t("majorBadge")}
                    </span>
                  ) : null}
                </span>
                <span className="flex min-w-0 flex-wrap items-center gap-2">
                  <code className="min-w-0 break-all rounded bg-surface-2 px-2 py-1 font-mono text-[11px] text-body-ink">
                    {item.updateCommand}
                  </code>
                  <button
                    type="button"
                    onClick={() => void copy(item.updateCommand)}
                    title={t("copyCommand")}
                    aria-label={t("copyCommand")}
                    className={css.dialogClose}
                  >
                    <Copy className="h-3.5 w-3.5" />
                  </button>
                  {copied === item.updateCommand ? <span className="text-[11px] text-success">{t("copied")}</span> : null}
                  {item.releaseUrl ? (
                    <a
                      href={item.releaseUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-[11px] text-brand"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                      {t("releaseNotes")}
                    </a>
                  ) : null}
                  {item.error ? <span className="text-[11px] text-muted">{item.error}</span> : null}
                </span>
              </div>
            ))}
          </div>
          <p className="border-t border-line px-4 py-2.5 text-[11px] text-muted">
            {lastChecked ? t("lastChecked", { time: lastChecked }) : t("neverChecked")}
          </p>
        </div>
      ) : null}
    </section>
  );
}
