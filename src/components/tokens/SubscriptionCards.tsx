"use client";

import { useEffect, useState } from "react";
import { useTranslations } from "use-intl";
import { SourceWarning } from "@/components/mission/SourceWarning";
import { RelativeTime } from "@/components/RelativeTime";
import { retainOkMeta } from "@/lib/api";
import { meterColorClass } from "@/lib/format";
import { useGeneralSettings } from "@/lib/settingsQuery";
import { effectiveSubscriptions } from "@/types/settings";
import { useTokensApi } from "@/lib/useTokensApi";
import type { ProviderUsage, RateWindow, SubscriptionsPayload } from "@/types/tokens";

// shortName: the label under each topbar ring — brand names, untranslated.
export const PROVIDERS = [
  { key: "anthropic", name: "Anthropic", shortName: "Claude" },
  { key: "codex", name: "OpenAI Codex", shortName: "Codex" },
  { key: "opencode", name: "OpenCode GO", shortName: "Go" },
  { key: "gemini", name: "Google Gemini", shortName: "Gemini" },
] as const;

function WindowBar({ label, win }: { label: string; win: RateWindow | null }) {
  const t = useTranslations("tokens.subscriptions");
  if (!win) return null;
  const pct = Math.min(100, Math.max(0, win.usedPercent));
  const color = meterColorClass(pct);
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-baseline gap-2">
        <span className="text-xs text-muted">{label}</span>
        <span className="ml-auto font-mono text-[11.5px] text-ink">{pct}%</span>
      </div>
      <div className="h-[7px] overflow-hidden rounded-full bg-surface-inset">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      {win.resetsAt ? (
        <span className="text-[10.5px] text-muted">
          {t("resets")} <RelativeTime epochMs={Date.parse(win.resetsAt)} />
        </span>
      ) : null}
    </div>
  );
}

function ProviderCard({
  name, providerKey, usage, error, fetchFailed, updatedAt,
}: {
  name: string;
  providerKey: string;
  usage: ProviderUsage | undefined;
  error: string | undefined;
  fetchFailed: boolean;
  updatedAt?: number;
}) {
  const t = useTranslations("tokens.subscriptions");
  return (
    <div className="flex flex-col gap-4 rounded-lg border border-line bg-surface px-5 py-[18px]">
      <div className="flex items-center gap-2">
        <span className="text-sm font-bold text-ink">{name}</span>
        {usage?.plan ? (
          <span className="rounded-full border border-brand-soft-border bg-brand-soft px-[7px] py-0.5 text-[10px] font-bold uppercase tracking-[.06em] text-brand">
            {usage.plan}
          </span>
        ) : null}
      </div>
      {fetchFailed || error ? (
        <SourceWarning
          label={t("unavailable")}
          detail={error ? errorText(t, providerKey, error) : t("errors.generic")}
          aside={usage && updatedAt ? <RelativeTime epochMs={updatedAt} /> : undefined}
        />
      ) : null}
      {!usage && !fetchFailed && !error ? (
        <span className="text-xs text-muted">{t("loading")}</span>
      ) : usage ? (
        <>
          <WindowBar label={t("fiveHour")} win={usage.fiveHour} />
          <WindowBar label={t("weekly")} win={usage.weekly} />
          <WindowBar label={t("monthly")} win={usage.monthly ?? null} />
          {usage.models.map((m) => (
            <WindowBar
              key={m.name}
              label={usage.provider === "gemini" ? t("modelQuota", { name: m.name }) : `${m.name} · ${t("weekly")}`}
              win={m.weekly}
            />
          ))}
        </>
      ) : null}
    </div>
  );
}

// Known error keys map to localized hints; anything else shows generic + raw key.
function errorText(t: ReturnType<typeof useTranslations>, provider: string, error: string): string {
  if (error === "expired" || error === "missing-credentials") return t(`errors.${error}.${provider}`);
  if (error === "rate-limited") return t("errors.rate-limited");
  return `${t("errors.generic")} (${error})`;
}

type HeldProviders = Partial<Record<(typeof PROVIDERS)[number]["key"], { data: ProviderUsage; updatedAt: number }>>;

// Fold every successful provider snapshot into the held map. Two identical successful
// polls still advance updatedAt; a later failure leaves the retained success untouched.
export function mergeHeld(prev: HeldProviders, payload: SubscriptionsPayload, now: number): HeldProviders {
  let changed = false;
  const next = { ...prev };
  for (const p of PROVIDERS) {
    const incoming = payload[p.key];
    if (!incoming) continue;
    const retained = retainOkMeta(prev[p.key], incoming, now);
    if (retained.data && !retained.error) {
      next[p.key] = { data: retained.data, updatedAt: retained.updatedAt ?? now };
      changed = true;
    }
  }
  return changed ? next : prev;
}

export function SubscriptionCards() {
  const { data: settings } = useGeneralSettings();
  const subscriptions = settings?.ok === true && settings.data?.integrations
    ? effectiveSubscriptions(settings.data.integrations)
    : null;
  const anyEnabled = Boolean(subscriptions
    && (subscriptions.claude || subscriptions.codex || subscriptions.opencodeGo || subscriptions.agy));
  const { data, isError, dataUpdatedAt } = useTokensApi<SubscriptionsPayload>("subscriptions", 60_000, anyEnabled);
  // one card per experimental meter — a disabled provider's card is not rendered.
  const enabledKeys = new Set<string>();
  if (subscriptions?.claude) enabledKeys.add("anthropic");
  if (subscriptions?.codex) enabledKeys.add("codex");
  if (subscriptions?.opencodeGo) enabledKeys.add("opencode");
  if (subscriptions?.agy) enabledKeys.add("gemini");
  const payload = data?.ok ? data.data : undefined;
  const envelopeFailed = isError && !payload;
  const [hold, setHold] = useState<HeldProviders>({});
  const now = dataUpdatedAt || Date.now();
  // Two identical successful polls must still advance the held last-success timestamp;
  // render reads state only, the effect owns the write.
  useEffect(() => {
    if (!payload) return;
    setHold((prev) => {
      const next = mergeHeld(prev, payload, now);
      return next === prev ? prev : next;
    });
  }, [data, dataUpdatedAt, now, payload]);
  return (
    <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
      {PROVIDERS.filter((p) => enabledKeys.has(p.key)).map((p) => {
        const incoming = payload?.[p.key];
        const retained = incoming
          ? retainOkMeta(hold[p.key], incoming, now)
          : { data: hold[p.key]?.data, error: undefined as string | undefined, updatedAt: hold[p.key]?.updatedAt };
        return (
          <ProviderCard
            key={p.key}
            name={p.name}
            providerKey={p.key}
            usage={retained.data}
            error={retained.error}
            fetchFailed={envelopeFailed}
            updatedAt={retained.updatedAt}
          />
        );
      })}
    </div>
  );
}
