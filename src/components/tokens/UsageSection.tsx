"use client";

import { useReducer, useState } from "react";
import { useLocale, useTranslations } from "next-intl";
import { SourceWarning } from "@/components/mission/SourceWarning";
import { RelativeTime } from "@/components/RelativeTime";
import { useTokensApi } from "@/lib/useTokensApi";
import {
  initialRangeSelection,
  isCollectionStale,
  isUnresolvedModel,
  nextRangeSelection,
  type RangeAction,
  type RangeSelection,
} from "@/lib/usage-display";
import {
  type NativeUsageSnapshot,
  type RangeKey,
  type UsageSlice,
} from "@/server/collectors/tokens-usage";
import type { SourceCoverage, SourceState } from "@/server/collectors/native-usage";

const RANGE_KEYS: RangeKey[] = ["7d", "30d", "90d"];
const UNKNOWN_MODEL_FILTER = "__unknown__";
const NO_PROJECT_FILTER = "__none__";
const DATA_COLORS = ["--data-coral", "--data-sage", "--data-amber", "--data-teal", "--data-plum"];

const fmtTokens = (n: number, locale: string) =>
  new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 1 }).format(n);
const fmtMoney = (n: number, currency: string, locale: string) =>
  new Intl.NumberFormat(locale, { style: "currency", currency }).format(n);

const STATE_STYLE: Record<SourceState, string> = {
  available: "bg-success-soft text-success",
  empty: "bg-surface-3 text-muted",
  indexing: "bg-warning-soft text-warning",
  unavailable: "bg-danger-soft text-danger",
  incompatible: "bg-danger-soft text-danger",
  disabled: "bg-surface-3 text-muted",
};

export function usagePath(
  range: RangeKey,
  agent: string,
  model: string,
  project = "",
  from = "",
  to = "",
): string {
  const params = from && to ? new URLSearchParams({ from, to }) : new URLSearchParams({ range });
  if (agent) params.set("agent", agent);
  if (model) params.set("model", model);
  if (project) params.set("project", project);
  return `usage?${params.toString()}`;
}

export const requestPath = (
  applied: RangeSelection["applied"],
  agent: string,
  model: string,
  project: string,
) =>
  applied.kind === "dates"
    ? usagePath("7d", agent, model, project, applied.from, applied.to)
    : usagePath(applied.preset, agent, model, project);

function BurnChart({ daily, locale }: { daily: NativeUsageSnapshot["daily"]; locale: string }) {
  const n = daily.length;
  const max = Math.max(1, ...daily.map((d) => d.tokens));
  const week = n <= 7;
  const labelEvery = Math.ceil(n / 7);
  const dateOpts: Intl.DateTimeFormatOptions = week
    ? { weekday: "short", timeZone: "UTC" }
    : { day: "2-digit", month: "2-digit", timeZone: "UTC" };
  const gap = n <= 31 ? "gap-[3px]" : n <= 90 ? "gap-px" : "gap-0";
  const axisOpts: Intl.DateTimeFormatOptions = {
    day: "2-digit",
    month: "2-digit",
    timeZone: "UTC",
    ...(n > 180 ? { year: "2-digit" as const } : {}),
  };
  const axisLabel = (date: string) =>
    new Date(`${date}T00:00:00Z`).toLocaleDateString(locale, axisOpts);
  const bars = (
    <div className={`flex h-[150px] items-end ${gap}`}>
      {daily.map((d, i) => {
        const last = i === n - 1;
        return (
          <div key={d.date} className="flex h-full min-w-0 flex-1 flex-col items-center justify-end gap-1.5">
            {week ? (
              <span className="font-mono text-[10.5px] text-muted">{fmtTokens(d.tokens, locale)}</span>
            ) : null}
            <div
              className={`w-full rounded-t-lg ${last ? "bg-brand" : ""}`}
              style={{
                height: `${Math.max(4, (d.tokens / max) * 100)}%`,
                background: last ? undefined : "linear-gradient(180deg, var(--warm-600), var(--warm-700))",
              }}
            />
            {n <= 90 ? (
              <span className="text-[11px] text-muted">
                {i % labelEvery === 0 || last
                  ? new Date(`${d.date}T00:00:00Z`).toLocaleDateString(locale, dateOpts)
                  : " "}
              </span>
            ) : null}
          </div>
        );
      })}
    </div>
  );
  if (n <= 90) return bars;
  return (
    <div className="flex flex-col gap-1.5">
      {bars}
      <div className="flex justify-between whitespace-nowrap text-[11px] text-muted">
        <span data-axis="label">{axisLabel(daily[0].date)}</span>
        <span data-axis="label">{axisLabel(daily[n - 1].date)}</span>
      </div>
    </div>
  );
}

function BreakdownPanel({
  title,
  slices,
  locale,
  currency,
  unknownLabel,
  unknownKey = UNKNOWN_MODEL_FILTER,
  showCost = true,
}: {
  title: string;
  slices: UsageSlice[];
  locale: string;
  currency: string | null;
  unknownLabel: string;
  unknownKey?: string;
  showCost?: boolean;
}) {
  const t = useTranslations("tokens.usage");
  const max = Math.max(1, ...slices.map((s) => s.tokens));
  return (
    <div className="flex min-w-0 flex-col gap-4 rounded-lg border border-line bg-surface px-5 py-[18px]">
      <span className="text-sm font-bold text-ink">{title}</span>
      {slices.length === 0 ? <span className="text-xs text-muted">{t("empty")}</span> : null}
      {slices.map((s, i) => {
        const color = `var(${DATA_COLORS[i % DATA_COLORS.length]})`;
        const name =
          s.name === unknownKey
            ? unknownLabel
            : unknownKey === UNKNOWN_MODEL_FILTER && isUnresolvedModel(s.name)
              ? `${s.name} ${t("unresolvedSuffix")}`
              : s.name;
        return (
          <div key={s.name} className="flex min-w-0 flex-col gap-[7px]">
            <div className="flex min-w-0 items-center gap-2">
              <span className="h-[9px] w-[9px] flex-none rounded-[3px]" style={{ background: color }} />
              <span className="min-w-0 truncate text-[12.5px] font-medium text-body-ink">{name}</span>
              <span className="ml-auto flex-none font-mono text-[11.5px] text-muted">{fmtTokens(s.tokens, locale)}</span>
              {showCost ? (
                <span className="w-[64px] flex-none text-right font-mono text-[11.5px] text-ink">
                  {s.cost !== null && s.currency ? fmtMoney(s.cost, s.currency, locale) : "—"}
                </span>
              ) : null}
            </div>
            <div className="h-[7px] overflow-hidden rounded-full bg-surface-inset">
              <div className="h-full rounded-full" style={{ width: `${(s.tokens / max) * 100}%`, background: color }} />
            </div>
          </div>
        );
      })}
      {showCost && slices.some((s) => s.cost === null) ? (
        <span className="text-[11px] text-muted">{currency ? t("partialCost") : t("costUnavailable")}</span>
      ) : null}
    </div>
  );
}

function CoverageRow({ source }: { source: SourceCoverage }) {
  const t = useTranslations("tokens.usage");
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-1 text-[11.5px]">
      <span className="font-semibold uppercase tracking-wide text-body-ink">{t(`source.${source.source}`)}</span>
      <span className={`rounded-full px-2 py-0.5 text-[10.5px] font-semibold ${STATE_STYLE[source.state]}`}>
        {t(`state.${source.state}`)}
      </span>
      {source.lastRefresh ? (
        <span className="text-muted">
          {t("lastRefresh")} <RelativeTime epochMs={source.lastRefresh * 1000} />
        </span>
      ) : null}
      {isCollectionStale(source, Date.now() / 1000) ? (
        <span className="rounded bg-surface-3 px-1.5 py-0.5 font-mono text-[10px] text-warning">
          {t("staleCollection")}
        </span>
      ) : null}
      {source.warnings.map((warning) => (
        <span key={warning} className="rounded bg-surface-3 px-1.5 py-0.5 font-mono text-[10px] text-warning">
          {t.has(`warning.${warning}`) ? t(`warning.${warning}`) : warning}
        </span>
      ))}
    </div>
  );
}

export function UsageSection() {
  const t = useTranslations("tokens.usage");
  const locale = useLocale();
  const today = new Date().toISOString().slice(0, 10); // UTC day, same basis as the server
  const [sel, dispatch] = useReducer(
    (s: RangeSelection, a: RangeAction) => nextRangeSelection(s, a, today),
    initialRangeSelection,
  );
  const [agent, setAgent] = useState("");
  const [model, setModel] = useState("");
  const [project, setProject] = useState("");
  const path = requestPath(sel.applied, agent, model, project);
  const { data, isError, dataUpdatedAt } = useTokensApi<NativeUsageSnapshot>(path, 60_000);
  const snapshot = data?.ok ? data.data : undefined;
  const sources = snapshot?.sources ?? [];
  const healthySources = sources.some((s) => s.state === "available" || s.state === "empty");
  const hasRetainedData = (snapshot?.costCoverage.total ?? 0) > 0;
  const allDisabled = sources.length > 0 && sources.every((s) => s.state === "disabled");
  const reporting = sources.some(
    (s) => s.state === "available" || s.state === "empty" || s.state === "indexing",
  );
  const anyFailed = sources.some((s) => s.state === "unavailable" || s.state === "incompatible");
  const everySourceUnavailable = !reporting && anyFailed;
  const showTotals = snapshot !== undefined && (hasRetainedData || reporting);
  const showData = snapshot !== undefined && (hasRetainedData || reporting);
  const sinceLabel = snapshot?.projectTotalsSince
    ? new Date(`${snapshot.projectTotalsSince}T00:00:00Z`).toLocaleDateString(locale, {
        month: "long",
        year: "numeric",
        timeZone: "UTC",
      })
    : "";

  return (
    <div className="flex min-w-0 flex-col gap-5">
      <div className="flex min-w-0 flex-wrap items-center gap-3">
        <div className="flex gap-1 rounded-full border border-line bg-surface-2 p-1">
          {RANGE_KEYS.map((r) => (
            <button
              key={r}
              onClick={() => dispatch({ type: "pickPreset", preset: r })}
              className={`h-[30px] rounded-full px-4 text-xs font-semibold ${sel.applied.kind === "preset" && sel.applied.preset === r ? "bg-brand text-on-brand" : "text-muted"}`}
            >
              {t(`period.${r}`)}
            </button>
          ))}
        </div>
        <label className="flex min-w-0 items-center gap-2 text-xs text-muted">
          {t("dateFrom")}
          <input
            type="date"
            value={sel.from}
            max={today}
            onChange={(event) => dispatch({ type: "setFrom", value: event.target.value })}
            className="h-[30px] rounded-md border border-line bg-surface px-2 text-xs text-body-ink"
          />
        </label>
        <label className="flex min-w-0 items-center gap-2 text-xs text-muted">
          {t("dateTo")}
          <input
            type="date"
            value={sel.to}
            max={today}
            onChange={(event) => dispatch({ type: "setTo", value: event.target.value })}
            className="h-[30px] rounded-md border border-line bg-surface px-2 text-xs text-body-ink"
          />
        </label>
        <label className="flex min-w-0 items-center gap-2 text-xs text-muted">
          {t("agent")}
          <select
            value={agent}
            onChange={(event) => setAgent(event.target.value)}
            className="h-[30px] max-w-[180px] rounded-md border border-line bg-surface px-2 text-xs text-body-ink"
          >
            <option value="">{t("allAgents")}</option>
            {(snapshot?.filters.agents ?? []).map((name) => (
              <option key={name} value={name}>{name}</option>
            ))}
          </select>
        </label>
        <label className="flex min-w-0 items-center gap-2 text-xs text-muted">
          {t("model")}
          <select
            value={model}
            onChange={(event) => setModel(event.target.value)}
            className="h-[30px] max-w-[200px] rounded-md border border-line bg-surface px-2 text-xs text-body-ink"
          >
            <option value="">{t("allModels")}</option>
            {(snapshot?.filters.models ?? []).map((name) => (
              <option key={name} value={name}>
                {name === UNKNOWN_MODEL_FILTER
                  ? t("unknownModel")
                  : isUnresolvedModel(name)
                    ? `${name} ${t("unresolvedSuffix")}`
                    : name}
              </option>
            ))}
          </select>
        </label>
        <label className="flex min-w-0 items-center gap-2 text-xs text-muted">
          {t("project")}
          <select
            value={project}
            onChange={(event) => setProject(event.target.value)}
            className="h-[30px] max-w-[200px] rounded-md border border-line bg-surface px-2 text-xs text-body-ink"
          >
            <option value="">{t("allProjects")}</option>
            {(snapshot?.filters.projects ?? []).map((name) => (
              <option key={name} value={name}>
                {name === NO_PROJECT_FILTER ? t("noProject") : name}
              </option>
            ))}
          </select>
        </label>
        {snapshot && showTotals ? (
          <div className="ml-auto flex min-w-0 flex-wrap items-baseline gap-2.5">
            <span className="text-[13px] text-muted">{t("total")}</span>
            <span className="font-display text-[26px] font-black text-ink">{fmtTokens(snapshot.totalTokens, locale)}</span>
            <span className="text-[11.5px] text-muted">
              {t("input")} {fmtTokens(snapshot.totalInput, locale)} · {t("output")} {fmtTokens(snapshot.totalOutput, locale)}
            </span>
            <span className="text-[13px] text-muted">·</span>
            <span className="font-display text-[26px] font-black text-brand">
              {snapshot.totalCost !== null && snapshot.costCurrency
                ? fmtMoney(snapshot.totalCost, snapshot.costCurrency, locale)
                : "—"}
            </span>
            <span className="text-[11px] text-muted">{t("cost")}</span>
          </div>
        ) : null}
      </div>

      {isError || (data !== undefined && !data.ok) ? (
        <SourceWarning
          label={t("unavailable")}
          aside={dataUpdatedAt ? <RelativeTime epochMs={dataUpdatedAt} /> : undefined}
        />
      ) : null}

      {snapshot ? (
        <>
          <div className="flex min-w-0 flex-col gap-2 rounded-lg border border-line bg-surface px-[18px] py-3.5">
            <span className="text-xs font-bold text-ink">{t("sources")}</span>
            {snapshot.sources.map((source) => (
              <CoverageRow key={source.source} source={source} />
            ))}
          </div>

          {everySourceUnavailable ? <SourceWarning label={t("allUnavailable")} /> : null}
          {allDisabled ? <SourceWarning label={t("allDisabled")} /> : null}
          {anyFailed && hasRetainedData ? (
            <span className="text-[11.5px] text-muted">{t("retainedData")}</span>
          ) : null}
          {showData ? (
            <>
              <div className="flex min-w-0 flex-col gap-[18px] rounded-lg border border-line bg-surface px-[22px] py-5">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <span className="text-sm font-bold text-ink">{t("dailyBurn")}</span>
                  <span className="text-[11px] text-muted">{t("sessions")}: {t("leadSessions")} {snapshot.sessions.lead} · {t("childSessions")} {snapshot.sessions.child}</span>
                </div>
                {snapshot.totalTokens === 0 ? (
                  <span className="text-xs text-muted">{t("empty")}</span>
                ) : (
                  <BurnChart daily={snapshot.daily} locale={locale} />
                )}
              </div>
              <div className="grid min-w-0 gap-4 lg:grid-cols-3">
                <BreakdownPanel title={t("byModel")} slices={snapshot.byModel} locale={locale} currency={snapshot.costCurrency} unknownLabel={t("unknownModel")} />
                <BreakdownPanel title={t("byAgent")} slices={snapshot.byAgent} locale={locale} currency={snapshot.costCurrency} unknownLabel={t("unknownModel")} />
                <BreakdownPanel title={t("byProject")} slices={snapshot.byProject} locale={locale} currency={snapshot.costCurrency} unknownKey={NO_PROJECT_FILTER} unknownLabel={t("noProject")} />
              </div>
            </>
          ) : null}

          {snapshot.projectTotals.length > 0 ? (
            <div className="flex min-w-0 flex-col gap-2">
              <BreakdownPanel
                title={
                  snapshot.projectTotalsSince
                    ? `${t("projectTotals")} · ${t("projectTotalsSince", { date: sinceLabel })}`
                    : t("projectTotals")
                }
                slices={snapshot.projectTotals.map((p) => ({ ...p, cost: null, currency: null, items: 0 }))}
                locale={locale} currency={null} showCost={false}
                unknownKey={NO_PROJECT_FILTER} unknownLabel={t("noProject")}
              />
              <span className="text-[11px] text-muted">{t("projectTotalsNote")}</span>
            </div>
          ) : null}

          <div className="flex flex-col gap-1 text-[11px] text-muted">
            <span>{t("utcNote")}</span>
            <span>{t("historyNote", { cutoff: snapshot.history.cutoffDay })}</span>
            <span>
              {t("cacheRead")} {snapshot.totalCacheRead === null ? "—" : fmtTokens(snapshot.totalCacheRead, locale)} ·{" "}
              {t("cacheWrite")} {snapshot.totalCacheWrite === null ? "—" : fmtTokens(snapshot.totalCacheWrite, locale)} ·{" "}
              {t("reasoning")} {snapshot.totalReasoning === null ? "—" : fmtTokens(snapshot.totalReasoning, locale)}
            </span>
            <span>{t("cacheNote")}</span>
            {snapshot.costCoverage.measured > 0 ? (
              <span>{t("costCoverage", { measured: snapshot.costCoverage.measured, total: snapshot.costCoverage.total })}</span>
            ) : null}
            {snapshot.costCoverage.unknownUnit > 0 ? (
              <span>{t("unknownUnitCost", { count: snapshot.costCoverage.unknownUnit })}</span>
            ) : null}
            {snapshot.mixedProjectionSessions > 0 ? (
              <span>{t("mixedProjection", { count: snapshot.mixedProjectionSessions })}</span>
            ) : null}
            {!healthySources && !everySourceUnavailable ? <span>{t("noHealthySource")}</span> : null}
          </div>
        </>
      ) : null}
    </div>
  );
}
