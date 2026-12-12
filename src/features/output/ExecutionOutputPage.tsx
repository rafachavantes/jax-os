"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, Bot, GitBranch, Lock, RefreshCw } from "lucide-react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router";
import { useTranslations } from "use-intl";
import { SourceWarning } from "@/components/mission/SourceWarning";
import { fetchEnvelope } from "@/lib/api";
import { diffUrl } from "@/lib/diffUrl";
import { outputApiUrl } from "@/lib/outputUrl";
import type { ExecutionOutcome } from "@/lib/executions";
import type { OutputEvent, RunOutputResponse } from "@/types/output";
import { OutputRawView, formatBytes } from "./OutputRawView";
import { OutputTimeline, isEventExpanded, matchesOutputFilter, type BatchExpand, type OutputFilter } from "./OutputTimeline";

const EMPTY_EVENTS: OutputEvent[] = [];

const KNOWN_ERROR_CODES = new Set([
  "invalid-params",
  "project-discovery-incomplete",
  "unknown-project",
  "ambiguous-project",
  "outside-allowlist",
  "run-not-found",
  "invalid-manifest",
  "output-read-failed",
  "unavailable",
]);

const OUTCOME_TONE: Record<ExecutionOutcome, string> = {
  open: "border-info/40 bg-info-soft text-info",
  success: "border-success/40 bg-success-soft text-success",
  failure: "border-danger/40 bg-danger-soft text-danger",
  blocked: "border-warning/40 bg-warning-soft text-warning",
  cancelled: "border-line-strong bg-surface-2 text-muted",
  interrupted: "border-line-strong bg-surface-2 text-muted",
  approve: "border-success/40 bg-success-soft text-success",
  "approve-with-changes": "border-warning/40 bg-warning-soft text-warning",
  reject: "border-danger/40 bg-danger-soft text-danger",
  unknown: "border-line-strong bg-surface-2 text-muted",
};

type GraceState = {
  runKey: string;
  wasRunning: boolean;
  gracePollsRemaining: number;
  exhausted: boolean;
  lastProcessedUpdatedAt: number;
};

const EMPTY_GRACE: GraceState = {
  runKey: "",
  wasRunning: false,
  gracePollsRemaining: 0,
  exhausted: false,
  lastProcessedUpdatedAt: 0,
};

function resolveInAppOrigin(state: unknown): string | null {
  if (state && typeof state === "object" && "from" in state) {
    const from = (state as { from?: unknown }).from;
    if (typeof from === "string" && from.startsWith("/") && !from.startsWith("//")) {
      return from;
    }
  }
  return null;
}

function hasBrowserHistoryBack(): boolean {
  if (typeof window === "undefined") return true;
  const state = (window.history as { state?: unknown } | undefined)?.state;
  if (state && typeof state === "object" && "idx" in state) {
    const idx = (state as { idx?: unknown }).idx;
    if (typeof idx === "number") return idx > 0;
  }
  return true;
}

function formatElapsed(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  const two = (n: number) => String(n).padStart(2, "0");
  return hours > 0 ? `${hours}:${two(minutes)}:${two(seconds)}` : `${two(minutes)}:${two(seconds)}`;
}

function formatRelativeShort(ms: number): string {
  const seconds = Math.max(0, Math.floor(ms / 1000));
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m`;
  return `${Math.floor(minutes / 60)}h`;
}

function compactNumber(value: number): string {
  if (!Number.isFinite(value)) return "0";
  if (value < 1000) return String(value);
  return `${(value / 1000).toFixed(1)}k`;
}

function elapsedMsOf(data: RunOutputResponse, nowMs: number): number | null {
  if (data.running) {
    const start = data.startedAt ? Date.parse(data.startedAt) : NaN;
    return Number.isFinite(start) ? nowMs - start : null;
  }
  if (data.durationMs !== undefined && Number.isFinite(data.durationMs)) return data.durationMs;
  const start = data.startedAt ? Date.parse(data.startedAt) : NaN;
  const finish = data.finishedAt ? Date.parse(data.finishedAt) : NaN;
  if (Number.isFinite(start) && Number.isFinite(finish) && finish >= start) return finish - start;
  return null;
}

function Banner({
  tone,
  title,
  body,
}: {
  tone: "info" | "warning" | "muted";
  title: string;
  body: string;
}) {
  const toneClass = tone === "warning"
    ? "border-warning/30 bg-warning-soft/40 text-ink"
    : tone === "info"
      ? "border-info/30 bg-info-soft/40 text-ink"
      : "border-line bg-surface-2 text-muted";
  return (
    <div role="status" className={`rounded-lg border px-3.5 py-2.5 text-[12px] ${toneClass}`}>
      <div className="font-semibold">{title}</div>
      <div className="mt-0.5 whitespace-pre-wrap break-words">{body}</div>
    </div>
  );
}

export function ExecutionOutputPage() {
  const t = useTranslations("output");
  const location = useLocation();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();

  const project = searchParams.get("project") ?? "";
  const run = (searchParams.get("run") ?? "").trim();
  const runKey = `${project}\0${run}`;
  const hasTarget = project !== "" && run !== "";

  const inAppOrigin = resolveInAppOrigin(location.state);
  const backHref = inAppOrigin ?? "/executions";
  const shouldPopHistory = inAppOrigin !== null && hasBrowserHistoryBack();
  const showDiffLink = (project === project.trim()) && run !== "";

  const [graceState, setGraceState] = useState<GraceState>(EMPTY_GRACE);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [viewMode, setViewMode] = useState<"timeline" | "plain">("timeline");
  const [filter, setFilter] = useState<OutputFilter>("all");
  const [expandedOverrides, setExpandedOverrides] = useState<Record<string, boolean>>({});
  const [batchExpand, setBatchExpand] = useState<BatchExpand>("default");
  const [autoFollowMode, setAutoFollowMode] = useState<"on" | "scroll-paused" | "off">("off");
  const autoFollow = autoFollowMode === "on";
  const autoFollowRunKeyRef = useRef<string | null>(null);
  const identityRef = useRef<{
    runKey: string;
    terminal: boolean;
    fileBytes: number;
    jaxflowOmitted: boolean;
  } | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const programmaticScrollRef = useRef(false);

  const query = useQuery({
    queryKey: ["executions-output", project, run],
    queryFn: ({ signal }) => fetchEnvelope<RunOutputResponse>(outputApiUrl({ project, run }), signal),
    enabled: hasTarget,
    retry: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    refetchIntervalInBackground: false,
    refetchInterval: (q) => {
      if (q.state.status === "error") return false;
      const payload = q.state.data?.data;
      if (!payload) return false;
      if (payload.running) return payload.liveCaptureCapped ? 15_000 : 3_000;
      if (
        graceState.runKey === runKey
        && graceState.wasRunning
        && graceState.gracePollsRemaining > 0
        && !payload.terminal
        && payload.outcome === "open"
        && payload.workerObservation === "no-worker-observed"
      ) {
        return 2_000;
      }
      return false;
    },
  });

  const data = query.data?.data;

  useEffect(() => {
    setGraceState((prev) => {
      const base = prev.runKey === runKey
        ? prev
        : { runKey, wasRunning: false, gracePollsRemaining: 0, exhausted: false, lastProcessedUpdatedAt: 0 };
      if (query.status === "error") {
        return { ...base, gracePollsRemaining: 0, exhausted: true, lastProcessedUpdatedAt: query.dataUpdatedAt };
      }
      if (!data || query.dataUpdatedAt === 0 || query.dataUpdatedAt === base.lastProcessedUpdatedAt) {
        return base;
      }
      if (data.running) {
        return { runKey, wasRunning: true, gracePollsRemaining: 0, exhausted: false, lastProcessedUpdatedAt: query.dataUpdatedAt };
      }
      if (data.terminal) {
        return { runKey, wasRunning: false, gracePollsRemaining: 0, exhausted: false, lastProcessedUpdatedAt: query.dataUpdatedAt };
      }
      if (!data.terminal && data.outcome === "open" && data.workerObservation === "no-worker-observed") {
        if (base.wasRunning && !base.exhausted) {
          if (base.gracePollsRemaining === 0) {
            return { ...base, gracePollsRemaining: 3, lastProcessedUpdatedAt: query.dataUpdatedAt };
          }
          if (base.gracePollsRemaining > 1) {
            return { ...base, gracePollsRemaining: base.gracePollsRemaining - 1, lastProcessedUpdatedAt: query.dataUpdatedAt };
          }
          return { ...base, gracePollsRemaining: 0, exhausted: true, lastProcessedUpdatedAt: query.dataUpdatedAt };
        }
      }
      return { ...base, lastProcessedUpdatedAt: query.dataUpdatedAt };
    });
  }, [runKey, query.dataUpdatedAt, query.status, data]);

  useEffect(() => {
    if (data?.running !== true || query.isError) return;
    const timer = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [data?.running, query.isError]);

  useEffect(() => {
    if (!data) return;
    if (autoFollowRunKeyRef.current === runKey) return;
    autoFollowRunKeyRef.current = runKey;
    setAutoFollowMode(data.running ? "on" : "off");
  }, [data, runKey]);

  useEffect(() => {
    if (!data) return;
    const prev = identityRef.current;
    const next = {
      runKey,
      terminal: data.terminal,
      fileBytes: data.fileBytes,
      jaxflowOmitted: data.jaxflowOmitted,
    };
    if (
      prev !== null
      && (prev.runKey !== next.runKey
        || (!prev.terminal && next.terminal)
        || next.fileBytes < prev.fileBytes
        || (!prev.jaxflowOmitted && next.jaxflowOmitted))
    ) {
      setExpandedOverrides({});
      setBatchExpand("default");
    }
    identityRef.current = next;
  }, [data, runKey]);

  useEffect(() => {
    if (!autoFollow) return;
    const el = scrollRef.current;
    if (!el) return;
    programmaticScrollRef.current = true;
    el.scrollTop = el.scrollHeight;
    queueMicrotask(() => {
      programmaticScrollRef.current = false;
    });
  }, [autoFollow, query.dataUpdatedAt]);

  function handleScroll() {
    if (programmaticScrollRef.current) return;
    const el = scrollRef.current;
    if (!el) return;
    const distance = (el.scrollHeight ?? 0) - (el.scrollTop ?? 0) - (el.clientHeight ?? 0);
    setAutoFollowMode((prev) => {
      if (prev === "off") return "off";
      return distance <= 80 ? "on" : "scroll-paused";
    });
  }

  function jumpToLatest() {
    const el = scrollRef.current;
    setAutoFollowMode("on");
    if (!el) return;
    programmaticScrollRef.current = true;
    el.scrollTop = el.scrollHeight;
    queueMicrotask(() => {
      programmaticScrollRef.current = false;
    });
  }

  const events = useMemo(() => data?.events ?? EMPTY_EVENTS, [data?.events]);
  const eventsRef = useRef(events);
  eventsRef.current = events;
  const batchExpandRef = useRef(batchExpand);
  batchExpandRef.current = batchExpand;

  const toggleEvent = useCallback((id: string) => {
    const event = eventsRef.current.find((ev) => ev.id === id);
    if (!event) return;
    setExpandedOverrides((prev) => ({
      ...prev,
      [id]: !isEventExpanded(event, prev, batchExpandRef.current),
    }));
  }, []);

  const resetFilter = useCallback(() => setFilter("all"), []);

  function localizedError(message: string): string {
    const code = KNOWN_ERROR_CODES.has(message) ? message : "unavailable";
    return t(`errors.${code}`);
  }

  const filterCounts: Record<OutputFilter, number> = {
    all: events.length,
    tools: events.filter((ev) => matchesOutputFilter(ev, "tools")).length,
    messages: events.filter((ev) => matchesOutputFilter(ev, "messages")).length,
    thinking: events.filter((ev) => matchesOutputFilter(ev, "thinking")).length,
    errors: events.filter((ev) => matchesOutputFilter(ev, "errors")).length,
  };

  const backButton = (
    <Link
      to={backHref}
      onClick={(event) => {
        if (
          shouldPopHistory
          && !event.defaultPrevented
          && event.button === 0
          && !event.metaKey
          && !event.altKey
          && !event.ctrlKey
          && !event.shiftKey
        ) {
          event.preventDefault();
          void navigate(-1);
        }
      }}
      className="inline-flex min-h-8 items-center gap-1.5 rounded-md border border-line px-2.5 py-1 text-[12px] font-medium text-body-ink transition-colors hover:bg-surface-2 hover:text-ink"
    >
      <ArrowLeft className="h-3.5 w-3.5" aria-hidden />
      {t("back")}
    </Link>
  );

  if (!hasTarget) {
    return (
      <div className="mx-auto flex h-full min-h-[520px] w-full max-w-[1600px] flex-col gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {backButton}
        </div>
        <SourceWarning label={t("missingParams")} />
        <div>
          <Link to="/executions" className="text-[12.5px] font-semibold text-brand">
            {t("backToExecutions")}
          </Link>
        </div>
      </div>
    );
  }

  if (!data && query.isLoading) {
    return (
      <div className="mx-auto flex h-full min-h-[520px] w-full max-w-[1600px] flex-col gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {backButton}
        </div>
        <div className="flex flex-col gap-2 rounded-lg border border-line bg-surface p-5">
          <div className="h-4 w-48 animate-pulse rounded bg-surface-2" />
          <p className="text-[12.5px] text-muted">{t("loading")}</p>
        </div>
      </div>
    );
  }

  if (!data && query.isError) {
    return (
      <div className="mx-auto flex h-full min-h-[520px] w-full max-w-[1600px] flex-col gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {backButton}
        </div>
        <SourceWarning
          label={t("errors.loadErrorTitle")}
          detail={localizedError(query.error instanceof Error ? query.error.message : "unavailable")}
        />
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => void query.refetch()}
            className="rounded-md border border-line px-3 py-1.5 text-[12px] font-medium text-body-ink hover:bg-surface-2"
          >
            {t("retry")}
          </button>
          <Link to="/executions" className="text-[12.5px] font-semibold text-brand">
            {t("backToExecutions")}
          </Link>
        </div>
      </div>
    );
  }

  if (!data) return null;

  const warnings = data.warnings ?? [];
  const elapsed = elapsedMsOf(data, nowMs);
  const lastOutputMs = data.lastOutputAt ? Date.parse(data.lastOutputAt) : NaN;
  const idleMs = Number.isFinite(lastOutputMs) ? Math.max(0, nowMs - lastOutputMs) : null;
  const silent = data.running
    && !data.liveCaptureCapped
    && data.coverageHint !== "stderr-only"
    && idleMs !== null
    && idleMs >= 120_000;
  const errorCount = data.summary.toolErrors + data.summary.errors;
  const tokens = data.summary.tokens;
  const hasTokens = (tokens.input ?? 0) > 0 || (tokens.output ?? 0) > 0;
  const truncated = data.tailTruncated || data.eventsTruncated || data.jaxflowOmitted;
  const truncationLines = [
    data.tailTruncated
      ? t("banners.truncatedWindow", { read: formatBytes(data.readBytes), total: formatBytes(data.fileBytes) })
      : null,
    data.eventsTruncated
      ? t("banners.truncatedEvents", {
          shown: events.length,
          total: Math.max(data.totalEventsParsed, events.length),
        })
      : null,
    data.jaxflowOmitted ? t("banners.jaxflowOmitted") : null,
  ].filter((line): line is string => Boolean(line));

  const statusBadge = data.running ? (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-success/40 bg-success-soft px-2.5 py-0.5 text-[11px] font-semibold text-success">
      <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-success" aria-hidden />
      {t("live")}
    </span>
  ) : !data.terminal && (data.workerObservation === "no-worker-observed" || data.workerObservation === "unknown") ? (
    <span className="inline-flex items-center rounded-full border border-warning/40 bg-warning-soft px-2.5 py-0.5 text-[11px] font-semibold text-warning">
      {data.workerObservation === "unknown" ? t("statusUnconfirmed") : t("workerNotObserved")}
    </span>
  ) : (
    <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${OUTCOME_TONE[data.outcome] ?? OUTCOME_TONE.unknown}`}>
      {t(`outcome.${data.outcome}`)}
    </span>
  );

  const body = (() => {
    if (data.outputState === "missing") {
      const text = data.running
        ? t("empty.missingRunning")
        : data.terminal
          ? t("empty.missingTerminal")
          : t("empty.missingUnconfirmed");
      return (
        <div className="rounded-lg border border-line bg-surface px-6 py-8 text-center text-[13px] text-muted">
          {text}
        </div>
      );
    }
    if (data.outputState === "empty" || events.length === 0) {
      const text = data.running
        ? t("empty.waitingFirstOutput")
        : data.terminal
          ? (data.fileBytes > 0 ? t("empty.noEventsTerminal") : t("empty.emptyTerminal"))
          : (data.fileBytes > 0 ? t("empty.noEventsUnconfirmed") : t("empty.emptyUnconfirmed"));
      return (
        <div className="flex flex-col items-center gap-2 rounded-lg border border-line bg-surface px-6 py-8 text-center">
          {data.running ? <span className="h-2 w-2 animate-pulse rounded-full bg-info" aria-hidden /> : null}
          <p className="text-[13px] text-muted">{text}</p>
        </div>
      );
    }
    if (viewMode === "plain") {
      return (
        <OutputRawView
          key={runKey}
          events={events}
          autoFollow={autoFollow}
          fileBytes={data.fileBytes}
          readBytes={data.readBytes}
          totalEventsParsed={data.totalEventsParsed}
          tailTruncated={data.tailTruncated}
          eventsTruncated={data.eventsTruncated}
          jaxflowOmitted={data.jaxflowOmitted}
        />
      );
    }
    return (
      <OutputTimeline
        events={events}
        filter={filter}
        expandedOverrides={expandedOverrides}
        batchExpand={batchExpand}
        onToggle={toggleEvent}
        onResetFilter={resetFilter}
      />
    );
  })();

  return (
    <div className="mx-auto flex h-full min-h-[520px] w-full max-w-[1600px] flex-col gap-3 [animation:jax-rise_.4s_ease]">
      <header className="sticky top-0 z-10 flex flex-col gap-2 rounded-lg border border-line bg-surface/95 px-3.5 py-2.5 backdrop-blur">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          {backButton}
          {statusBadge}
          <span className="min-w-0 [overflow-wrap:anywhere] font-display text-sm tracking-wide text-ink">{data.project}</span>
          <span className="rounded border border-line bg-surface-2 px-1.5 py-0.5 text-[10.5px] font-semibold text-muted">
            {t(`kind.${data.runKind}`)}
          </span>
          <span className="rounded bg-surface-2 px-2 py-0.5 font-mono text-[11px] text-muted">{data.runId}</span>
          {data.runtime || data.model ? (
            <span className="inline-flex max-w-full min-w-0 items-center gap-1 rounded border border-line bg-surface-2 px-1.5 py-0.5 text-[10.5px] text-muted">
              <Bot className="h-3 w-3 flex-none" aria-hidden />
              <span className="min-w-0 truncate">{[data.runtime, data.model].filter(Boolean).join(" · ")}</span>
            </span>
          ) : null}
          {data.branch ? (
            <span className="inline-flex max-w-[220px] items-center gap-1 truncate rounded border border-line bg-surface-2 px-1.5 py-0.5 font-mono text-[10.5px] text-muted">
              <GitBranch className="h-3 w-3 flex-none" aria-hidden />
              <span className="min-w-0 truncate">{data.branch}</span>
            </span>
          ) : null}
          <div className="ml-auto flex flex-wrap items-center gap-2">
            {showDiffLink && (data.runKind === "build" || data.runKind === "diff") ? (
              <Link
                to={diffUrl({ project, run })}
                state={{ from: `${location.pathname}${location.search}` }}
                className="text-[11.5px] font-semibold text-brand hover:underline"
              >
                {t("viewDiff")}
              </Link>
            ) : null}
            <span className="inline-flex items-center gap-1 rounded-full border border-line bg-surface-2 px-2.5 py-0.5 text-[11px] text-muted">
              <Lock className="h-3 w-3" aria-hidden />
              {t("readOnlySealed")}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded-lg border border-line bg-surface-2/60 px-3 py-2 text-[11.5px] text-muted">
          <span>
            <span className="font-semibold text-body-ink">{t("metrics.elapsed")}:</span>{" "}
            {elapsed !== null ? formatElapsed(elapsed) : "—"}
          </span>
          <span className={silent ? "text-warning" : undefined}>
            <span className="font-semibold text-body-ink">{t("metrics.lastOutput")}:</span>{" "}
            {idleMs === null || !data.lastOutputAt
              ? t("metrics.noOutputYet")
              : t("metrics.ago", { value: formatRelativeShort(idleMs) })}
            {silent && idleMs !== null ? ` · ${t("metrics.silentFor", { value: formatRelativeShort(idleMs) })}` : ""}
          </span>
          <span>
            <span className="font-semibold text-body-ink">{t("metrics.tools")}:</span> {data.summary.toolCalls}
            {errorCount > 0 ? (
              <span className="ml-1.5 rounded border border-danger/40 bg-danger-soft px-1.5 py-0.5 text-[10px] font-semibold text-danger">
                {t("metrics.toolErrors", { count: errorCount })}
              </span>
            ) : null}
          </span>
          <span>
            <span className="font-semibold text-body-ink">{t("metrics.messages")}:</span> {data.summary.messages}
          </span>
          {hasTokens ? (
            <span>
              <span className="font-semibold text-body-ink">{t("metrics.tokens")}:</span>{" "}
              {t("metrics.tokensValue", {
                input: compactNumber(tokens.input ?? 0),
                output: compactNumber(tokens.output ?? 0),
              })}
            </span>
          ) : null}
          <span>
            <span className="font-semibold text-body-ink">{t("metrics.logSize")}:</span> {formatBytes(data.fileBytes)}
          </span>
        </div>
      </header>

      {query.isError ? (
        <div className="flex flex-wrap items-center gap-3">
          <div className="min-w-0 flex-1">
            <SourceWarning
              label={t("errors.refetchErrorTitle")}
              detail={localizedError(query.error instanceof Error ? query.error.message : "unavailable")}
            />
          </div>
          <button
            type="button"
            onClick={() => void query.refetch()}
            className="rounded-md border border-line px-3 py-1.5 text-[12px] font-medium text-body-ink hover:bg-surface-2"
          >
            {t("retry")}
          </button>
        </div>
      ) : null}

      {data.liveCaptureCapped ? (
        <Banner tone="info" title={t("banners.liveCaptureCappedTitle")} body={t("banners.liveCaptureCappedBody")} />
      ) : null}
      {warnings.includes("worker-not-observed") ? (
        graceState.runKey === runKey
        && graceState.gracePollsRemaining > 0
        && graceState.wasRunning
        && !data.terminal
        && data.outcome === "open" ? (
          <Banner
            tone="info"
            title={t("banners.workerCheckingCompletionTitle")}
            body={t("banners.workerCheckingCompletionBody")}
          />
        ) : (
          <Banner tone="warning" title={t("banners.workerNotObservedTitle")} body={t("banners.workerNotObservedBody")} />
        )
      ) : null}
      {warnings.includes("worker-status-unconfirmed") ? (
        <Banner tone="warning" title={t("banners.workerUnconfirmedTitle")} body={t("banners.workerUnconfirmedBody")} />
      ) : null}
      {warnings.includes("status-unavailable") ? (
        <Banner tone="warning" title={t("statusUnconfirmed")} body={t("banners.statusUnavailable")} />
      ) : null}
      {data.coverageHint === "stderr-only" ? (
        <Banner
          tone="info"
          title={t("banners.stderrOnlyTitle")}
          body={t("banners.stderrOnlyBody", { runId: data.runId })}
        />
      ) : null}
      {truncated ? (
        <Banner
          tone="muted"
          title={truncationLines[0] ?? ""}
          body={truncationLines.slice(1).join(" ")}
        />
      ) : null}

      <div className="flex min-w-0 flex-wrap items-center gap-2 rounded-lg border border-line bg-surface px-3 py-2">
        <div role="group" aria-label={t("title")} className="inline-flex overflow-hidden rounded-lg border border-line bg-surface-2 p-0.5">
          <button
            type="button"
            aria-pressed={viewMode === "timeline"}
            onClick={() => setViewMode("timeline")}
            className={`min-h-8 rounded-md px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
              viewMode === "timeline" ? "bg-brand-soft font-semibold text-brand" : "text-muted hover:text-body-ink"
            }`}
          >
            {t("view.timeline")}
          </button>
          <button
            type="button"
            aria-pressed={viewMode === "plain"}
            onClick={() => setViewMode("plain")}
            className={`min-h-8 rounded-md px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
              viewMode === "plain" ? "bg-brand-soft font-semibold text-brand" : "text-muted hover:text-body-ink"
            }`}
          >
            {t("view.plainText")}
          </button>
        </div>

        {viewMode === "timeline" ? (
          <>
            <div className="flex flex-wrap items-center gap-1.5">
              {([
                ["all", t("filters.all")],
                ["tools", t("filters.tools")],
                ["messages", t("filters.messages")],
                ["thinking", t("filters.thinking")],
                ["errors", t("filters.errors")],
              ] as const).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={filter === key}
                  onClick={() => setFilter(key)}
                  className={`inline-flex min-h-8 items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                    filter === key
                      ? "border-brand/40 bg-brand-soft text-brand"
                      : "border-line text-muted hover:text-body-ink"
                  }`}
                >
                  {label}
                  <span className="font-mono text-[10px]">{filterCounts[key]}</span>
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => {
                setExpandedOverrides({});
                setBatchExpand(batchExpand === "all" ? "none" : "all");
              }}
              className="min-h-8 rounded-md border border-line px-2.5 py-1 text-[11.5px] font-medium text-body-ink transition-colors hover:bg-surface-2"
            >
              {batchExpand === "all" ? t("collapseAll") : t("expandAll")}
            </button>
          </>
        ) : null}

        <div className="ml-auto flex flex-wrap items-center gap-2">
          <button
            type="button"
            aria-pressed={autoFollow}
            onClick={() => setAutoFollowMode((prev) => (prev === "on" ? "off" : "on"))}
            className={`min-h-8 rounded-md border px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
              autoFollow
                ? "border-brand/40 bg-brand-soft text-brand"
                : "border-line text-muted hover:text-body-ink"
            }`}
          >
            {t("autoFollow")}
          </button>
          <button
            type="button"
            disabled={query.isFetching}
            onClick={() => void query.refetch()}
            className="inline-flex min-h-8 items-center gap-1.5 rounded-md border border-line px-2.5 py-1 text-[11.5px] font-medium text-body-ink transition-colors hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${query.isFetching ? "animate-spin" : ""}`} aria-hidden />
            {query.isFetching ? t("refreshing") : t("refresh")}
          </button>
        </div>
      </div>

      <div
        ref={scrollRef}
        onScroll={handleScroll}
        data-testid="output-scroll"
        className="relative min-h-[320px] flex-1 overflow-y-auto rounded-lg border border-line bg-surface"
      >
        <div className="p-4">{body}</div>
        {!autoFollow && events.length > 0 ? (
          <button
            type="button"
            onClick={jumpToLatest}
            className="sticky bottom-3 ml-auto mr-3 flex min-h-8 items-center rounded-full border border-brand/40 bg-brand-soft px-3 py-1 text-[11.5px] font-semibold text-brand shadow"
          >
            {t("jumpToLatest")}
          </button>
        ) : null}
      </div>
    </div>
  );
}

export default ExecutionOutputPage;
