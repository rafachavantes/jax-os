"use client";

import { memo, useEffect, useRef, useState } from "react";
import type { Components } from "react-markdown";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertTriangle,
  Check,
  Copy,
  FilePenLine,
  FileText,
  ListChecks,
  Search,
  Terminal,
  Wrench,
  type LucideIcon,
} from "lucide-react";
import { useTranslations } from "use-intl";
import type { OutputEvent } from "@/types/output";

function isSafeLinkHref(href?: string): boolean {
  if (!href) return false;
  try {
    const url = new URL(href);
    return url.protocol === "http:" || url.protocol === "https:" || url.protocol === "mailto:";
  } catch {
    return false;
  }
}

function formatDuration(ms?: number): string | null {
  if (ms === undefined || !Number.isFinite(ms) || ms < 0) return null;
  return ms < 1000 ? `${ms}ms` : `${(ms / 1000).toFixed(1)}s`;
}

function compactNumber(value: number): string {
  if (!Number.isFinite(value)) return "0";
  if (value < 1000) return String(value);
  return `${(value / 1000).toFixed(1)}k`;
}

function formatTimestamp(timestampMs?: number): string | null {
  if (timestampMs === undefined || !Number.isFinite(timestampMs)) return null;
  const d = new Date(timestampMs);
  if (!Number.isFinite(d.getTime())) return null;
  const hh = String(d.getUTCHours()).padStart(2, "0");
  const mm = String(d.getUTCMinutes()).padStart(2, "0");
  const ss = String(d.getUTCSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

const TOOL_ICONS = new Map<string, LucideIcon>([
  ["bash", Terminal],
  ["read", FileText],
  ["edit", FilePenLine],
  ["write", FilePenLine],
  ["file_change", FilePenLine],
  ["grep", Search],
  ["glob", Search],
  ["todowrite", ListChecks],
]);

export function CopyButton({ text }: { text: string }) {
  const t = useTranslations("output");
  const [status, setStatus] = useState<"idle" | "copied" | "failed">("idle");
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const attemptRef = useRef(0);

  function clearResetTimer() {
    if (timerRef.current !== null) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }

  function scheduleReset(attempt: number) {
    clearResetTimer();
    timerRef.current = setTimeout(() => {
      timerRef.current = null;
      if (attemptRef.current === attempt) setStatus("idle");
    }, 2500);
  }

  useEffect(() => {
    return () => {
      attemptRef.current += 1;
      clearResetTimer();
    };
  }, []);

  useEffect(() => {
    attemptRef.current += 1;
    setStatus("idle");
    clearResetTimer();
  }, [text]);

  async function handleCopy() {
    const attempt = ++attemptRef.current;
    clearResetTimer();
    const targetText = text;
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) {
      setStatus("failed");
      scheduleReset(attempt);
      return;
    }
    try {
      await navigator.clipboard.writeText(targetText);
      if (attemptRef.current !== attempt) return;
      setStatus("copied");
      scheduleReset(attempt);
    } catch {
      if (attemptRef.current !== attempt) return;
      setStatus("failed");
      scheduleReset(attempt);
    }
  }

  return (
    <button
      type="button"
      onClick={() => {
        void handleCopy();
      }}
      className={`inline-flex min-h-8 items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-medium transition-colors hover:bg-surface-2 ${
        status === "failed"
          ? "border-danger/40 text-danger"
          : "border-line text-muted hover:text-ink"
      }`}
    >
      {status === "copied" ? (
        <Check className="h-3 w-3" aria-hidden />
      ) : status === "failed" ? (
        <AlertTriangle className="h-3 w-3" aria-hidden />
      ) : (
        <Copy className="h-3 w-3" aria-hidden />
      )}
      {status === "copied" ? t("copied") : status === "failed" ? t("copyFailed") : t("copy")}
    </button>
  );
}

function railDot(kind: OutputEvent["kind"], status?: string) {
  if (kind === "error") return "bg-danger";
  if (kind === "message") return "bg-brand";
  if (kind === "thinking") return "bg-muted";
  if (kind === "tool") {
    if (status === "running") return "animate-pulse bg-info";
    if (status === "error") return "bg-danger";
    return "bg-success";
  }
  return "bg-line-strong";
}

export const OutputEventCard = memo(function OutputEventCard({
  event,
  expanded,
  onToggle,
}: {
  event: OutputEvent;
  expanded: boolean;
  onToggle: (id: string) => void;
}) {
  const t = useTranslations("output");

  if (event.kind === "message") {
    const components: Components = {
      img: ({ alt, src }) => (
        <span className="font-mono text-[11.5px] text-muted">
          {t("card.imageOmitted", { label: alt || src || t("card.imageOmittedUnknown") })}
        </span>
      ),
      a: ({ href, children }) =>
        isSafeLinkHref(href) ? (
          <a
            href={href}
            target="_blank"
            rel="noopener noreferrer"
            className="text-brand underline-offset-2 hover:underline"
          >
            {children}
          </a>
        ) : (
          <span className="font-mono text-[12px] text-muted">{children}</span>
        ),
      pre: ({ children }) => (
        <pre className="overflow-x-auto rounded-md border border-line bg-base p-3 font-mono text-[12px]">
          {children}
        </pre>
      ),
      code: ({ children }) => (
        <code className="rounded bg-surface-2 px-1 py-0.5 font-mono text-[12px]">{children}</code>
      ),
      table: ({ children }) => (
        <div className="my-2 w-full overflow-x-auto">
          <table className="w-full border-collapse text-[12px]">{children}</table>
        </div>
      ),
    };
    const timestamp = formatTimestamp(event.timestampMs);

    return (
      <div className="relative">
        <span className={`absolute -left-[26px] top-3 h-2.5 w-2.5 rounded-full ${railDot("message")}`} aria-hidden />
        <div className="rounded-lg border border-l-[3px] border-brand/30 border-l-brand bg-surface px-4 py-3">
          <div className="mb-1.5 flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[.08em] text-brand">
            {t("card.assistant")}
            {timestamp ? (
              <span className="font-mono text-[10px] font-normal normal-case text-muted">
                {timestamp}
              </span>
            ) : null}
          </div>
          <div className="min-w-0 text-[13.5px] leading-relaxed text-body-ink [overflow-wrap:anywhere]">
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
              {event.text ?? ""}
            </ReactMarkdown>
          </div>
        </div>
      </div>
    );
  }

  if (event.kind === "tool") {
    const Icon = TOOL_ICONS.get(event.tool ?? "") ?? Wrench;
    const toolLabel = event.tool || t("card.toolFallback");
    const duration = formatDuration(event.durationMs);
    const statusLabel = event.status === "running"
      ? t("card.running")
      : event.status === "error"
        ? (event.exitCode !== undefined ? t("card.exitCode", { code: event.exitCode }) : t("card.error"))
        : event.exitCode !== undefined
          ? t("card.exitCode", { code: event.exitCode })
          : t("card.done");
    const copyText = event.output ?? event.input ?? "";
    return (
      <div className="relative">
        <span className={`absolute -left-[26px] top-3 h-2.5 w-2.5 rounded-full ${railDot("tool", event.status)}`} aria-hidden />
        <div className="rounded-lg border border-line bg-surface">
          <button
            type="button"
            aria-expanded={expanded}
            onClick={() => onToggle(event.id)}
            className="flex min-h-8 w-full flex-wrap items-center gap-2 px-3 py-2 text-left transition-colors hover:bg-surface-2"
          >
            <Icon className="h-3.5 w-3.5 flex-none text-muted" aria-hidden />
            <span
              title={toolLabel}
              className="max-w-[9rem] shrink-0 truncate rounded bg-surface-2 px-1.5 py-0.5 font-mono text-[10.5px] font-semibold text-muted"
            >
              {toolLabel}
            </span>
            <span className="min-w-0 flex-1 truncate font-mono text-[12.5px] text-ink">{event.title ?? ""}</span>
            {duration ? <span className="font-mono text-[10.5px] text-muted">{duration}</span> : null}
            <span
              className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${
                event.status === "error"
                  ? "border-danger/40 bg-danger-soft text-danger"
                  : event.status === "running"
                    ? "border-info/40 text-info"
                    : "border-line-strong text-muted"
              }`}
            >
              {statusLabel}
            </span>
          </button>
          {expanded ? (
            <div className="flex flex-col gap-2 border-t border-line-subtle px-3 py-2.5">
              {event.input ? (
                <div className="flex flex-col gap-1">
                  <span className="text-[10px] font-semibold uppercase tracking-[.08em] text-muted">{t("card.input")}</span>
                  <pre className="overflow-x-auto rounded-md bg-surface-2 p-2.5 font-mono text-[11.5px] text-body-ink">
                    {event.input}
                  </pre>
                </div>
              ) : null}
              {event.output ? (
                <div className="flex flex-col gap-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-semibold uppercase tracking-[.08em] text-muted">{t("card.output")}</span>
                    <CopyButton text={copyText} />
                  </div>
                  <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words rounded-md border border-line-subtle bg-base p-3 font-mono text-[12px] text-body-ink">
                    {event.output}
                  </pre>
                </div>
              ) : null}
              {event.truncated ? <span className="text-[11px] text-muted">{t("card.truncated")}</span> : null}
              {event.detailOmitted ? <span className="text-[11px] text-muted">{t("card.detailOmitted")}</span> : null}
            </div>
          ) : null}
        </div>
      </div>
    );
  }

  if (event.kind === "thinking") {
    return (
      <div className="relative">
        <span className={`absolute -left-[26px] top-3 h-2.5 w-2.5 rounded-full ${railDot("thinking")}`} aria-hidden />
        <div className="rounded-lg border border-line-subtle bg-surface-2/50 px-3.5 py-2.5">
          {expanded ? (
            <p className="whitespace-pre-wrap break-words text-[12px] italic text-muted">{event.text ?? ""}</p>
          ) : (
            <p className="line-clamp-2 text-[12px] italic text-muted">{event.text ?? ""}</p>
          )}
          <button
            type="button"
            onClick={() => onToggle(event.id)}
            className="mt-1 min-h-8 text-[11px] font-semibold text-body-ink hover:text-ink"
          >
            {expanded ? t("card.hideReasoning") : t("card.showReasoning")}
          </button>
        </div>
      </div>
    );
  }

  if (event.kind === "step") {
    const isFinish = event.status === "finish";
    const tokens = event.tokens;
    const tokenText = tokens && (tokens.input !== undefined || tokens.output !== undefined)
      ? t("metrics.tokensValue", {
          input: compactNumber(tokens.input ?? 0),
          output: compactNumber(tokens.output ?? 0),
        })
      : null;
    const costText = event.costUsd !== undefined ? ` · $${event.costUsd.toFixed(2)}` : "";
    return (
      <div className="flex min-w-0 items-center gap-3 py-1">
        <span className="h-px flex-1 bg-line" aria-hidden />
        <span className="min-w-0 rounded-full border border-line bg-surface-2 px-2.5 py-0.5 font-mono text-[10.5px] text-muted">
          {isFinish ? t("card.stepFinished") : t("card.stepStarted")}
          {isFinish && (tokenText || costText) ? ` · ${tokenText ?? ""}${costText}` : ""}
        </span>
        <span className="h-px flex-1 bg-line" aria-hidden />
      </div>
    );
  }

  if (event.kind === "error") {
    return (
      <div className="relative">
        <span className={`absolute -left-[26px] top-3 h-2.5 w-2.5 rounded-full ${railDot("error")}`} aria-hidden />
        <div className="rounded-lg border border-danger/40 bg-danger-soft/30 px-4 py-3">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 flex-none text-danger" aria-hidden />
            <span className="text-[13px] font-semibold text-ink">{event.title || t("card.error")}</span>
          </div>
          {event.text ? (
            <pre className="mt-1.5 whitespace-pre-wrap break-words font-mono text-[12px] text-body-ink">{event.text}</pre>
          ) : null}
        </div>
      </div>
    );
  }

  if (event.kind === "omitted") {
    return (
      <div className="flex items-center gap-3 py-1">
        <span className="h-px flex-1 border-t border-dashed border-line" aria-hidden />
        <span className="rounded-full border border-dashed border-line-strong px-2.5 py-0.5 font-mono text-[10.5px] text-muted">
          {event.text ?? ""}
        </span>
        <span className="h-px flex-1 border-t border-dashed border-line" aria-hidden />
      </div>
    );
  }

  const warn = /WARN|ERROR/.test(event.text ?? "");
  return (
    <div className="relative">
      <span className={`absolute -left-[26px] top-3 h-2.5 w-2.5 rounded-full ${railDot("raw")}`} aria-hidden />
      <pre
        className={`whitespace-pre-wrap break-words rounded-lg border bg-surface-2 px-3.5 py-2.5 font-mono text-[11.5px] text-body-ink ${
          warn ? "border-warning/30" : "border-line"
        }`}
      >
        {event.text ?? ""}
      </pre>
    </div>
  );
});

export default OutputEventCard;
