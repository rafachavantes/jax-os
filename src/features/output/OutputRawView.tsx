"use client";

import { memo, useMemo, useState } from "react";
import { useTranslations } from "use-intl";
import type { OutputEvent } from "@/types/output";
import { CopyButton } from "./OutputEventCard";

export const RAW_PAGE_SIZE = 1_000;

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KiB", "MiB", "GiB"];
  let value = bytes;
  let unit = -1;
  do {
    value /= 1024;
    unit += 1;
  } while (value >= 1024 && unit < units.length - 1);
  return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[unit]}`;
}

function toolStatus(ev: OutputEvent): string {
  if (ev.status === "running") return "running";
  if (ev.exitCode !== undefined) return `exit=${ev.exitCode}`;
  if (ev.status === "error") return "error";
  return "done";
}

function stepSummary(ev: OutputEvent): string {
  const parts = [`[step:${ev.status ?? "unknown"}]`];
  if (ev.title) parts.push(ev.title);
  if (ev.tokens && (ev.tokens.input !== undefined || ev.tokens.output !== undefined)) {
    parts.push(`in=${ev.tokens.input ?? 0} out=${ev.tokens.output ?? 0}`);
  }
  if (ev.costUsd !== undefined) parts.push(`$${ev.costUsd.toFixed(2)}`);
  return parts.join(" ");
}

export function formatEventsAsPlainText(
  events: OutputEvent[],
  labels: { detailOmittedMarker: string; truncatedMarker: string },
): string {
  const blocks: string[] = [];
  for (const ev of events) {
    const lines: string[] = [];
    if (ev.kind === "tool") {
      lines.push(`[tool:${ev.tool ?? "unknown"} ${toolStatus(ev)}]${ev.title ? ` ${ev.title}` : ""}`);
      if (ev.input) lines.push(ev.input);
      if (ev.output) lines.push(ev.output);
      if (ev.text) lines.push(ev.text);
    } else if (ev.kind === "message") {
      lines.push(`[message] ${ev.text ?? ""}`);
    } else if (ev.kind === "thinking") {
      lines.push(`[thinking] ${ev.text ?? ""}`);
    } else if (ev.kind === "step") {
      lines.push(stepSummary(ev));
    } else if (ev.kind === "error") {
      lines.push(`[error]${ev.title ? ` ${ev.title}:` : ""} ${ev.text ?? ""}`.trimEnd());
    } else if (ev.kind === "omitted") {
      lines.push(`[omitted] ${ev.text ?? ""}`);
    } else {
      lines.push(ev.text ?? "");
    }
    if (ev.detailOmitted) lines.push(labels.detailOmittedMarker);
    if (ev.truncated) lines.push(labels.truncatedMarker);
    blocks.push(lines.join("\n"));
  }
  return blocks.join("\n");
}

export const OutputRawView = memo(function OutputRawView({
  events,
  fileBytes,
  readBytes,
  totalEventsParsed,
  tailTruncated,
  eventsTruncated,
  jaxflowOmitted,
}: {
  events: OutputEvent[];
  fileBytes: number;
  readBytes: number;
  totalEventsParsed: number;
  tailTruncated: boolean;
  eventsTruncated: boolean;
  jaxflowOmitted: boolean;
}) {
  const t = useTranslations("output");
  const detailOmittedMarker = t("raw.detailOmittedMarker");
  const truncatedMarker = t("raw.truncatedMarker");
  const transcript = useMemo(
    () => formatEventsAsPlainText(events, { detailOmittedMarker, truncatedMarker }),
    [events, detailOmittedMarker, truncatedMarker],
  );
  const lines = useMemo(
    () => (transcript === "" ? [] : transcript.split("\n")),
    [transcript],
  );
  const [visibleCount, setVisibleCount] = useState(RAW_PAGE_SIZE);
  const startIndex = Math.max(0, lines.length - visibleCount);
  const visibleLines = startIndex === 0 ? lines : lines.slice(startIndex);
  const remainingLines = startIndex;

  const notices = [
    tailTruncated
      ? t("banners.truncatedWindow", { read: formatBytes(readBytes), total: formatBytes(fileBytes) })
      : null,
    eventsTruncated
      ? t("banners.truncatedEvents", {
          shown: events.length,
          total: Math.max(totalEventsParsed, events.length),
        })
      : null,
    jaxflowOmitted ? t("banners.jaxflowOmitted") : null,
  ].filter((line): line is string => Boolean(line));

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-[.08em] text-muted">{t("raw.title")}</span>
        <CopyButton text={transcript} />
      </div>
      {notices.length > 0 ? (
        <div
          data-testid="output-raw-notices"
          className="rounded-md border border-line bg-surface-2 px-3 py-1.5 text-[11.5px] text-muted"
        >
          {notices.join(" ")}
        </div>
      ) : null}
      <div className="overflow-x-auto rounded-lg border border-line bg-base p-3" data-testid="output-raw">
        {remainingLines > 0 ? (
          <button
            type="button"
            onClick={() => setVisibleCount((prev) => prev + RAW_PAGE_SIZE)}
            className="mb-2 inline-flex min-h-8 items-center rounded-md border border-line bg-surface px-2.5 py-1 text-[11.5px] font-medium text-body-ink transition-colors hover:bg-surface-2"
          >
            {t("raw.showEarlierLines", { remaining: remainingLines })}
          </button>
        ) : null}
        <ol className="font-mono text-[12px] leading-relaxed text-body-ink">
          {visibleLines.map((line, index) => {
            const lineNumber = startIndex + index + 1;
            return (
              <li key={lineNumber} className="flex gap-3">
                <span className="w-10 flex-none select-none text-right text-muted" aria-hidden>
                  {lineNumber}
                </span>
                <span className="min-w-0 whitespace-pre-wrap break-words">{line === "" ? " " : line}</span>
              </li>
            );
          })}
        </ol>
      </div>
    </div>
  );
});

export default OutputRawView;
