"use client";

import { memo, useEffect, useMemo, useState } from "react";
import { useTranslations } from "use-intl";
import type { OutputEvent } from "@/types/output";
import { CopyButton } from "./OutputEventCard";

export const RAW_PAGE_SIZE = 1_000;

type TranscriptLine = {
  text: string;
  eventId: string;
  lineInEvent: number;
};

type RawAnchor = {
  eventId: string;
  lineInEvent: number;
};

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

function buildTranscript(
  events: OutputEvent[],
  labels: { detailOmittedMarker: string; truncatedMarker: string },
): { lines: TranscriptLine[]; fullText: string } {
  const lines: TranscriptLine[] = [];
  const blocks: string[] = [];
  for (const ev of events) {
    const parts: string[] = [];
    if (ev.kind === "tool") {
      parts.push(`[tool:${ev.tool ?? "unknown"} ${toolStatus(ev)}]${ev.title ? ` ${ev.title}` : ""}`);
      if (ev.input) parts.push(ev.input);
      if (ev.output) parts.push(ev.output);
      if (ev.text) parts.push(ev.text);
    } else if (ev.kind === "message") {
      parts.push(`[message] ${ev.text ?? ""}`);
    } else if (ev.kind === "thinking") {
      parts.push(`[thinking] ${ev.text ?? ""}`);
    } else if (ev.kind === "step") {
      parts.push(stepSummary(ev));
    } else if (ev.kind === "error") {
      parts.push(`[error]${ev.title ? ` ${ev.title}:` : ""} ${ev.text ?? ""}`.trimEnd());
    } else if (ev.kind === "omitted") {
      parts.push(`[omitted] ${ev.text ?? ""}`);
    } else {
      parts.push(ev.text ?? "");
    }
    if (ev.detailOmitted) parts.push(labels.detailOmittedMarker);
    if (ev.truncated) parts.push(labels.truncatedMarker);
    const block = parts.join("\n");
    blocks.push(block);
    const blockLines = block.split("\n");
    for (let i = 0; i < blockLines.length; i += 1) {
      lines.push({ text: blockLines[i], eventId: ev.id, lineInEvent: i });
    }
  }
  const fullText = blocks.join("\n");
  return {
    lines: fullText === "" ? [] : lines,
    fullText,
  };
}

export function formatEventsAsPlainText(
  events: OutputEvent[],
  labels: { detailOmittedMarker: string; truncatedMarker: string },
): string {
  return buildTranscript(events, labels).fullText;
}

function anchorOf(line: TranscriptLine | undefined): RawAnchor | null {
  return line ? { eventId: line.eventId, lineInEvent: line.lineInEvent } : null;
}

export const OutputRawView = memo(function OutputRawView({
  events,
  autoFollow,
  fileBytes,
  readBytes,
  totalEventsParsed,
  tailTruncated,
  eventsTruncated,
  jaxflowOmitted,
}: {
  events: OutputEvent[];
  autoFollow: boolean;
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
  const { lines, fullText } = useMemo(
    () => buildTranscript(events, { detailOmittedMarker, truncatedMarker }),
    [events, detailOmittedMarker, truncatedMarker],
  );

  const [anchor, setAnchor] = useState<RawAnchor | null>(() => {
    if (autoFollow || lines.length === 0) return null;
    return anchorOf(lines[Math.max(0, lines.length - RAW_PAGE_SIZE)]);
  });
  const [prevAutoFollow, setPrevAutoFollow] = useState(autoFollow);

  if (prevAutoFollow !== autoFollow) {
    setPrevAutoFollow(autoFollow);
    if (autoFollow) {
      if (anchor !== null) setAnchor(null);
    } else if (anchor === null && lines.length > 0) {
      setAnchor(anchorOf(lines[Math.max(0, lines.length - RAW_PAGE_SIZE)]));
    }
  }

  useEffect(() => {
    if (!autoFollow && anchor === null && lines.length > 0) {
      setAnchor(anchorOf(lines[Math.max(0, lines.length - RAW_PAGE_SIZE)]));
    }
  }, [autoFollow, anchor, lines]);

  const latestStart = Math.max(0, lines.length - RAW_PAGE_SIZE);
  let startIndex = latestStart;
  if (anchor !== null) {
    const resolved = lines.findIndex(
      (line) => line.eventId === anchor.eventId && line.lineInEvent === anchor.lineInEvent,
    );
    startIndex = resolved >= 0 ? resolved : 0;
  }
  const endIndex = Math.min(lines.length, startIndex + RAW_PAGE_SIZE);
  const visibleLines = lines.slice(startIndex, endIndex);
  const earlierLines = startIndex;
  const newerLines = lines.length - endIndex;

  function showEarlierPage() {
    const nextStart = Math.max(0, startIndex - RAW_PAGE_SIZE);
    setAnchor(anchorOf(lines[nextStart]));
  }

  function showNewerPage() {
    const nextStart = Math.min(startIndex + RAW_PAGE_SIZE, latestStart);
    if (autoFollow && nextStart >= latestStart) {
      setAnchor(null);
      return;
    }
    setAnchor(anchorOf(lines[nextStart]));
  }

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
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-[.08em] text-muted">{t("raw.title")}</span>
          {earlierLines > 0 || newerLines > 0 ? (
            <span className="font-mono text-[11px] text-muted">
              {t("raw.pageRange", { start: startIndex + 1, end: endIndex, total: lines.length })}
            </span>
          ) : null}
        </div>
        <CopyButton text={fullText} />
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
        {earlierLines > 0 ? (
          <button
            type="button"
            onClick={showEarlierPage}
            className="mb-2 inline-flex min-h-8 items-center rounded-md border border-line bg-surface px-2.5 py-1 text-[11.5px] font-medium text-body-ink transition-colors hover:bg-surface-2"
          >
            {t("raw.showEarlierLines", { remaining: earlierLines })}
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
                <span className="min-w-0 whitespace-pre-wrap break-words">{line.text === "" ? " " : line.text}</span>
              </li>
            );
          })}
        </ol>
        {newerLines > 0 ? (
          <button
            type="button"
            onClick={showNewerPage}
            className="mt-2 inline-flex min-h-8 items-center rounded-md border border-line bg-surface px-2.5 py-1 text-[11.5px] font-medium text-body-ink transition-colors hover:bg-surface-2"
          >
            {t("raw.showNewerLines", { count: newerLines })}
          </button>
        ) : null}
      </div>
    </div>
  );
});

export default OutputRawView;
