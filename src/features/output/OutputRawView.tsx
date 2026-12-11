"use client";

import { useTranslations } from "use-intl";
import type { OutputEvent } from "@/types/output";
import { CopyButton } from "./OutputEventCard";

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

export function OutputRawView({
  events,
  tailTruncated,
  eventsTruncated,
  jaxflowOmitted,
}: {
  events: OutputEvent[];
  tailTruncated: boolean;
  eventsTruncated: boolean;
  jaxflowOmitted: boolean;
}) {
  const t = useTranslations("output");
  const transcript = formatEventsAsPlainText(events, {
    detailOmittedMarker: t("raw.detailOmittedMarker"),
    truncatedMarker: t("raw.truncatedMarker"),
  });
  const lines = transcript === "" ? [] : transcript.split("\n");
  const truncated = tailTruncated || eventsTruncated || jaxflowOmitted;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-[.08em] text-muted">{t("raw.title")}</span>
        <CopyButton text={transcript} />
      </div>
      {truncated ? (
        <div className="rounded-md border border-line bg-surface-2 px-3 py-1.5 text-[11.5px] text-muted">
          {t("raw.truncatedNotice")}
          {jaxflowOmitted ? ` ${t("banners.jaxflowOmitted")}` : ""}
        </div>
      ) : null}
      <div className="overflow-x-auto rounded-lg border border-line bg-base p-3" data-testid="output-raw">
        <ol className="font-mono text-[12px] leading-relaxed text-body-ink">
          {lines.map((line, index) => (
            <li key={index} className="flex gap-3">
              <span className="w-10 flex-none select-none text-right text-muted" aria-hidden>
                {index + 1}
              </span>
              <span className="min-w-0 whitespace-pre-wrap break-words">{line === "" ? " " : line}</span>
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}

export default OutputRawView;
