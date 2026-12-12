"use client";

import { memo, useMemo } from "react";
import { useTranslations } from "use-intl";
import type { OutputEvent } from "@/types/output";
import { OutputEventCard } from "./OutputEventCard";

export type OutputFilter = "all" | "tools" | "messages" | "thinking" | "errors";

export function matchesOutputFilter(ev: OutputEvent, filter: OutputFilter): boolean {
  if (filter === "all") return true;
  if (filter === "tools") return ev.kind === "tool";
  if (filter === "messages") return ev.kind === "message";
  if (filter === "thinking") return ev.kind === "thinking";
  return ev.kind === "error" || (ev.kind === "tool" && ev.status === "error");
}

export type BatchExpand = "default" | "all" | "none";

export function isEventExpanded(
  ev: OutputEvent,
  expandedOverrides: Record<string, boolean>,
  batchExpand: BatchExpand,
): boolean {
  if (ev.kind === "error") return true;
  if (Object.prototype.hasOwnProperty.call(expandedOverrides, ev.id)) {
    return expandedOverrides[ev.id];
  }
  if (batchExpand === "all") return true;
  if (batchExpand === "none") return false;
  if (ev.kind === "tool") return ev.status === "running" || ev.status === "error";
  if (ev.kind === "thinking") return false;
  return true;
}

export const OutputTimeline = memo(function OutputTimeline({
  events,
  filter,
  expandedOverrides,
  batchExpand,
  onToggle,
  onResetFilter,
}: {
  events: OutputEvent[];
  filter: OutputFilter;
  expandedOverrides: Record<string, boolean>;
  batchExpand: BatchExpand;
  onToggle: (id: string) => void;
  onResetFilter: () => void;
}) {
  const t = useTranslations("output");
  const filtered = useMemo(
    () => events.filter((ev) => matchesOutputFilter(ev, filter)),
    [events, filter],
  );

  if (filtered.length === 0 && events.length > 0) {
    return (
      <div className="flex flex-col items-center gap-3 rounded-lg border border-line bg-surface px-6 py-8 text-center">
        <p className="text-[13px] text-muted">{t("empty.filteredEmpty")}</p>
        <button
          type="button"
          onClick={onResetFilter}
          className="rounded-md border border-line px-3 py-1.5 text-[12px] font-medium text-body-ink transition-colors hover:bg-surface-2"
        >
          {t("empty.showAllEvents")}
        </button>
      </div>
    );
  }

  return (
    <div className="relative ml-2.5 space-y-3 border-l-2 border-line pl-5">
      {filtered.map((ev) => (
        <OutputEventCard
          key={ev.id}
          event={ev}
          expanded={isEventExpanded(ev, expandedOverrides, batchExpand)}
          onToggle={onToggle}
        />
      ))}
    </div>
  );
});

export default OutputTimeline;
