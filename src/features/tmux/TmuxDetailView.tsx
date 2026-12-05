"use client";

import { Link } from "react-router";
import type { ReactNode } from "react";
import type { Agent } from "@/types/mission";
import type { TtydConfig } from "@/lib/api";
import { SessionCard } from "@/components/sessions/SessionCard";
import { SourceWarning } from "@/components/mission/SourceWarning";
import { TerminalPanel, accessLifecycle, type AccessStatus } from "@/components/sessions/TerminalPanel";
import type { ResolvedSessionAccess } from "@/lib/sessionAccess";
import { backHref, largerWindowHref, type Focus } from "./targetValidation";

type Lifecycle = Parameters<typeof accessLifecycle>[0];

export function TmuxDetailView({
  focus, resolved, sessions, agentsError, agentsIsError, configLoading, ttyd, control, lifecycle,
  validatedAt, onSelect, onTakeControl, onReleaseControl, onReconnect, t, tTitle,
}: {
  focus: Focus | null;
  resolved: ResolvedSessionAccess | null;
  sessions: Agent[] | null;
  agentsError: unknown;
  agentsIsError: boolean;
  configLoading: boolean;
  ttyd: TtydConfig | null;
  control: { busy: boolean; error: string | null };
  lifecycle: Lifecycle;
  validatedAt: number | null;
  onSelect: (session: string) => void;
  onTakeControl: () => void;
  onReleaseControl: () => void;
  onReconnect: () => void;
  t: (key: string) => string;
  tTitle: (key: string) => string;
}) {
  const label = focus
    ? focus.selector.kind === "tmux"
      ? resolved?.sessionName ?? focus.selector.session
      : resolved?.sessionName ?? focus.selector.project
    : null;
  let list: ReactNode;
  if (agentsIsError && !sessions) {
    list = <SourceWarning label={t("unavailable")} detail={agentsError instanceof Error ? agentsError.message : undefined} />;
  } else if (!sessions) {
    list = <div className="h-24 animate-pulse rounded-lg border border-line bg-surface" />;
  } else if (sessions.length === 0) {
    list = <p className="rounded-lg border border-line bg-surface p-4 text-sm text-muted">{t("empty")}</p>;
  } else {
    list = sessions.map((a) => (
      <SessionCard
        key={a.session}
        agent={a}
        selected={focus?.selector.kind === "tmux" && focus.selector.session === a.session}
        onSelect={() => onSelect(a.session)}
      />
    ));
  }
  return (
    <div data-testid="focused-view" className="flex h-full min-h-0 flex-col gap-3 [animation:jax-rise_.4s_ease]">
      <h1 className="sr-only">{tTitle("sessions")}</h1>
      <div className="flex flex-wrap items-center gap-3">
        <Link to={backHref(focus?.origin ?? null)} className="text-[12.5px] font-semibold text-body-ink">← {t("back")}</Link>
        <span className="min-w-0 truncate font-mono text-[12.5px] font-semibold text-ink">{label ?? t("targetUnavailable")}</span>
        <span className="text-[11px] text-muted">{focus?.origin === "mosaic" ? t("openedFromMosaic") : t("openedFromHome")}</span>
        <span className="text-[11px] text-muted">{t("sharedSelection")}</span>
      </div>
      <details className="flex-none rounded-lg border border-line bg-surface px-3 py-2">
        <summary className="cursor-pointer text-[12.5px] font-semibold text-body-ink">{t("switcher")}</summary>
        <div className="mt-2 grid gap-[11px] sm:grid-cols-2">
          {list}
        </div>
      </details>
      <TerminalPanel
        session={label}
        frameUrl={lifecycle.frame?.url ?? null}
        frameKey={lifecycle.frame?.key ?? 0}
        frameMode={lifecycle.frame?.mode ?? "ro"}
        configLoading={configLoading}
        configured={ttyd?.configured === true}
        mode={lifecycle.frame?.mode ?? "ro"}
        busy={control.busy}
        error={control.error}
        status={lifecycle.status as AccessStatus}
        validatedAt={validatedAt}
        onTakeControl={onTakeControl}
        onReleaseControl={onReleaseControl}
        onReconnect={onReconnect}
        largerHref={focus ? largerWindowHref(focus.selector) : null}
      />
    </div>
  );
}
