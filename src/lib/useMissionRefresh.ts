"use client";

import { QueryClientContext, type QueryClient } from "@tanstack/react-query";
import { useContext, useEffect, useRef } from "react";
import { UNSAFE_LocationContext } from "react-router";
import { apiGetEnvelope } from "@/api/client";
import { HUB_QUERY_KEY } from "./prefsAction";

export const MISSION_WAKE_BACKOFF_MS = 10_000;

export function missionChangesUrl(since?: string): string {
  return since === undefined
    ? "/api/mission/changes"
    : `/api/mission/changes?since=${encodeURIComponent(since)}`;
}

export type MissionRefreshController = {
  start: () => () => void;
  stop: () => void;
  focus: () => void;
  visibilityChanged: () => void;
  online: () => void;
  homeEnter: () => void;
};

type Lifetime = {
  controller: AbortController;
  disposed: boolean;
  starting: boolean;
};

export function createMissionRefresh(
  queryClient: QueryClient,
  options: { fetchImpl?: typeof fetch } = {},
): MissionRefreshController {
  const fetchImpl = options.fetchImpl;
  let lifetime: Lifetime | null = null;
  let backoffTimer: ReturnType<typeof setTimeout> | null = null;
  let detach: (() => void) | null = null;

  function isCurrent(life: Lifetime): boolean {
    return lifetime === life && !life.disposed;
  }

  function documentVisible(): boolean {
    return typeof document === "undefined" || document.visibilityState !== "hidden";
  }

  function clearBackoff() {
    if (backoffTimer !== null) {
      clearTimeout(backoffTimer);
      backoffTimer = null;
    }
  }

  function cancelLifetime() {
    clearBackoff();
    if (lifetime) {
      lifetime.disposed = true;
      lifetime.controller.abort();
      lifetime = null;
    }
  }

  function scheduleBackoff(life: Lifetime) {
    if (!isCurrent(life)) return;
    clearBackoff();
    backoffTimer = setTimeout(() => {
      backoffTimer = null;
      if (isCurrent(life)) void acquire(life);
    }, MISSION_WAKE_BACKOFF_MS);
  }

  async function supersedeHubRefresh(life: Lifetime): Promise<boolean> {
    if (!isCurrent(life)) return false;
    await queryClient.cancelQueries({ queryKey: HUB_QUERY_KEY, exact: true }, { revert: false });
    if (!isCurrent(life)) return false;
    void queryClient.invalidateQueries(
      { queryKey: HUB_QUERY_KEY, exact: true, refetchType: "active" },
      { cancelRefetch: false },
    );
    return true;
  }

  function coalesceHubRefresh() {
    void queryClient.invalidateQueries(
      { queryKey: HUB_QUERY_KEY, exact: true, refetchType: "active" },
      { cancelRefetch: false },
    );
  }

  async function waitForChanges(life: Lifetime, revision: string) {
    while (isCurrent(life)) {
      let next: string;
      try {
        const envelope = await apiGetEnvelope<string>(missionChangesUrl(revision), life.controller.signal, fetchImpl);
        if (!isCurrent(life)) return;
        next = envelope.data;
      } catch {
        if (!isCurrent(life) || life.controller.signal.aborted) return;
        life.starting = false;
        scheduleBackoff(life);
        return;
      }
      if (next === revision) continue;
      revision = next;
      life.starting = true;
      const applied = await supersedeHubRefresh(life);
      if (!applied || !isCurrent(life)) return;
      life.starting = false;
    }
  }

  async function acquire(life: Lifetime) {
    life.starting = true;
    let revision: string;
    try {
      const envelope = await apiGetEnvelope<string>(missionChangesUrl(), life.controller.signal, fetchImpl);
      if (!isCurrent(life)) return;
      revision = envelope.data;
    } catch {
      if (!isCurrent(life) || life.controller.signal.aborted) return;
      life.starting = false;
      scheduleBackoff(life);
      return;
    }
    const refreshed = await supersedeHubRefresh(life);
    if (!refreshed || !isCurrent(life)) return;
    life.starting = false;
    await waitForChanges(life, revision);
  }

  function startLifetime() {
    cancelLifetime();
    const life: Lifetime = { controller: new AbortController(), disposed: false, starting: true };
    lifetime = life;
    void acquire(life);
  }

  function wakeCoalesced() {
    if (!documentVisible()) return;
    if (!lifetime) {
      startLifetime();
      return;
    }
    if (lifetime.starting) return;
    coalesceHubRefresh();
  }

  const controller: MissionRefreshController = {
    start() {
      if (detach) return detach;
      const handleFocus = () => wakeCoalesced();
      const handleOnline = () => wakeCoalesced();
      const handleVisibility = () => {
        if (!documentVisible()) {
          cancelLifetime();
          return;
        }
        startLifetime();
      };
      if (typeof window !== "undefined") {
        window.addEventListener("focus", handleFocus);
        window.addEventListener("online", handleOnline);
      }
      if (typeof document !== "undefined") {
        document.addEventListener("visibilitychange", handleVisibility);
      }
      if (documentVisible()) startLifetime();
      const detachNow = () => {
        if (typeof window !== "undefined") {
          window.removeEventListener("focus", handleFocus);
          window.removeEventListener("online", handleOnline);
        }
        if (typeof document !== "undefined") {
          document.removeEventListener("visibilitychange", handleVisibility);
        }
        cancelLifetime();
        if (detach === detachNow) detach = null;
      };
      detach = detachNow;
      return detachNow;
    },
    stop() {
      detach?.();
      cancelLifetime();
    },
    focus() {
      wakeCoalesced();
    },
    visibilityChanged() {
      if (!documentVisible()) {
        cancelLifetime();
        return;
      }
      startLifetime();
    },
    online() {
      wakeCoalesced();
    },
    homeEnter() {
      wakeCoalesced();
    },
  };
  return controller;
}

export function MissionRefreshOwner() {
  const queryClient = useContext(QueryClientContext);
  const locationContext = useContext(UNSAFE_LocationContext);
  const pathname = (locationContext as { location?: { pathname?: string } } | null)?.location?.pathname ?? null;
  const controllerRef = useRef<{ client: QueryClient; controller: MissionRefreshController } | null>(null);
  const wasHome = useRef(pathname === "/");

  useEffect(() => {
    if (!queryClient) return;
    const controller = createMissionRefresh(queryClient);
    controllerRef.current = { client: queryClient, controller };
    const stop = controller.start();
    return () => {
      stop();
      if (controllerRef.current?.controller === controller) controllerRef.current = null;
    };
  }, [queryClient]);

  useEffect(() => {
    const isHome = pathname === "/";
    if (isHome && !wasHome.current) controllerRef.current?.controller.homeEnter();
    wasHome.current = isHome;
  }, [pathname]);

  return null;
}
