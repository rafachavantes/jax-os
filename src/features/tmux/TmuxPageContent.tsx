"use client";
import { useNavigate, useSearchParams } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { useTranslations } from "use-intl";
import { useCallback, useEffect, useLayoutEffect, useMemo, useReducer, useRef, useState } from "react";
import { fetchEnvelope, type TtydConfig } from "@/lib/api";
import type { Agent, ProjectScan } from "@/types/mission";
import type { HubEnvelopeData } from "@/types/workflow";
import { useMission } from "@/lib/useMission";
import { buildMission, paneAccessSelector, postWorkflowAction, type Mission, type MissionCard, type MissionPane } from "@/lib/mission";
import { findMobilePane } from "@/lib/mosaicView";
import { requiredMissionReadiness } from "@/features/mission/buildModel";
import { accessLifecycle, controlStateReducer, initialAccessLifecycle } from "@/components/sessions/TerminalPanel";
import { Mosaic } from "@/components/sessions/Mosaic";
import { MosaicCellDetail } from "@/components/sessions/MosaicCellDetail";
import { sessionAccessHref, type ExpectedSessionTarget, type ResolvedSessionAccess, type SessionAccessSelector } from "@/lib/sessionAccess";
import {
  FRESHNESS_MS, TARGET_POLL_MS, UNKNOWN_TARGET, fetchTarget, pageStateFromSearch,
  parseFocusedLocation, selectorIdentity, targetApplication, targetQueryConfig,
  type Focus, type FocusedLocation, type TargetResponse, type ValidationLifetime,
} from "./targetValidation";
import { TmuxDetailView } from "./TmuxDetailView";
import { useTmuxControls } from "./useTmuxControls";

type PanesTailData = { pane: string; lines: string[] | null }[];

// Monotonic across mounts: every focused mount gets a distinct validation lifetime.
let nextValidationToken = 1;

export function SessionsPageInner() {
  const t = useTranslations("sessions");
  const tm = useTranslations("sessions.mosaic");
  const tTitle = useTranslations("title");
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const search = searchParams?.toString() ?? "";
  const initial = pageStateFromSearch(search);

  const [mounted, setMounted] = useState(false);
  const [view, setView] = useState<"mosaic" | "detail">(initial.view);
  const [focus, setFocus] = useState<Focus | null>(initial.focus);
  const [resolved, setResolved] = useState<ResolvedSessionAccess | null>(null);
  const [expected, setExpected] = useState<ExpectedSessionTarget | null>(null);
  const [visible, setVisible] = useState(true);
  const [lifecycle, dispatchLifecycle] = useReducer(accessLifecycle, initial.lifecycle);
  const [control, dispatchControl] = useReducer(controlStateReducer, { mode: "ro", busy: false, error: null });
  const [mobilePane, setMobilePane] = useState<string | null>(null);
  const [mountNow] = useState(() => Date.now());
  const [busy, setBusy] = useState(false);

  const focusRef = useRef<Focus | null>(null);
  const expectedRef = useRef<ExpectedSessionTarget | null>(null);
  const lifecycleRef = useRef(lifecycle);
  useLayoutEffect(() => { focusRef.current = focus; }, [focus]);
  useLayoutEffect(() => { expectedRef.current = expected; }, [expected]);
  useLayoutEffect(() => { lifecycleRef.current = lifecycle; }, [lifecycle]);
  const visibleRef = useRef(visible);
  useLayoutEffect(() => { visibleRef.current = visible; }, [visible]);
  const notBeforeRef = useRef(0);
  const expiryRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Synchronous duplicate guard: a second click in the same tick never starts a second POST.
  const controlBusyRef = useRef(false);
  // Synchronous selection token: every open/reconnect/visibility pause/loss bumps it, so a delayed
  // response can only affect a frame whose selector AND token still match.
  const tokenRef = useRef(0);
  const bumpToken = () => { tokenRef.current += 1; return tokenRef.current; };
  // Validation lifetime: bumped ONLY when a NEW validation is required (open, reconnect, show,
  // release). It is part of the request key, so those actions issue a genuinely fresh request and
  // an in-flight/cached result from a previous lifetime can never stand in for it. A failure or
  // expiry does NOT bump it: ordinary polling continues, but the reducer latches the frame off.
  const [validationToken, setValidationToken] = useState(() => nextValidationToken++);
  const bumpValidation = () => { setValidationToken(nextValidationToken++); };

  const projects = useMission<ProjectScan>("projects", 10_000, view === "mosaic");
  const hub = useMission<HubEnvelopeData>("hub", 10_000, view === "mosaic");
  const agents = useMission<Agent[]>("agents", 5_000, view === "detail");
  const panesTail = useQuery({
    queryKey: ["tmux", "panes-tail"],
    queryFn: ({ signal }) => fetchEnvelope<PanesTailData>("/api/tmux/panes-tail", signal),
    refetchInterval: 3_000,
    enabled: view === "mosaic",
  });
  const config = useQuery({
    queryKey: ["tmux", "config"],
    queryFn: ({ signal }) => fetchEnvelope<TtydConfig>("/api/tmux/config", signal),
    refetchInterval: 30_000,
    enabled: view === "detail",
  });

  const selectorKey = focus ? selectorIdentity(focus.selector) : "";
  const target = useQuery({
    // The lifetime token is part of the key: every explicit revalidation asks a NEW question
    // instead of being answered from an in-flight or cached result of the previous one.
    ...targetQueryConfig(selectorKey, validationToken),
    queryFn: async ({ signal }): Promise<TargetResponse> => {
      const previous = focusRef.current;
      const previousExpected = expectedRef.current;
      const lifetime: ValidationLifetime = {
        token: validationToken,
        selector: previous ? selectorIdentity(previous.selector) : "",
        expected: previousExpected ? `${previousExpected.target}|${previousExpected.incarnation}` : "",
      };
      if (!previous) return { lifetime, result: UNKNOWN_TARGET };
      const result = await fetchTarget(previous.selector, previousExpected, signal);
      return { lifetime, result };
    },
    enabled: mounted && focus !== null && visible,
    refetchInterval: TARGET_POLL_MS,
  });

  const clearExpiry = useCallback(() => {
    if (expiryRef.current !== null) {
      clearTimeout(expiryRef.current);
      expiryRef.current = null;
    }
  }, []);

  const armExpiry = useCallback((receivedAt: number) => {
    clearExpiry();
    const remaining = Math.max(0, FRESHNESS_MS - (Date.now() - receivedAt));
    expiryRef.current = setTimeout(() => {
      if (!visibleRef.current) return;
      bumpToken();
      dispatchLifecycle({ type: "failure", status: "expired" });
    }, remaining);
  }, [clearExpiry]);

  const appliedSearchRef = useRef(search);

  useEffect(() => {
    if (focusRef.current) {
      notBeforeRef.current = Date.now();
      bumpToken();
      bumpValidation();
    }
    setMounted(true);
    return () => clearExpiry();
  }, [clearExpiry]);

  // The live location is the single source of truth for query-only client navigation and browser
  // Back/Forward: every actual changed search string is parsed with the bounded selector grammar.
  // Applying it NEVER navigates — only a user-initiated handler below owns router calls.
  useEffect(() => {
    if (appliedSearchRef.current === search) return;
    appliedSearchRef.current = search;
    applyLocation(parseFocusedLocation(search));
  }, [search]);

  useEffect(() => {
    visibleRef.current = document.visibilityState !== "hidden";
    setVisible(visibleRef.current);
    const onVisibility = () => {
      const next = document.visibilityState !== "hidden";
      visibleRef.current = next;
      setVisible(next);
      if (!next) {
        clearExpiry();
        bumpToken();
        dispatchLifecycle({ type: "hide" });
      } else if (focusRef.current) {
        notBeforeRef.current = Date.now();
        bumpToken();
        bumpValidation();
        dispatchLifecycle({ type: "show" });
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, [clearExpiry]);

  // One validation effect: expiry, source/target failure and the gated RO attach. Both success and
  // failure act only on the exact lifetime their request began in. A healthy poll only refreshes
  // facts — the iframe src/key stay untouched — and a failure latches the frame off, so a later
  // ordinary success can update metadata but never reattach without a new explicit lifetime.
  useEffect(() => {
    if (!mounted || !visible || !focus) return;
    const receivedAt = target.dataUpdatedAt;
    const selector = focusRef.current?.selector ?? null;
    const binding = expectedRef.current;
    const current: ValidationLifetime = {
      token: validationToken,
      selector: selector ? selectorIdentity(selector) : "",
      expected: binding ? `${binding.target}|${binding.incarnation}` : "",
    };
    const application = targetApplication(target.data, current, receivedAt, Date.now(), notBeforeRef.current);
    if (application.kind === "ignore") return;
    if (application.kind === "expired") {
      clearExpiry();
      bumpToken();
      dispatchLifecycle({ type: "failure", status: "expired" });
      return;
    }
    if (application.kind === "failure") {
      clearExpiry();
      setResolved(null);
      bumpToken();
      dispatchControl({ type: "reset" });
      dispatchLifecycle({ type: "failure", status: application.status });
      return;
    }
    setResolved(application.data);
    if (expectedRef.current === null) {
      // Record synchronously so the next 5s poll already sends `expected`.
      expectedRef.current = application.data.expected;
      setExpected(application.data.expected);
    }
    const lifecycleNow = lifecycleRef.current;
    if (lifecycleNow.pendingAttach) dispatchLifecycle({ type: "validation", roUrl: application.data.roUrl });
    if (lifecycleNow.pendingAttach || lifecycleNow.frame) armExpiry(receivedAt);
  }, [target.data, target.dataUpdatedAt, visible, mounted, focus, validationToken, armExpiry, clearExpiry]);

  function openSelector(selector: SessionAccessSelector, origin: Focus["origin"]) {
    clearExpiry();
    setFocus({ selector, origin });
    setResolved(null);
    expectedRef.current = null;
    setExpected(null);
    setView("detail");
    notBeforeRef.current = Date.now();
    bumpToken();
    bumpValidation();
    dispatchLifecycle({ type: "open" });
    dispatchControl({ type: "reset" });
  }

  // URL-driven application of the same transition openSelector performs. It never calls the
  // router; a location that merely reflects the already-applied selector/origin re-opens nothing.
  function applyLocation(location: FocusedLocation) {
    if (location.kind === "focus") {
      const current = focusRef.current;
      if (current && current.origin === location.origin
        && selectorIdentity(current.selector) === selectorIdentity(location.selector)) return;
      openSelector(location.selector, location.origin);
      return;
    }
    clearExpiry();
    // Leaving a selection invalidates outstanding Take/validation/expiry before anything else, so
    // an old result can never restore a frame or keep focused polling alive.
    setResolved(null);
    expectedRef.current = null;
    setExpected(null);
    bumpToken();
    bumpValidation();
    if (location.kind === "invalid") {
      setFocus(null);
      setView("detail");
      dispatchControl({ type: "reset" });
      dispatchLifecycle({ type: "failure", status: "unavailable" });
      return;
    }
    setFocus(null);
    setView("mosaic");
    setMobilePane(null);
    dispatchControl({ type: "reset" });
    dispatchLifecycle({ type: "hide" });
  }

  function reconnect() {
    if (!focusRef.current) return;
    clearExpiry();
    notBeforeRef.current = Date.now();
    bumpToken();
    bumpValidation();
    dispatchLifecycle({ type: "reconnect" });
  }

  const { takeControl, releaseControl } = useTmuxControls({
    focusRef, expectedRef, tokenRef, controlBusyRef, notBeforeRef, clearExpiry, armExpiry,
    bumpToken, bumpValidation, dispatchLifecycle, dispatchControl, setResolved, t,
  });

  // User-initiated selections apply the state transition FIRST (synchronous frame/control
  // invalidation), then serialize the same selection into the canonical focused URL. An explicit
  // open PUSHES so Back can return to the previous view; an in-place switch REPLACES.
  function selectSession(session: string) {
    const origin = focusRef.current?.origin ?? "mosaic";
    const selector: SessionAccessSelector = { kind: "tmux", session };
    openSelector(selector, origin);
    navigate(sessionAccessHref(selector, origin), { replace: true });
  }

  function openCard(card: MissionCard, pane: MissionPane) {
    const selector = paneAccessSelector(card.dir, pane);
    if (!selector) return;
    openSelector(selector, "mosaic");
    navigate(sessionAccessHref(selector, "mosaic"));
  }

  const dataStamp = Math.max(projects.dataUpdatedAt, hub.dataUpdatedAt) || mountNow;
  const mission: Mission | null = useMemo(
    () => (view === "detail" ? null : buildMission(projects.data, hub.data, undefined, dataStamp)),
    [projects.data, hub.data, dataStamp, view],
  );
  const readiness = requiredMissionReadiness(projects.data, hub.data);
  const panesTailData = panesTail.data?.ok ? panesTail.data.data : null;
  const sessions = agents.data?.ok ? agents.data.data : null;
  const ttyd = config.data?.ok ? config.data.data : null;
  const mobileTarget = mission ? findMobilePane(mission.model.cards, mobilePane) : null;

  useEffect(() => {
    if (mobilePane && !mobileTarget) setMobilePane(null);
  }, [mobilePane, mobileTarget]);

  if (view === "detail") {
    return (
      <TmuxDetailView
        focus={focus}
        resolved={resolved}
        sessions={sessions}
        agentsError={agents.error}
        agentsIsError={agents.isError}
        configLoading={config.isLoading}
        ttyd={ttyd}
        control={control}
        lifecycle={lifecycle}
        validatedAt={lifecycle.frame !== null && target.dataUpdatedAt > 0 ? target.dataUpdatedAt : null}
        onSelect={selectSession}
        onTakeControl={takeControl}
        onReleaseControl={releaseControl}
        onReconnect={reconnect}
        t={t}
        tTitle={tTitle}
      />
    );
  }

  const mobileLines = mobilePane ? (panesTailData?.find((p) => p.pane === mobilePane)?.lines ?? null) : null;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto jax-scroll [animation:jax-rise_.4s_ease]">
      <h1 className="sr-only">{tTitle("sessions")}</h1>
      <Mosaic
        readiness={readiness} cards={mission?.model.cards ?? []} panesTail={panesTailData}
        busy={busy} onAction={async (url, body) => { setBusy(true); await postWorkflowAction(url, body); setBusy(false); }}
        onOpenDetail={openCard} onOpenMobile={setMobilePane}
      />
      {mobileTarget ? (
        <MosaicCellDetail
          card={mobileTarget.card} pane={mobileTarget.pane} session={mobileTarget.session} lines={mobileLines}
          busy={busy} onAction={async (url, body) => { setBusy(true); await postWorkflowAction(url, body); setBusy(false); }}
          onClose={() => setMobilePane(null)}
        />
      ) : null}
    </div>
  );
}
