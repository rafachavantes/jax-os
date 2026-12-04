"use client";

import type { RefObject } from "react";
import { apiFetch } from "@/api/client";
import type { ResolvedSessionAccess, TakenSessionAccess } from "@/lib/sessionAccess";
import { accessLifecycle, controlStateReducer } from "@/components/sessions/TerminalPanel";
import { selectorIdentity } from "./targetValidation";
import type { ExpectedSessionTarget } from "@/lib/sessionAccess";
import type { Focus } from "./targetValidation";

type Deps = {
  focusRef: RefObject<Focus | null>;
  expectedRef: RefObject<ExpectedSessionTarget | null>;
  tokenRef: RefObject<number>;
  controlBusyRef: RefObject<boolean>;
  notBeforeRef: RefObject<number>;
  clearExpiry: () => void;
  armExpiry: (receivedAt: number) => void;
  bumpToken: () => number;
  bumpValidation: () => void;
  dispatchLifecycle: (action: Parameters<typeof accessLifecycle>[1]) => void;
  dispatchControl: (action: Parameters<typeof controlStateReducer>[1]) => void;
  setResolved: (access: ResolvedSessionAccess) => void;
  t: (key: string) => string;
};

// Take/Release control POSTs and their synchronous staleness guards. Extracted from the page so
// the stateful orchestration file keeps under its line cap without losing behavior.
export function useTmuxControls(deps: Deps) {
  const {
    focusRef, expectedRef, tokenRef, controlBusyRef, notBeforeRef,
    clearExpiry, armExpiry, bumpToken, bumpValidation, dispatchLifecycle, dispatchControl, setResolved, t,
  } = deps;

  async function postJson<T>(url: string, body: unknown): Promise<{ ok: boolean; data?: T; error?: string }> {
    try {
      const res = await apiFetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const json = (await res.json().catch(() => null)) as { ok?: boolean; data?: T; error?: string } | null;
      return json && typeof json === "object" ? { ok: json.ok === true, data: json.data, error: json.error } : { ok: false };
    } catch {
      return { ok: false };
    }
  }

  async function takeControl() {
    const current = focusRef.current;
    const binding = expectedRef.current;
    if (controlBusyRef.current || !current || !binding) return;
    const selector = current.selector;
    const token = bumpToken();
    controlBusyRef.current = true;
    clearExpiry();
    dispatchLifecycle({ type: "takeStart" });
    dispatchControl({ type: "request", action: "take" });
    try {
      const res = await postJson<TakenSessionAccess>("/api/tmux/take-control", { selector, expected: binding });
      const stillCurrent = tokenRef.current === token
        && focusRef.current !== null && selectorIdentity(focusRef.current.selector) === selectorIdentity(selector);
      if (res.ok && res.data?.rwUrl && stillCurrent) {
        setResolved(res.data);
        dispatchLifecycle({ type: "takeOk", rwUrl: res.data.rwUrl });
        armExpiry(Date.now());
        dispatchControl({ type: "settle", action: "take", ok: true, error: null, current: true });
      } else {
        if (stillCurrent) dispatchLifecycle({ type: "takeFailed" });
        dispatchControl({ type: "settle", action: "take", ok: false, error: res.error ?? t("controlFailed"), current: stillCurrent });
      }
    } finally {
      controlBusyRef.current = false;
    }
  }

  async function releaseControl() {
    const current = focusRef.current;
    const binding = expectedRef.current;
    if (controlBusyRef.current || !current || !binding) return;
    const selector = current.selector;
    const token = bumpToken();
    controlBusyRef.current = true;
    clearExpiry();
    // Synchronous read-only transition BEFORE any await; the release starts a NEW validation
    // lifetime, so the RO reattach needs its own fresh success.
    dispatchLifecycle({ type: "releaseStart" });
    dispatchControl({ type: "request", action: "release" });
    bumpValidation();
    notBeforeRef.current = Date.now();
    try {
      const res = await postJson("/api/tmux/release-control", { selector, expected: binding });
      const stillCurrent = tokenRef.current === token
        && focusRef.current !== null && selectorIdentity(focusRef.current.selector) === selectorIdentity(selector);
      dispatchControl({ type: "settle", action: "release", ok: res.ok, error: res.ok ? null : (res.error ?? t("controlFailed")), current: stillCurrent });
    } finally {
      controlBusyRef.current = false;
    }
  }

  return { takeControl, releaseControl };
}
