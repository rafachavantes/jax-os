import { apiFetch } from "@/api/client";
import { accessFailureStatus, accessLifecycle, controlStateReducer, initialAccessLifecycle, type AccessStatus } from "@/components/sessions/TerminalPanel";
import {
  parseExpectedTarget,
  parseSessionAccessOrigin,
  parseSessionAccessSelector,
  sessionAccessHref,
  type ExpectedSessionTarget,
  type ResolvedSessionAccess,
  type SessionAccessCode,
  type SessionAccessSelector,
} from "@/lib/sessionAccess";

export type Focus = { selector: SessionAccessSelector; origin: "home" | "mosaic" | null };
type TargetResult = { ok: true; data: ResolvedSessionAccess } | { ok: false; code: SessionAccessCode; error: string };

export const REQUEST_TIMEOUT_MS = 5_000;
export const FRESHNESS_MS = 10_000;
export const TARGET_POLL_MS = 5_000;

export function selectorIdentity(selector: SessionAccessSelector): string {
  return selector.kind === "card"
    ? `card|${selector.project}|${selector.harnessSession ?? ""}|${selector.pane}|${selector.incarnation}`
    : `tmux|${selector.session}`;
}

// The client receipt's Data.now() drives freshness; the server's observedAt is display only.
export function targetFreshness(receivedAt: number, now: number): "fresh" | "expired" {
  const age = now - receivedAt;
  return age < 0 || age >= FRESHNESS_MS ? "expired" : "fresh";
}

export function targetQueryString(
  selector: SessionAccessSelector,
  expected: ExpectedSessionTarget | null,
): string {
  const params = new URLSearchParams();
  if (selector.kind === "card") {
    params.set("kind", "card");
    params.set("project", selector.project);
    params.set("harnessSession", selector.harnessSession ?? "");
    params.set("pane", selector.pane);
    params.set("incarnation", selector.incarnation);
  } else {
    params.set("kind", "tmux");
    params.set("session", selector.session);
  }
  if (expected) {
    params.set("expectedTarget", expected.target);
    params.set("expectedIncarnation", expected.incarnation);
  }
  return params.toString();
}

// Network rejection, timeout, non-success HTTP and a malformed envelope are all the SAME bounded
// unknown validation failure — never an exception escaping into the effect.
export const UNKNOWN_TARGET: TargetResult = { ok: false, code: "source-failure", error: "unavailable" };
const FAILURE_CODES = new Set<string>(["invalid-selector", "unconfigured", "unavailable", "lost-target", "source-failure"]);

export function parseTargetResult(json: unknown): TargetResult {
  if (!json || typeof json !== "object" || Array.isArray(json)) return UNKNOWN_TARGET;
  const record = json as Record<string, unknown>;
  if (record.ok === false) {
    const code = typeof record.code === "string" && FAILURE_CODES.has(record.code) ? record.code as SessionAccessCode : "source-failure";
    return { ok: false, code, error: typeof record.error === "string" ? record.error : "unavailable" };
  }
  if (record.ok !== true) return UNKNOWN_TARGET;
  const data = record.data;
  if (!data || typeof data !== "object" || Array.isArray(data)) return UNKNOWN_TARGET;
  const resolved = data as Record<string, unknown>;
  // `{ok:true}` without usable success data or binding is malformed, not a validation.
  if (!parseExpectedTarget(resolved.expected)) return UNKNOWN_TARGET;
  if (typeof resolved.roUrl !== "string" || resolved.roUrl.length === 0) return UNKNOWN_TARGET;
  if (typeof resolved.sessionName !== "string" || typeof resolved.observedAt !== "string") return UNKNOWN_TARGET;
  if (resolved.runtime !== "claude" && resolved.runtime !== "codex" && resolved.runtime !== "unknown") return UNKNOWN_TARGET;
  return { ok: true, data: data as ResolvedSessionAccess };
}

export async function fetchTarget(
  selector: SessionAccessSelector,
  expected: ExpectedSessionTarget | null,
  signal: AbortSignal,
  fetchImpl: typeof fetch = fetch,
  timeoutMs: number = REQUEST_TIMEOUT_MS,
): Promise<TargetResult> {
  try {
    const res = await apiFetch(`/api/tmux/target?${targetQueryString(selector, expected)}`, {
      signal: AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]),
      cache: "no-store",
    }, fetchImpl);
    if (!res.ok) return UNKNOWN_TARGET;
    return parseTargetResult(await res.json().catch(() => null));
  } catch {
    return UNKNOWN_TARGET;
  }
}

// Each request is tagged with the lifetime captured when it BEGINS (synchronous token + selector +
// expected binding). A result may act only while that exact lifetime is still current; the
// completion timestamp is freshness, never proof of generation.
export type ValidationLifetime = { token: number; selector: string; expected: string };
export type TargetResponse = { lifetime: ValidationLifetime; result: TargetResult };

export function targetAppliesTo(current: ValidationLifetime, response: ValidationLifetime): boolean {
  return current.token === response.token && current.selector === response.selector
    && current.expected === response.expected;
}

// A new lifetime is a new query entry: no in-flight or cached result of the previous one exists
// under it, so an explicit revalidation always issues a real request.
export function targetQueryKey(selector: string, token: number) {
  return ["tmux", "target", selector, token] as const;
}

// A fresh mount must always validate, even when the 5s global staleTime would
// otherwise serve a cached prior-mount result.
export function targetQueryConfig(selector: string, token: number) {
  return {
    queryKey: targetQueryKey(selector, token),
    staleTime: 0,
    refetchOnMount: "always" as const,
    retry: false,
  };
}

export type TargetApplication =
  | { kind: "ignore" }
  | { kind: "expired" }
  | { kind: "failure"; status: Extract<AccessStatus, "unknown" | "unavailable" | "lost-target" | "expired" | "unconfigured"> }
  | { kind: "ok"; data: ResolvedSessionAccess };

export function targetApplication(
  response: TargetResponse | undefined,
  current: ValidationLifetime | null,
  receivedAt: number,
  now: number,
  notBefore: number,
): TargetApplication {
  if (!current || !response || !targetAppliesTo(current, response.lifetime)) return { kind: "ignore" };
  if (receivedAt < notBefore) return { kind: "ignore" };
  if (targetFreshness(receivedAt, now) === "expired") return { kind: "expired" };
  if (!response.result.ok) return { kind: "failure", status: accessFailureStatus(response.result.code) };
  return { kind: "ok", data: response.result.data };
}

export type FocusedLocation =
  | { kind: "focus"; selector: SessionAccessSelector; origin: "home" | "mosaic" | null }
  | { kind: "invalid" }
  | { kind: "none" };

export function parseFocusedLocation(search: string): FocusedLocation {
  const params = new URLSearchParams(search);
  const selector = parseSessionAccessSelector(params);
  if (selector) return { kind: "focus", selector, origin: parseSessionAccessOrigin(params) };
  return params.has("kind") || params.has("session") || params.has("pane") ? { kind: "invalid" } : { kind: "none" };
}

// Back is decided ONLY by the fixed origin enum; no free-form return URL is ever accepted.
export function backHref(origin: "home" | "mosaic" | null): string {
  return origin === "mosaic" ? "/tmux" : "/";
}

// A new/larger window never trusts a free-form return URL; it revalidates and starts RO, and
// Back there falls back to Home because the origin enum is deliberately absent.
export function largerWindowHref(selector: SessionAccessSelector): string {
  const params = new URLSearchParams(sessionAccessHref(selector, "home").split("?")[1]);
  params.delete("from");
  return `/tmux?${params.toString()}`;
}

// The first render already reflects the live search string, so a same-route query navigation is
// visible immediately and a focused URL never needs an effect to become the focused view.
export function pageStateFromSearch(search: string): { view: "mosaic" | "detail"; focus: Focus | null; lifecycle: ReturnType<typeof accessLifecycle> } {
  const location = parseFocusedLocation(search);
  if (location.kind === "focus") {
    return {
      view: "detail",
      focus: { selector: location.selector, origin: location.origin },
      lifecycle: accessLifecycle(initialAccessLifecycle, { type: "open" }),
    };
  }
  if (location.kind === "invalid") {
    return {
      view: "detail",
      focus: null,
      lifecycle: accessLifecycle(initialAccessLifecycle, { type: "failure", status: "unavailable" }),
    };
  }
  return { view: "mosaic", focus: null, lifecycle: initialAccessLifecycle };
}

// Monotonic across mounts: every focused mount gets a distinct validation lifetime
// even when it remounts within the same millisecond.
let nextValidationToken = 1;
