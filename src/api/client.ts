// The ONE browser network boundary. Every frontend HTTP call and every /api/*
// media/download URL goes through here so a future Electron preload can inject
// window.__JAXOS_API_BASE__ without touching call sites.

declare global {
  interface Window {
    __JAXOS_API_BASE__?: string;
  }
}

export type ApiJsonOptions = {
  signal?: AbortSignal;
  cache?: RequestCache;
  fetchImpl?: typeof fetch;
  allowNonOkJson?: boolean;
};

const PLACEHOLDER_ORIGIN = "http://jaxos.invalid";

// Same-origin is ""; any explicit value must be an origin only (no path, query,
// fragment or credentials). Invalid input throws TypeError.
export function normalizeApiBaseUrl(raw: unknown): string {
  if (raw === undefined || raw === null) return "";
  if (typeof raw !== "string") throw new TypeError("invalid api base url");
  const value = raw.trim();
  if (value === "") return "";
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    throw new TypeError("invalid api base url");
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") throw new TypeError("invalid api base url scheme");
  if (url.username !== "" || url.password !== "") throw new TypeError("api base url must not carry credentials");
  if (url.search !== "" || url.hash !== "") throw new TypeError("api base url must not carry query or fragment");
  if (url.pathname !== "/") throw new TypeError("api base url must be an origin");
  return url.origin;
}

let explicitBaseUrl: string | undefined = undefined;

export function setApiBaseUrl(url: string | undefined): void {
  if (url === undefined) {
    explicitBaseUrl = undefined;
    return;
  }
  explicitBaseUrl = normalizeApiBaseUrl(url);
}

export function resetApiBaseUrl(): void {
  explicitBaseUrl = undefined;
}

export function getApiBaseUrl(): string {
  if (explicitBaseUrl !== undefined) return explicitBaseUrl;
  if (typeof window !== "undefined" && "__JAXOS_API_BASE__" in window) {
    try {
      return normalizeApiBaseUrl(window.__JAXOS_API_BASE__);
    } catch {
      return "";
    }
  }
  return "";
}

// Validates a relative /api/... path against a throwaway origin, then prefixes
// the active baseUrl. Rejects protocol-relative/external URLs, backslash
// authority tricks, control characters and dot-segment escapes, and reconstructs
// the output from the validated pathname/search/hash.
export function apiUrl(path: string): string {
  if (typeof path !== "string" || !path.startsWith("/")) throw new TypeError("api path must start with /");
  if (path.startsWith("//") || path.startsWith("/\\") || /[\u0000-\u001f\u007f]/.test(path)) {
    throw new TypeError("api path must not contain authority or control characters");
  }
  let resolved: URL;
  try {
    resolved = new URL(path, PLACEHOLDER_ORIGIN);
  } catch {
    throw new TypeError("invalid api path");
  }
  if (resolved.origin !== PLACEHOLDER_ORIGIN) throw new TypeError("api path must stay same-origin");
  if (resolved.pathname !== "/api" && !resolved.pathname.startsWith("/api/")) {
    throw new TypeError("api path must stay under /api");
  }
  return `${getApiBaseUrl()}${resolved.pathname}${resolved.search}${resolved.hash}`;
}

export function apiFetch(path: string, init?: RequestInit, fetchImpl?: typeof fetch): Promise<Response> {
  const call = fetchImpl ?? fetch;
  const url = apiUrl(path);
  return init === undefined ? call(url) : call(url, init);
}

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

export async function apiGetEnvelope<T>(
  path: string,
  signal?: AbortSignal,
  fetchImpl?: typeof fetch,
): Promise<{ ok: true; data: T }> {
  const res = await apiFetch(path, { signal }, fetchImpl);
  if (!res.ok) throw new Error("unavailable");
  let json: unknown;
  try {
    json = await res.json();
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw new Error("unavailable");
  }
  if (!json || typeof json !== "object" || !("ok" in json)) throw new Error("unavailable");
  const env = json as { ok: true; data: T } | { ok: false; error: string };
  if (!env.ok) throw new Error(env.error || "unavailable");
  return env;
}

async function requestJson<T>(
  method: "GET" | "POST" | "PUT" | "FORM",
  path: string,
  body: unknown,
  opts: ApiJsonOptions | undefined,
  defaultAllowNonOkJson: boolean,
): Promise<T> {
  const init: RequestInit = { signal: opts?.signal, cache: opts?.cache };
  if (method === "POST" || method === "PUT") {
    init.method = method;
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  } else if (method === "FORM") {
    init.method = "POST";
    init.body = body as FormData;
  }
  const res = await apiFetch(path, init, opts?.fetchImpl);
  const allow = opts?.allowNonOkJson ?? defaultAllowNonOkJson;
  if (!res.ok && !allow) throw new Error("unavailable");
  return (await res.json()) as T;
}

export function apiGetJson<T>(path: string, opts?: ApiJsonOptions): Promise<T> {
  return requestJson<T>("GET", path, undefined, opts, false);
}

export function apiPostJson<T>(path: string, body: unknown, opts?: ApiJsonOptions): Promise<T> {
  return requestJson<T>("POST", path, body, opts, true);
}

export function apiPutJson<T>(path: string, body: unknown, opts?: ApiJsonOptions): Promise<T> {
  return requestJson<T>("PUT", path, body, opts, true);
}

export function apiPostForm<T>(path: string, formData: FormData, opts?: ApiJsonOptions): Promise<T> {
  return requestJson<T>("FORM", path, formData, opts, true);
}
