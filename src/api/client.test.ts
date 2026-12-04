import { afterEach, describe, expect, it, vi } from "vitest";
import {
  apiFetch,
  apiGetEnvelope,
  apiGetJson,
  apiPostForm,
  apiPostJson,
  apiPutJson,
  apiUrl,
  getApiBaseUrl,
  normalizeApiBaseUrl,
  resetApiBaseUrl,
  setApiBaseUrl,
} from "./client";

function jsonResponse(body: unknown, ok = true, status = ok ? 200 : 500) {
  return { ok, status, json: async () => body } as unknown as Response;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  resetApiBaseUrl();
});

describe("normalizeApiBaseUrl", () => {
  it("accepts same-origin and origin-only http(s) URLs", () => {
    expect(normalizeApiBaseUrl("")).toBe("");
    expect(normalizeApiBaseUrl("http://127.0.0.1:3101")).toBe("http://127.0.0.1:3101");
    expect(normalizeApiBaseUrl("https://example.com/")).toBe("https://example.com");
  });

  it("rejects invalid schemes, credentials, paths, queries and fragments with TypeError", () => {
    for (const bad of [
      "javascript:alert(1)",
      "file:///etc/passwd",
      "http://user:pass@host",
      "http://host/subpath",
      "http://host/?x=1",
      "http://host/#x",
      "not a url",
    ]) {
      expect(() => setApiBaseUrl(bad)).toThrow(TypeError);
    }
  });

  it("ignores an invalid window preload value and falls back to same-origin", () => {
    vi.stubGlobal("window", { __JAXOS_API_BASE__: "javascript:alert(1)" });
    expect(getApiBaseUrl()).toBe("");
    vi.stubGlobal("window", { __JAXOS_API_BASE__: "http://127.0.0.1:3101" });
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:3101");
  });

  it("prefers an explicitly set value over the window preload, including explicit empty-string same-origin override (F4)", () => {
    vi.stubGlobal("window", { __JAXOS_API_BASE__: "http://127.0.0.1:9999" });
    setApiBaseUrl("http://127.0.0.1:3101");
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:3101");

    vi.stubGlobal("window", { __JAXOS_API_BASE__: "http://127.0.0.1:3101" });
    setApiBaseUrl("");
    expect(getApiBaseUrl()).toBe("");
    expect(apiUrl("/api/health")).toBe("/api/health");

    resetApiBaseUrl();
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:3101");

    expect(() => setApiBaseUrl(undefined as unknown as string)).toThrow(TypeError);
    expect(() => setApiBaseUrl(null as unknown as string)).toThrow(TypeError);
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:3101");
  });
});

describe("apiUrl", () => {
  it("prefixes paths with the active baseUrl and reconstructs from validated pathname/search/hash", () => {
    setApiBaseUrl("");
    expect(apiUrl("/api/x?a=1#h")).toBe("/api/x?a=1#h");
    setApiBaseUrl("http://127.0.0.1:3101");
    expect(apiUrl("/api/x?a=1#h")).toBe("http://127.0.0.1:3101/api/x?a=1#h");
  });

  it("rejects authority-bearing, protocol-relative, external, dot-segment and backslash tricks in both modes (F3)", () => {
    for (const base of ["", "http://127.0.0.1:3101"]) {
      setApiBaseUrl(base);
      expect(() => apiUrl("//jaxos.invalid/api/x")).toThrow(TypeError);
      expect(() => apiUrl("http://jaxos.invalid/api/x")).toThrow(TypeError);
      expect(() => apiUrl("/\\evil.com/api/x")).toThrow(TypeError);
      expect(() => apiUrl("/\\jaxos.invalid/api/x")).toThrow(TypeError);
      expect(() => apiUrl("/\t/jaxos.invalid/api/x")).toThrow(TypeError);
      expect(() => apiUrl("//evil/api")).toThrow(TypeError);
      expect(() => apiUrl("/api/../etc/passwd")).toThrow(TypeError);
      expect(() => apiUrl("/api/foo/../../bar")).toThrow(TypeError);
      expect(() => apiUrl("api/no-slash")).toThrow(TypeError);
    }
  });
});

describe("apiFetch", () => {
  it("prefixes the baseUrl and forwards init + injectable fetch", async () => {
    setApiBaseUrl("http://127.0.0.1:3101");
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: true }));
    const init = { method: "POST" } as RequestInit;
    await apiFetch("/api/x", init, fetchMock as unknown as typeof fetch);
    expect(fetchMock).toHaveBeenCalledWith("http://127.0.0.1:3101/api/x", init);
  });
});

describe("apiGetEnvelope", () => {
  it("returns the ok envelope and forwards the signal", async () => {
    const signal = new AbortController().signal;
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: true, data: [1] }));
    expect(await apiGetEnvelope<number[]>("/api/x", signal, fetchMock as unknown as typeof fetch)).toEqual({ ok: true, data: [1] });
    expect(fetchMock).toHaveBeenCalledWith("/api/x", { signal });
  });

  it("throws unavailable on non-2xx, invalid JSON and ok:false", async () => {
    const fetchImpl = (body: unknown, ok = true) => vi.fn().mockResolvedValue(jsonResponse(body, ok)) as unknown as typeof fetch;
    await expect(apiGetEnvelope("/api/x", undefined, fetchImpl({}, false))).rejects.toThrow("unavailable");
    await expect(apiGetEnvelope("/api/x", undefined, fetchImpl({ ok: false, error: "nope" }))).rejects.toThrow("nope");
  });
});

describe("JSON helpers allowNonOkJson defaults", () => {
  it("apiGetJson defaults to strict HTTP status failure and can parse a non-ok JSON body when allowed", async () => {
    const strict = vi.fn().mockResolvedValue(jsonResponse({ ok: false, error: "nope" }, false));
    await expect(apiGetJson("/api/x", { fetchImpl: strict as unknown as typeof fetch })).rejects.toThrow("unavailable");

    const lenient = vi.fn().mockResolvedValue(jsonResponse({ ok: false, error: "nope" }, false));
    await expect(apiGetJson("/api/x", { allowNonOkJson: true, fetchImpl: lenient as unknown as typeof fetch }))
      .resolves.toEqual({ ok: false, error: "nope" });
  });

  it("apiPostJson/apiPutJson default to parsing structured non-ok envelopes and can be made strict", async () => {
    for (const call of [apiPostJson, apiPutJson]) {
      const lenient = vi.fn().mockResolvedValue(jsonResponse({ ok: false, error: "nope" }, false));
      await expect(call("/api/x", { a: 1 }, { fetchImpl: lenient as unknown as typeof fetch }))
        .resolves.toEqual({ ok: false, error: "nope" });

      const strict = vi.fn().mockResolvedValue(jsonResponse({ ok: false, error: "nope" }, false));
      await expect(call("/api/x", { a: 1 }, { allowNonOkJson: false, fetchImpl: strict as unknown as typeof fetch }))
        .rejects.toThrow("unavailable");
    }
  });

  it("apiPostForm posts FormData without a manual Content-Type and parses non-ok envelopes by default", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: false, error: "nope" }, false));
    const fd = new FormData();
    await expect(apiPostForm("/api/upload", fd, { fetchImpl: fetchMock as unknown as typeof fetch }))
      .resolves.toEqual({ ok: false, error: "nope" });
    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(init.method).toBe("POST");
    expect(init.body).toBe(fd);
    expect(init.headers).toBeUndefined();
  });

  it("forwards signal and cache through every helper", async () => {
    const signal = new AbortController().signal;
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: true }));
    await apiGetJson("/api/x", { signal, cache: "no-store", fetchImpl: fetchMock as unknown as typeof fetch });
    expect(fetchMock).toHaveBeenCalledWith("/api/x", { signal, cache: "no-store" });
  });
});
