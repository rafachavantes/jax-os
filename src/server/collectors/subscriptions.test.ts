import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const fsState = vi.hoisted(() => ({ files: {} as Record<string, string> }));
vi.mock("node:fs", () => ({
  readFileSync: (path: string) => {
    if (!(path in fsState.files)) throw new Error("ENOENT");
    return fsState.files[path];
  },
}));
vi.mock("node:os", () => ({ homedir: () => "/home/test" }));

import {
  getSubscriptions, nativeCredentialsConfigured, parseClaudeCreds, parseClaudeUsage, parseCodexCreds, parseCodexUsage,
  parseGeminiCreds, parseGeminiUsage, parseOpenCodeGoUsage,
  type ProviderUsage, type SubscriptionsFetchers,
} from "./subscriptions";

const usage = (provider: ProviderUsage["provider"]): ProviderUsage =>
  ({ provider, plan: null, fiveHour: null, weekly: null, models: [] });

const fakeFetchers = (): SubscriptionsFetchers => ({
  claude: vi.fn().mockResolvedValue(usage("anthropic")),
  codex: vi.fn().mockResolvedValue(usage("codex")),
  opencodeGo: vi.fn().mockResolvedValue(usage("opencode")),
  gemini: vi.fn().mockResolvedValue(usage("gemini")),
});

describe("getSubscriptions — per-provider gate (spec decision 14)", () => {
  it("a disabled slot returns {ok:false,error:disabled}", async () => {
    const result = await getSubscriptions({ claude: false, codex: true, opencodeGo: true, agy: true }, fakeFetchers());
    expect(result.anthropic).toEqual({ ok: false, error: "disabled" });
  });
  it("turning off exactly one provider leaves the other two slots' pass/fail behavior untouched", async () => {
    const fetchers = fakeFetchers();
    const allOn = await getSubscriptions({ claude: true, codex: true, opencodeGo: true, agy: true }, fetchers);
    const codexOff = await getSubscriptions({ claude: true, codex: false, opencodeGo: true, agy: true }, fetchers);
    expect(codexOff.anthropic).toEqual(allOn.anthropic);
    expect(codexOff.opencode).toEqual(allOn.opencode);
    expect(codexOff.codex).toEqual({ ok: false, error: "disabled" });
  });
});

// F4 (cold review): the injectable fetch seam's whole point — every provider proven, in one
// matrix, to never invoke its OWN fetcher when disabled.
describe("getSubscriptions — per-provider fetch seam matrix (F4, cold review)", () => {
  it.each([
    { name: "claude", enabled: { claude: false, codex: true, opencodeGo: true, agy: true }, slot: "anthropic" as const, fetcherKey: "claude" as const },
    { name: "codex", enabled: { claude: true, codex: false, opencodeGo: true, agy: true }, slot: "codex" as const, fetcherKey: "codex" as const },
    { name: "opencodeGo", enabled: { claude: true, codex: true, opencodeGo: false, agy: true }, slot: "opencode" as const, fetcherKey: "opencodeGo" as const },
    { name: "agy", enabled: { claude: true, codex: true, opencodeGo: true, agy: false }, slot: "gemini" as const, fetcherKey: "gemini" as const },
  ])("disabled $name returns {ok:false,error:disabled} without invoking its own fetcher", async ({ enabled, slot, fetcherKey }) => {
    const fetchers = fakeFetchers();
    const result = await getSubscriptions(enabled, fetchers);
    expect(result[slot]).toEqual({ ok: false, error: "disabled" });
    expect(fetchers[fetcherKey]).not.toHaveBeenCalled();
  });
});

describe("parseClaudeUsage", () => {
  it("maps camelCase windows and reads utilization as percent", () => {
    const u = parseClaudeUsage(
      {
        fiveHour: { utilization: 42, resetsAt: "2026-07-08T15:00:00Z" },
        sevenDay: { utilization: 87, resetsAt: "2026-07-12T00:00:00Z" },
        sevenDayOpus: { utilization: 10, resetsAt: "2026-07-12T00:00:00Z" },
      },
      "max",
    );
    expect(u.fiveHour).toEqual({ usedPercent: 42, resetsAt: "2026-07-08T15:00:00Z" });
    expect(u.weekly?.usedPercent).toBe(87);
    expect(u.models).toEqual([{ name: "Opus", weekly: { usedPercent: 10, resetsAt: "2026-07-12T00:00:00Z" } }]);
    expect(u.plan).toBe("max");
  });

  it("treats utilization 1 as 1%, not a full window", () => {
    const u = parseClaudeUsage({ fiveHour: { utilization: 1, resetsAt: "x" } }, null);
    expect(u.fiveHour?.usedPercent).toBe(1);
  });

  it("accepts snake_case aliases and missing windows", () => {
    const u = parseClaudeUsage({ five_hour: { utilization: 50, resets_at: "x" } }, null);
    expect(u.fiveHour).toEqual({ usedPercent: 50, resetsAt: "x" });
    expect(u.weekly).toBeNull();
    expect(u.models).toEqual([]);
  });

  const scoped = (model: unknown, percent: unknown = 2) => ({
    kind: "weekly_scoped", group: "weekly", percent, resets_at: "2026-11-29T02:00:00.299424+00:00",
    scope: { model, surface: null },
  });

  it("reads per-model weekly limits from the limits list", () => {
    const u = parseClaudeUsage(
      {
        seven_day_opus: null,
        limits: [
          { kind: "session", group: "session", percent: 5, scope: null },
          { kind: "weekly_all", group: "weekly", percent: 2, scope: null },
          scoped({ id: null, display_name: "Fable" }),
        ],
      },
      null,
    );
    expect(u.models).toEqual([{ name: "Fable", weekly: { usedPercent: 2, resetsAt: "2026-11-29T02:00:00.299424+00:00" } }]);
  });

  it("ignores malformed limits entries and dedupes legacy names", () => {
    const u = parseClaudeUsage(
      {
        seven_day_opus: { utilization: 10, resets_at: "x" },
        limits: [
          null, "x", { kind: "weekly_scoped" },
          scoped({ display_name: "" }), scoped(null), scoped({ display_name: "Fable" }, "2"),
          scoped({ display_name: "Opus" }, 7),
        ],
      },
      null,
    );
    expect(u.models.map((m) => [m.name, m.weekly.usedPercent])).toEqual([["Opus", 7]]);
  });
});

describe("parseClaudeCreds", () => {
  const NOW = 1_783_339_200_000;
  it("extracts token and plan", () => {
    const c = parseClaudeCreds(
      { claudeAiOauth: { accessToken: "tok", expiresAt: NOW + 3_600_000, subscriptionType: "max" } },
      NOW,
    );
    expect(c).toEqual({ token: "tok", plan: "max" });
  });
  it("throws expired when under 5 minutes left", () => {
    expect(() =>
      parseClaudeCreds({ claudeAiOauth: { accessToken: "tok", expiresAt: NOW + 60_000 } }, NOW),
    ).toThrow("expired");
  });
  it("throws missing-credentials on malformed input", () => {
    expect(() => parseClaudeCreds({}, NOW)).toThrow("missing-credentials");
  });
});

describe("parseCodexUsage", () => {
  it("maps primary→5h and secondary→weekly with epoch reset", () => {
    const u = parseCodexUsage({
      plan_type: "plus",
      rate_limit: {
        primary_window: { used_percent: 12, limit_window_seconds: 18000, reset_at: 1783350000 },
        secondary_window: { usage_percent: 55.4, limit_window_seconds: 604800, reset_at: 1783600000 },
      },
    });
    expect(u.fiveHour).toEqual({ usedPercent: 12, resetsAt: new Date(1783350000 * 1000).toISOString() });
    expect(u.weekly?.usedPercent).toBe(55);
    expect(u.plan).toBe("plus");
  });

  it("classifies a lone window by its length", () => {
    const u = parseCodexUsage({
      rate_limit: { primary_window: { used_percent: 9, limit_window_seconds: 604800 } },
    });
    expect(u.fiveHour).toBeNull();
    expect(u.weekly?.usedPercent).toBe(9);
  });
});

describe("parseCodexCreds", () => {
  it("extracts access token + account id", () => {
    expect(parseCodexCreds({ tokens: { access_token: "t", account_id: "a" } })).toEqual({ token: "t", accountId: "a" });
  });
  it("throws missing-credentials without tokens", () => {
    expect(() => parseCodexCreds({ OPENAI_API_KEY: "k" })).toThrow("missing-credentials");
  });
});

describe("nativeCredentialsConfigured (diff review e52d9e6dc555 F3)", () => {
  const CLAUDE_CREDS = "/home/test/.claude/.credentials.json";
  const CODEX_CREDS = "/home/test/.codex/auth.json";

  beforeEach(() => {
    fsState.files = {};
    delete process.env.OPENCODE_GO_API_KEY;
  });
  afterEach(() => {
    delete process.env.OPENCODE_GO_API_KEY;
  });

  it("claude true only when ~/.claude/.credentials.json has a usable oauth token", () => {
    expect(nativeCredentialsConfigured().claude).toBe(false); // absent
    fsState.files[CLAUDE_CREDS] = JSON.stringify({ claudeAiOauth: { accessToken: "tok", expiresAt: Date.now() + 3_600_000 } });
    expect(nativeCredentialsConfigured().claude).toBe(true);
    fsState.files[CLAUDE_CREDS] = JSON.stringify({ claudeAiOauth: { accessToken: "tok", expiresAt: Date.now() + 60_000 } });
    expect(nativeCredentialsConfigured().claude).toBe(false); // same expired rule parseClaudeCreds throws on
  });

  it("codex true only when ~/.codex/auth.json parses via parseCodexCreds", () => {
    expect(nativeCredentialsConfigured().codex).toBe(false);
    fsState.files[CODEX_CREDS] = JSON.stringify({ tokens: { access_token: "t" } });
    expect(nativeCredentialsConfigured().codex).toBe(true);
    fsState.files[CODEX_CREDS] = JSON.stringify({ OPENAI_API_KEY: "k" });
    expect(nativeCredentialsConfigured().codex).toBe(false);
  });

  it("opencodeGo true only when OPENCODE_GO_API_KEY is set", () => {
    expect(nativeCredentialsConfigured().opencodeGo).toBe(false);
    process.env.OPENCODE_GO_API_KEY = "x";
    expect(nativeCredentialsConfigured().opencodeGo).toBe(true);
  });

  it("never returns the token value itself — booleans only", () => {
    fsState.files[CLAUDE_CREDS] = JSON.stringify({ claudeAiOauth: { accessToken: "SECRET-TOKEN", expiresAt: Date.now() + 3_600_000 } });
    process.env.OPENCODE_GO_API_KEY = "SECRET-ENV";
    const result = nativeCredentialsConfigured();
    expect(Object.values(result).every((v) => typeof v === "boolean")).toBe(true);
    expect(JSON.stringify(result)).not.toContain("SECRET");
  });
});

describe("parseOpenCodeGoUsage", () => {
  it("maps rolling/weekly/monthly windows from the proven response shape", () => {
    const u = parseOpenCodeGoUsage({
      usage: {
        rolling: { status: "ok", percent: 12, resetsAt: "2026-09-19T20:00:00Z" },
        weekly: { status: "ok", percent: 48.6, resetsAt: "2026-09-22T00:00:00Z" },
        monthly: { status: "warning", percent: 91, resetsAt: "2026-10-01T00:00:00Z" },
      },
    });
    expect(u.fiveHour).toEqual({ usedPercent: 12, resetsAt: "2026-09-19T20:00:00Z" });
    expect(u.weekly).toEqual({ usedPercent: 49, resetsAt: "2026-09-22T00:00:00Z" });
    expect(u.monthly).toEqual({ usedPercent: 91, resetsAt: "2026-10-01T00:00:00Z" });
    expect(u.plan).toBeNull();
    expect(u.models).toEqual([]);
  });

  it("tolerates a missing usage block", () => {
    const u = parseOpenCodeGoUsage({});
    expect(u.fiveHour).toBeNull();
    expect(u.weekly).toBeNull();
    expect(u.monthly).toBeNull();
  });
});

describe("parseGeminiCreds", () => {
  const NOW = 1_783_339_200_000;
  it("extracts the access token and accepts a future expiry", () => {
    expect(parseGeminiCreds(
      { token: { access_token: "tok", expiry: new Date(NOW + 3_600_000).toISOString() } },
      NOW,
    )).toEqual({ token: "tok" });
  });
  it("throws missing-credentials without a usable token", () => {
    expect(() => parseGeminiCreds({}, NOW)).toThrow("missing-credentials");
    expect(() => parseGeminiCreds({ token: { access_token: "" } }, NOW)).toThrow("missing-credentials");
  });
  it("throws expired within 5 minutes or in the past", () => {
    expect(() => parseGeminiCreds(
      { token: { access_token: "tok", expiry: new Date(NOW + 60_000).toISOString() } }, NOW,
    )).toThrow("expired");
    expect(() => parseGeminiCreds(
      { token: { access_token: "tok", expiry: new Date(NOW - 60_000).toISOString() } }, NOW,
    )).toThrow("expired");
  });
});

describe("parseGeminiUsage", () => {
  const MODELS = {
    models: {
      "gemini-3-flash": {
        displayName: "Gemini 3 Flash",
        quotaInfo: { remainingFraction: 0.75, resetTime: "2026-12-01T01:53:50Z" },
      },
      "claude-opus-5-5-low": {
        displayName: "Claude Opus 5.5 (Low)",
        quotaInfo: { remainingFraction: 0.9, resetTime: "2026-12-01T01:54:53Z" },
      },
    },
  };

  it("maps the minimum Gemini fraction into the 5h window and groups model quotas", () => {
    expect(parseGeminiUsage(MODELS, "Google AI Ultra")).toEqual({
      provider: "gemini",
      plan: "Google AI Ultra",
      fiveHour: { usedPercent: 25, resetsAt: "2026-12-01T01:53:50Z" },
      weekly: null,
      models: [
        { name: "Gemini", weekly: { usedPercent: 25, resetsAt: "2026-12-01T01:53:50Z" } },
        { name: "Claude / GPT", weekly: { usedPercent: 10, resetsAt: "2026-12-01T01:54:53Z" } },
      ],
    });
  });

  it("clamps out-of-range fractions to [0, 1]", () => {
    const u = parseGeminiUsage(
      {
        models: {
          "gemini-big": { quotaInfo: { remainingFraction: 1.7 } },
          "gemini-negative": { quotaInfo: { remainingFraction: -0.5 } },
        },
      },
      null,
    );
    expect(u.fiveHour).toEqual({ usedPercent: 100, resetsAt: null });
    expect(u.models).toEqual([{ name: "Gemini", weekly: { usedPercent: 100, resetsAt: null } }]);
  });

  it("returns a null 5h window when no Gemini model carries a valid fraction", () => {
    const u = parseGeminiUsage({ models: { "gemini-x": { displayName: "x" }, "claude-x": { quotaInfo: {} } } }, null);
    expect(u.fiveHour).toBeNull();
    expect(u.models).toEqual([]);
  });

  it("compares unrounded remainingFraction before rounding so the more depleted model supplies resetsAt", () => {
    const u = parseGeminiUsage(
      {
        models: {
          "gemini-a": { quotaInfo: { remainingFraction: 0.754, resetTime: "2026-12-01T01:00:00Z" } },
          "gemini-b": { quotaInfo: { remainingFraction: 0.746, resetTime: "2026-12-01T05:00:00Z" } },
        },
      },
      null,
    );
    expect(u.fiveHour).toEqual({ usedPercent: 25, resetsAt: "2026-12-01T05:00:00Z" });
  });

  it("keeps non-Gemini quotas in their own bucket without inventing a 5h window", () => {
    const u = parseGeminiUsage(
      { models: { "claude-opus-5-5-low": { quotaInfo: { remainingFraction: 0.4, resetTime: "2026-12-01T02:00:00Z" } } } },
      null,
    );
    expect(u.fiveHour).toBeNull();
    expect(u.models).toEqual([{ name: "Claude / GPT", weekly: { usedPercent: 60, resetsAt: "2026-12-01T02:00:00Z" } }]);
  });
});

describe("nativeCredentialsConfigured — agy", () => {
  const GEMINI_CREDS = "/home/test/.gemini/antigravity-cli/antigravity-oauth-token";

  beforeEach(() => {
    fsState.files = {};
  });

  it("agy true only when the antigravity token is present and not expired", () => {
    expect(nativeCredentialsConfigured().agy).toBe(false);
    fsState.files[GEMINI_CREDS] = JSON.stringify({
      token: { access_token: "tok", expiry: new Date(Date.now() + 3_600_000).toISOString() },
    });
    expect(nativeCredentialsConfigured().agy).toBe(true);
    fsState.files[GEMINI_CREDS] = JSON.stringify({
      token: { access_token: "tok", expiry: new Date(Date.now() + 60_000).toISOString() },
    });
    expect(nativeCredentialsConfigured().agy).toBe(false);
    fsState.files[GEMINI_CREDS] = "{not-json";
    expect(nativeCredentialsConfigured().agy).toBe(false);
  });
});
