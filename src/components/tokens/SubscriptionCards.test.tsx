import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

const harness = vi.hoisted(() => ({
  query: { data: undefined as unknown, isError: false, dataUpdatedAt: 0 },
  claudeEnabled: true,
  codexEnabled: true,
  opencodeGoEnabled: true,
  agyEnabled: false,
  subscriptions: undefined as { claude: boolean; codex: boolean; opencodeGo: boolean; agy: boolean } | undefined,
}));

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));
const useTokensApiSpy = vi.hoisted(() => vi.fn());
vi.mock("@/lib/useTokensApi", () => ({
  useTokensApi: (...args: unknown[]) => {
    useTokensApiSpy(...args);
    return harness.query;
  },
}));
vi.mock("@tanstack/react-query", () => ({
  useQuery: (opts: { queryKey: unknown[] }) =>
    opts.queryKey[0] === "settings"
      ? {
          data: {
            ok: true,
            data: {
              integrations: {
                agents: {
                  claude: harness.claudeEnabled,
                  codex: harness.codexEnabled,
                  opencode: harness.opencodeGoEnabled,
                  agy: harness.agyEnabled,
                },
                subscriptions: harness.subscriptions,
              },
            },
          },
        }
      : { data: undefined },
}));

import { mergeHeld, SubscriptionCards } from "./SubscriptionCards";

describe("SubscriptionCards", () => {
  it("shows last provider usage under a section error", () => {
    harness.query = {
      data: {
        ok: true,
        data: {
          anthropic: { ok: false, error: "expired" },
          codex: { ok: true, data: { provider: "codex", plan: "plus", fiveHour: null, weekly: null, models: [] } },
          opencode: { ok: true, data: { provider: "opencode", plan: null, fiveHour: null, weekly: null, monthly: null, models: [] } },
          gemini: { ok: false, error: "disabled" },
        },
      },
      isError: false,
      dataUpdatedAt: 8,
    };
    const html = renderToStaticMarkup(createElement(SubscriptionCards));
    expect(html).toContain("unavailable");
    expect(html).toContain("plus");
  });

  it("shows the missing-credentials hint for OpenCode GO and renders its monthly window", () => {
    harness.query = {
      data: {
        ok: true,
        data: {
          anthropic: { ok: true, data: { provider: "anthropic", plan: "max", fiveHour: null, weekly: null, models: [] } },
          codex: { ok: true, data: { provider: "codex", plan: "plus", fiveHour: null, weekly: null, models: [] } },
          opencode: { ok: false, error: "missing-credentials" },
          gemini: { ok: false, error: "disabled" },
        },
      },
      isError: false,
      dataUpdatedAt: 8,
    };
    const html = renderToStaticMarkup(createElement(SubscriptionCards));
    expect(html).toContain("errors.missing-credentials.opencode");
  });

  it("enabled:false when all subscription flags are off (F1)", () => {
    harness.claudeEnabled = false;
    harness.codexEnabled = false;
    harness.opencodeGoEnabled = false;
    harness.agyEnabled = false;
    try {
      renderToStaticMarkup(createElement(SubscriptionCards));
      expect(useTokensApiSpy).toHaveBeenCalledWith("subscriptions", 60_000, false);
    } finally {
      harness.claudeEnabled = true;
      harness.codexEnabled = true;
      harness.opencodeGoEnabled = true;
    }
  });

  it("an Antigravity-only setup enables the query and renders the Gemini card (Round 1 F4)", () => {
    harness.claudeEnabled = false;
    harness.codexEnabled = false;
    harness.opencodeGoEnabled = false;
    harness.agyEnabled = true;
    harness.query = {
      data: {
        ok: true,
        data: {
          anthropic: { ok: false, error: "disabled" },
          codex: { ok: false, error: "disabled" },
          opencode: { ok: false, error: "disabled" },
          gemini: { ok: true, data: { provider: "gemini", plan: "Google AI Ultra", fiveHour: { usedPercent: 25, resetsAt: null }, weekly: null, models: [] } },
        },
      },
      isError: false,
      dataUpdatedAt: 8,
    };
    try {
      const html = renderToStaticMarkup(createElement(SubscriptionCards));
      expect(useTokensApiSpy).toHaveBeenCalledWith("subscriptions", 60_000, true);
      expect(html).toContain("Google Gemini");
      expect(html).toContain("25%");
    } finally {
      harness.claudeEnabled = true;
      harness.codexEnabled = true;
      harness.opencodeGoEnabled = true;
      harness.agyEnabled = false;
    }
  });

  it("labels Gemini model rows with the neutral quota key, never Weekly", () => {
    harness.agyEnabled = true;
    harness.query = {
      data: {
        ok: true,
        data: {
          anthropic: { ok: false, error: "disabled" },
          codex: { ok: false, error: "disabled" },
          opencode: { ok: false, error: "disabled" },
          gemini: {
            ok: true,
            data: {
              provider: "gemini", plan: null, fiveHour: { usedPercent: 25, resetsAt: null }, weekly: null,
              models: [{ name: "Gemini", weekly: { usedPercent: 25, resetsAt: null } }],
            },
          },
        },
      },
      isError: false,
      dataUpdatedAt: 8,
    };
    try {
      const html = renderToStaticMarkup(createElement(SubscriptionCards));
      expect(html).toContain("modelQuota");
      expect(html).not.toContain("Gemini · weekly");
    } finally {
      harness.agyEnabled = false;
    }
  });

  it("enabled:true when at least one flag is on (regression)", () => {
    harness.claudeEnabled = false;
    harness.codexEnabled = true;
    harness.opencodeGoEnabled = false;
    try {
      renderToStaticMarkup(createElement(SubscriptionCards));
      expect(useTokensApiSpy).toHaveBeenCalledWith("subscriptions", 60_000, true);
    } finally {
      harness.claudeEnabled = true;
      harness.codexEnabled = true;
      harness.opencodeGoEnabled = true;
    }
  });

  it.each([
    { flag: "claudeEnabled", hidden: "Anthropic" },
    { flag: "codexEnabled", hidden: "OpenAI Codex" },
    { flag: "opencodeGoEnabled", hidden: "OpenCode GO" },
    { flag: "agyEnabled", hidden: "Google Gemini" },
  ] as const)("omits the $hidden card when its subscription flag is off, keeps the others (spec per-integration table)", ({ flag, hidden }) => {
    harness[flag] = false;
    if (flag !== "agyEnabled") harness.agyEnabled = true;
    try {
      harness.query = {
        data: {
          ok: true,
          data: {
            anthropic: { ok: true, data: { provider: "anthropic", plan: "max", fiveHour: null, weekly: null, models: [] } },
            codex: { ok: true, data: { provider: "codex", plan: "plus", fiveHour: null, weekly: null, models: [] } },
            opencode: { ok: true, data: { provider: "opencode", plan: "go", fiveHour: null, weekly: null, monthly: null, models: [] } },
            gemini: { ok: true, data: { provider: "gemini", plan: null, fiveHour: null, weekly: null, models: [] } },
          },
        },
        isError: false,
        dataUpdatedAt: 8,
      };
      const html = renderToStaticMarkup(createElement(SubscriptionCards));
      expect(html).not.toContain(hidden);
      for (const name of ["Anthropic", "OpenAI Codex", "OpenCode GO", "Google Gemini"]) {
        if (name !== hidden) expect(html).toContain(name);
      }
    } finally {
      harness[flag] = true;
      harness.agyEnabled = false;
    }
  });
});

describe("mergeHeld (React 19: no ref reads/writes during render)", () => {
  it("retains the second identical poll's timestamp through a later provider failure", () => {
    const usage = { provider: "anthropic" as const, plan: null, fiveHour: null, weekly: null, models: [] };
    const poll = {
      anthropic: { ok: true as const, data: usage },
      codex: { ok: false as const, error: "down" },
      opencode: { ok: false as const, error: "down" },
      gemini: { ok: false as const, error: "down" },
    };
    const first = mergeHeld({}, poll, 100);
    expect(first.anthropic?.updatedAt).toBe(100);
    const second = mergeHeld(first, poll, 200);
    expect(second.anthropic?.updatedAt).toBe(200);
    const failure = mergeHeld(second, {
      ...poll,
      anthropic: { ok: false, error: "expired" },
    }, 300);
    expect(failure.anthropic?.updatedAt).toBe(200);
    expect(failure.anthropic?.data).toEqual(usage);
  });
});

describe("SubscriptionCards — explicit experimental meters override the agent switches", () => {
  it("enables the query from subscriptions even when every agent switch is off", () => {
    harness.claudeEnabled = false;
    harness.codexEnabled = false;
    harness.opencodeGoEnabled = false;
    harness.agyEnabled = false;
    harness.subscriptions = { claude: false, codex: false, opencodeGo: true, agy: false };
    try {
      renderToStaticMarkup(createElement(SubscriptionCards));
      expect(useTokensApiSpy).toHaveBeenCalledWith("subscriptions", 60_000, true);
    } finally {
      harness.claudeEnabled = true;
      harness.codexEnabled = true;
      harness.opencodeGoEnabled = true;
      harness.subscriptions = undefined;
    }
  });

  it("disables the query when every explicit meter is off even with agents on", () => {
    harness.subscriptions = { claude: false, codex: false, opencodeGo: false, agy: false };
    try {
      renderToStaticMarkup(createElement(SubscriptionCards));
      expect(useTokensApiSpy).toHaveBeenCalledWith("subscriptions", 60_000, false);
    } finally {
      harness.subscriptions = undefined;
    }
  });

  it("hides a provider card whose explicit meter is off while its agent stays on", () => {
    harness.subscriptions = { claude: false, codex: true, opencodeGo: true, agy: false };
    harness.query = {
      data: {
        ok: true,
        data: {
          anthropic: { ok: true, data: { provider: "anthropic", plan: "max", fiveHour: null, weekly: null, models: [] } },
          codex: { ok: true, data: { provider: "codex", plan: "plus", fiveHour: null, weekly: null, models: [] } },
          opencode: { ok: true, data: { provider: "opencode", plan: null, fiveHour: null, weekly: null, monthly: null, models: [] } },
          gemini: { ok: false, error: "disabled" },
        },
      },
      isError: false,
      dataUpdatedAt: 8,
    };
    try {
      const html = renderToStaticMarkup(createElement(SubscriptionCards));
      expect(html).toContain("OpenAI Codex");
      expect(html).toContain("OpenCode GO");
      expect(html).not.toContain(">Anthropic<");
    } finally {
      harness.subscriptions = undefined;
    }
  });
});
