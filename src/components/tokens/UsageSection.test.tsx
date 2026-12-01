import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { NativeUsageSnapshot } from "@/server/collectors/tokens-usage";
import en from "../../../messages/en-US.json";
import pt from "../../../messages/pt-BR.json";

const harness = vi.hoisted(() => ({
  query: { data: undefined as unknown, isError: false, dataUpdatedAt: 0 },
  paths: [] as string[],
  intervals: [] as unknown[],
}));

vi.mock("next-intl", () => {
  const translate = (key: string) => (key === "state.indexing" ? "collecting" : key);
  translate.has = () => true;
  return { useTranslations: () => translate, useLocale: () => "en-US" };
});
vi.mock("@/lib/useTokensApi", () => ({
  useTokensApi: (_path: string, interval: unknown) => {
    harness.paths.push(_path);
    harness.intervals.push(interval);
    return harness.query;
  },
}));

import { initialRangeSelection, nextRangeSelection } from "@/lib/usage-display";
import { requestPath, UsageSection, usagePath } from "./UsageSection";

function snapshot(over: Partial<NativeUsageSnapshot> = {}): NativeUsageSnapshot {
  return {
    period: 7,
    startDay: "2026-11-12",
    endDay: "2026-11-18",
    totalInput: 130,
    totalOutput: 38,
    totalTokens: 168,
    totalCacheRead: 11,
    totalCacheWrite: 5,
    totalReasoning: 7,
    totalCost: null,
    costCurrency: null,
    costCoverage: { measured: 0, total: 2, unknownUnit: 0 },
    daily: [{ date: "2026-11-18", input: 130, output: 38, tokens: 168 }],
    byModel: [{ name: "__unknown__", allInput: 10, allOutput: 5, tokens: 15, cost: null, currency: null, items: 1 }],
    byAgent: [
      { name: "Claude Code", allInput: 10, allOutput: 5, tokens: 15, cost: null, currency: null, items: 1 },
      { name: "OpenCode", allInput: 120, allOutput: 33, tokens: 153, cost: null, currency: null, items: 1 },
    ],
    byProject: [
      { name: "alpha", allInput: 120, allOutput: 33, tokens: 153, cost: null, currency: null, items: 1 },
      { name: "__none__", allInput: 10, allOutput: 5, tokens: 15, cost: null, currency: null, items: 1 },
    ],
    projectTotals: [
      { name: "alpha", allInput: 120, allOutput: 33, tokens: 153 },
      { name: "__none__", allInput: 10, allOutput: 5, tokens: 15 },
    ],
    projectTotalsSince: "2026-08-31",
    sessions: { lead: 2, child: 0 },
    sources: [
      { source: "claude", state: "available", lastRefresh: 1_794_913_200, progress: null, warnings: [] },
      { source: "codex", state: "empty", lastRefresh: 1_794_913_200, progress: null, warnings: [] },
      { source: "opencode", state: "available", lastRefresh: 1_794_913_200, progress: null, warnings: [] },
    ],
    filters: { agents: ["Claude Code", "OpenCode"], models: ["__unknown__"], projects: ["alpha", "__none__"] },
    mixedProjectionSessions: 0,
    excludedV1Items: 0,
    history: { cutoffDay: "2026-08-20", indexing: false, includesCurrentPartialDay: true },
    warnings: [],
    ...over,
  };
}

function render(): string {
  return renderToStaticMarkup(createElement(UsageSection));
}

describe("UsageSection", () => {
  it("keeps healthy totals visible when one source is unavailable", () => {
    harness.query = {
      data: { ok: true, data: snapshot({ sources: [
        { source: "claude", state: "available", lastRefresh: 1_794_913_200, progress: null, warnings: [] },
        { source: "codex", state: "unavailable", lastRefresh: 1_794_000_000, progress: null, warnings: ["read-failed"] },
        { source: "opencode", state: "indexing", lastRefresh: null, progress: { filesDone: 4, filesTotal: 9 }, warnings: [] },
      ] }) },
      isError: false,
      dataUpdatedAt: 9,
    };
    const html = render();
    expect(html).toContain("168");
    expect(html).toContain("state.unavailable");
    expect(html).toContain("collecting");
    expect(html).toContain("warning.read-failed");
    expect(html).not.toContain("indexing");
    expect(html).not.toContain("4/9");
  });

  it("renders the agy coverage chip alongside the other harnesses", () => {
    harness.query = {
      data: { ok: true, data: snapshot({ sources: [
        { source: "claude", state: "available", lastRefresh: 1_794_913_200, progress: null, warnings: [] },
        { source: "codex", state: "empty", lastRefresh: 1_794_913_200, progress: null, warnings: [] },
        { source: "opencode", state: "available", lastRefresh: 1_794_913_200, progress: null, warnings: [] },
        { source: "agy", state: "available", lastRefresh: 1_794_913_200, progress: null, warnings: [] },
      ] }) },
      isError: false,
      dataUpdatedAt: 10,
    };
    const html = render();
    expect(html).toContain("source.agy");
    expect(html).toContain("sources");
  });

  it("distinguishes all-unavailable from a healthy empty period", () => {
    harness.query = {
      data: { ok: true, data: snapshot({
        totalInput: 0, totalOutput: 0, totalTokens: 0, totalCacheRead: null, totalCacheWrite: null, totalReasoning: null,
        daily: [], byModel: [], byAgent: [], sessions: { lead: 0, child: 0 },
        costCoverage: { measured: 0, total: 0, unknownUnit: 0 },
        sources: [
          { source: "claude", state: "unavailable", lastRefresh: null, progress: null, warnings: [] },
          { source: "codex", state: "incompatible", lastRefresh: null, progress: null, warnings: [] },
          { source: "opencode", state: "unavailable", lastRefresh: null, progress: null, warnings: [] },
        ],
      }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const unavailableHtml = render();
    expect(unavailableHtml).toContain("allUnavailable");
    expect(unavailableHtml).not.toContain("dailyBurn");

    harness.query = { data: { ok: true, data: snapshot() }, isError: false, dataUpdatedAt: 0 };
    const healthyHtml = render();
    expect(healthyHtml).toContain("dailyBurn");
    expect(healthyHtml).toContain("historyNote");

    harness.query = {
      data: { ok: true, data: snapshot({
        totalInput: 0, totalOutput: 0, totalTokens: 0, totalCacheRead: null, totalCacheWrite: null, totalReasoning: null,
        daily: [], byModel: [], byAgent: [],
        costCoverage: { measured: 0, total: 0, unknownUnit: 0 },
        sources: [
          { source: "claude", state: "disabled", lastRefresh: null, progress: null, warnings: [] },
          { source: "codex", state: "disabled", lastRefresh: null, progress: null, warnings: [] },
          { source: "opencode", state: "disabled", lastRefresh: null, progress: null, warnings: [] },
        ],
      }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const allDisabled = render();
    expect(allDisabled).not.toContain("allUnavailable");
    expect(allDisabled).toContain("allDisabled");
    expect(allDisabled).toContain("state.disabled");
  });

  it("keeps every state pill but drops the indexing/progress line", () => {
    harness.query = {
      data: { ok: true, data: snapshot({
        sources: [
          { source: "claude", state: "disabled", lastRefresh: null, progress: null, warnings: [] },
          { source: "codex", state: "indexing", lastRefresh: null, progress: { filesDone: 1, filesTotal: 3 }, warnings: [] },
          { source: "opencode", state: "incompatible", lastRefresh: null, progress: null, warnings: ["executable-mismatch"] },
        ],
      }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const html = render();
    expect(html).toContain("state.disabled");
    expect(html).toContain("collecting");
    expect(html).toContain("state.incompatible");
    expect(html).not.toContain("indexing");
    expect(html).not.toContain("1/3");
  });

  it("polls at one steady 60s interval in every state", () => {
    harness.intervals.length = 0;
    for (const state of ["available", "indexing", "unavailable", "disabled"] as const) {
      harness.query = {
        data: { ok: true, data: snapshot({ sources: [
          { source: "claude", state, lastRefresh: null, progress: null, warnings: [] },
        ] }) },
        isError: false,
        dataUpdatedAt: 0,
      };
      render();
    }
    expect(harness.intervals).toEqual([60_000, 60_000, 60_000, 60_000]);
  });

  it("warns when a source's last refresh is older than five minutes", () => {
    harness.query = {
      data: { ok: true, data: snapshot({ sources: [
        { source: "claude", state: "available", lastRefresh: 1_700_000_000, progress: null, warnings: [] },
      ] }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    expect(render()).toContain("staleCollection");

    harness.query = {
      data: { ok: true, data: snapshot({ sources: [
        { source: "claude", state: "available", lastRefresh: Math.floor(Date.now() / 1000), progress: null, warnings: [] },
      ] }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    expect(render()).not.toContain("staleCollection");
  });

  it("marks alias-only model names as unresolved while keeping the raw filter value", () => {
    harness.query = {
      data: { ok: true, data: snapshot({
        byModel: [
          { name: "opencode-go/jaxflow-builder-default", allInput: 10, allOutput: 5, tokens: 15, cost: null, currency: null, items: 1 },
        ],
        filters: { agents: ["OpenCode"], models: ["opencode-go/jaxflow-builder-default"], projects: [] },
      }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const html = render();
    expect(html).toContain("opencode-go/jaxflow-builder-default unresolvedSuffix");
    expect(html).toContain('value="opencode-go/jaxflow-builder-default"');
  });

  it("never renders an unknown cost as zero spend", () => {
    harness.query = { data: { ok: true, data: snapshot() }, isError: false, dataUpdatedAt: 0 };
    const html = render();
    expect(html).toContain("—");
    expect(html).toContain("costUnavailable");
    expect(html).not.toContain("$0.00");
  });

  it("shows the error warning with the last successful timestamp", () => {
    harness.query = { data: { ok: true, data: snapshot() }, isError: true, dataUpdatedAt: 1_794_913_200_000 };
    expect(render()).toContain("unavailable");
  });

  it("builds one scoped query key from every filter", () => {
    expect(usagePath("7d", "", "")).toBe("usage?range=7d");
    expect(usagePath("30d", "Claude Code", "")).toBe("usage?range=30d&agent=Claude+Code");
    expect(usagePath("90d", "", "__unknown__")).toBe("usage?range=90d&model=__unknown__");
    expect(usagePath("7d", "", "", "alpha")).toBe("usage?range=7d&project=alpha");
    expect(usagePath("30d", "Claude Code", "", "")).toBe("usage?range=30d&agent=Claude+Code");
  });

  it("renders the project panel and select with a translated sentinel", () => {
    harness.query = { data: { ok: true, data: snapshot() }, isError: false, dataUpdatedAt: 0 };
    const html = render();
    expect(html).toContain("byProject");
    expect(html).toContain("allProjects");
    expect(html).toContain("alpha");
    expect(html).toContain("noProject");
    expect(html).not.toContain(">__none__<");
    expect(html).toContain('value="__none__"');
    expect(html).toContain('<option value="alpha">alpha</option>');
    expect(html).toContain('<option value="__none__">noProject</option>');
  });

  it("renders the empty text when byProject has no slices", () => {
    harness.query = { data: { ok: true, data: snapshot({ byProject: [] }) }, isError: false, dataUpdatedAt: 0 };
    expect(render()).toContain("empty");
  });

  it("has every new project key in both locales", () => {
    for (const messages of [en, pt]) {
      for (const key of ["byProject", "project", "allProjects", "noProject"] as const) {
        expect(messages.tokens.usage[key]).toBeTruthy();
      }
    }
  });

  it("keeps retained rows and comparisons visible when every source is unavailable", () => {
    harness.query = {
      data: { ok: true, data: snapshot({
        sources: [
          { source: "claude", state: "unavailable", lastRefresh: 1_794_000_000, progress: null, warnings: ["read-failed"] },
          { source: "codex", state: "incompatible", lastRefresh: null, progress: null, warnings: [] },
          { source: "opencode", state: "disabled", lastRefresh: null, progress: null, warnings: [] },
        ],
      }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const html = render();
    expect(html).toContain("allUnavailable");
    expect(html).toContain("retainedData");
    expect(html).toContain("dailyBurn");
    expect(html).toContain("byModel");
  });

  it("localizes the period buttons while keeping 7d/30d/90d internal keys", () => {
    harness.query = { data: { ok: true, data: snapshot() }, isError: false, dataUpdatedAt: 0 };
    const html = render();
    expect(html).toContain("period.7d");
    expect(html).toContain("period.30d");
    expect(html).toContain("period.90d");
    expect(usagePath("7d", "", "")).toContain("range=7d");
  });

  it("labels source-reported cost with an unverified unit instead of a currency subtotal", () => {
    harness.query = {
      data: { ok: true, data: snapshot({ costCoverage: { measured: 0, total: 2, unknownUnit: 2 } }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const html = render();
    expect(html).toContain("unknownUnitCost");
    expect(html).not.toContain("$0.00");
  });

  it("renders only whitelisted fields and never a sentinel payload", () => {
    const raw = { ...snapshot(), rawTranscript: "SENTINEL_SECRET_TEXT" } as NativeUsageSnapshot;
    harness.query = { data: { ok: true, data: raw }, isError: false, dataUpdatedAt: 0 };
    const html = render();
    expect(html).not.toContain("SENTINEL_SECRET_TEXT");
    expect(html).toContain("Claude Code");
  });

  it("explains UTC partial days, the retained window and mixed projections", () => {
    harness.query = {
      data: { ok: true, data: snapshot({ mixedProjectionSessions: 2, costCoverage: { measured: 1, total: 2, unknownUnit: 0 } }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const html = render();
    expect(html).toContain("utcNote");
    expect(html).toContain("mixedProjection");
    expect(html).toContain("cacheNote");
  });

  it("adds the custom dates to the query path without a range preset", () => {
    expect(usagePath("7d", "", "", "", "2026-11-01", "2026-11-10")).toBe("usage?from=2026-11-01&to=2026-11-10");
    expect(usagePath("7d", "Claude Code", "", "", "2026-11-01", "2026-11-10"))
      .toBe("usage?from=2026-11-01&to=2026-11-10&agent=Claude+Code");
    expect(usagePath("30d", "", "", "", "2026-11-01", "")).toBe("usage?range=30d");
  });

  it("derives the request path from the applied range selection", () => {
    const today = "2026-11-18";
    const start = nextRangeSelection(initialRangeSelection, { type: "setFrom", value: "2026-11-01" }, today);
    const pair = nextRangeSelection(start, { type: "setTo", value: "2026-11-10" }, today);
    expect(requestPath(pair.applied, "", "", "")).toBe("usage?from=2026-11-01&to=2026-11-10");

    const cleared = nextRangeSelection(pair, { type: "setTo", value: "" }, today);
    expect(requestPath(cleared.applied, "", "", "")).toBe("usage?from=2026-11-01&to=2026-11-10");

    const preset = nextRangeSelection(cleared, { type: "pickPreset", preset: "30d" }, today);
    expect(requestPath(preset.applied, "", "", "")).toBe("usage?range=30d");
  });

  it("requests the default preset on the first render", () => {
    harness.query = { data: { ok: true, data: snapshot() }, isError: false, dataUpdatedAt: 0 };
    harness.paths.length = 0;
    expect(() => render()).not.toThrow();
    expect(harness.paths.at(-1)).toBe("usage?range=7d");
  });

  it("renders two empty date inputs bounded to today", () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(Date.parse("2026-11-18T12:00:00Z"));
    try {
      harness.query = { data: { ok: true, data: snapshot() }, isError: false, dataUpdatedAt: 0 };
      const html = render();
      expect(html.match(/type="date"/g)).toHaveLength(2);
      expect(html.match(/max="2026-11-18"/g)).toHaveLength(2);
      expect(html).toContain("dateFrom");
      expect(html).toContain("dateTo");
      expect(html).not.toContain('value="2026');
    } finally {
      vi.useRealTimers();
    }
  });

  it("highlights only the active preset", () => {
    harness.query = { data: { ok: true, data: snapshot() }, isError: false, dataUpdatedAt: 0 };
    const html = render();
    expect(html.match(/bg-brand text-on-brand/g)).toHaveLength(1);
  });

  function dailySeries(count: number): NativeUsageSnapshot["daily"] {
    const end = Date.parse("2026-11-18T00:00:00Z");
    return Array.from({ length: count }, (_, i) => {
      const date = new Date(end - (count - 1 - i) * 86400_000).toISOString().slice(0, 10);
      return { date, input: 1, output: 0, tokens: 1 };
    });
  }

  function renderChart(count: number): string {
    harness.query = {
      data: {
        ok: true,
        data: snapshot({ daily: dailySeries(count), totalInput: count, totalOutput: 0, totalTokens: count }),
      },
      isError: false,
      dataUpdatedAt: 0,
    };
    return render();
  }

  it("keeps a 200-day chart to two edge labels with no gaps", () => {
    const html = renderChart(200);
    expect(html).toContain("gap-0");
    expect(html).not.toContain("gap-[3px]");
    expect(html.match(/data-axis=/g)).toHaveLength(2);
    expect(html).toContain('data-axis="label"');
    expect(html).toMatch(/\d{2}\/\d{2}\/\d{2}</);
    expect(html.match(/>\d{2}\/\d{2}</g)).toBeNull();

    const axisRow = html.slice(html.indexOf("justify-between whitespace-nowrap"));
    expect(axisRow).toContain("05/03/26");
    expect(axisRow).toContain("11/18/26");
    expect(axisRow.indexOf("05/03/26")).toBeLessThan(axisRow.indexOf("11/18/26"));
  });

  it("thins the 90-day chart to gap-px with the same per-bar labels", () => {
    const html = renderChart(90);
    expect(html).toContain("gap-px");
    expect(html).not.toContain("data-axis");
    expect(html.match(/\d{2}\/\d{2}</g)).toHaveLength(8);
    expect(html).not.toMatch(/\d{2}\/\d{2}\/\d{2}</);
  });

  it("keeps the 30-day chart unchanged", () => {
    const html = renderChart(30);
    expect(html).toContain("gap-[3px]");
    expect(html).not.toContain("data-axis");
    expect(html.match(/\d{2}\/\d{2}</g)).toHaveLength(7);
  });

  it("shows all-time totals per project", () => {
    harness.query = { data: { ok: true, data: snapshot() }, isError: false, dataUpdatedAt: 0 };
    const html = render();
    expect(html).toContain("projectTotals");
    expect(html).toContain("projectTotalsSince");
    expect(html).toContain("projectTotalsNote");
    expect(html).toContain("alpha");
    expect(html).toContain("noProject");
    expect(html).not.toContain(">__none__<");
  });

  it("keeps the totals panel independent from the period", () => {
    harness.query = {
      data: { ok: true, data: snapshot({ byProject: [], totalTokens: 0, daily: [], byModel: [], byAgent: [] }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const html = render();
    expect(html).toContain("projectTotals");
    expect(html).toContain("alpha");
    expect(html).toContain("empty");
  });

  it("hides the totals panel when nothing is stored", () => {
    harness.query = {
      data: { ok: true, data: snapshot({ projectTotals: [], projectTotalsSince: null }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const html = render();
    expect(html).not.toContain("projectTotals");
  });

  it("renders the totals title without a since date", () => {
    harness.query = {
      data: { ok: true, data: snapshot({ projectTotalsSince: null }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const html = render();
    expect(html).toContain("projectTotals");
    expect(html).not.toContain("projectTotalsSince");
  });

  it("keeps the totals panel visible when no source reports", () => {
    for (const state of ["unavailable", "disabled"] as const) {
      harness.query = {
        data: { ok: true, data: snapshot({
          totalInput: 0, totalOutput: 0, totalTokens: 0, totalCacheRead: null, totalCacheWrite: null, totalReasoning: null,
          daily: [], byModel: [], byAgent: [], byProject: [],
          costCoverage: { measured: 0, total: 0, unknownUnit: 0 },
          sources: [{ source: "claude", state, lastRefresh: null, progress: null, warnings: [] }],
        }) },
        isError: false,
        dataUpdatedAt: 0,
      };
      const html = render();
      expect(html).toContain("projectTotals");
      expect(html).toContain("alpha");
      expect(html).not.toContain("dailyBurn");
    }
  });

  it("renders no cost column on the totals panel", () => {
    harness.query = {
      data: { ok: true, data: snapshot({ byModel: [], byAgent: [], byProject: [] }) },
      isError: false,
      dataUpdatedAt: 0,
    };
    const html = render();
    expect(html).toContain("projectTotals");
    expect(html).not.toContain("costUnavailable");
    expect(html).not.toContain("partialCost");
  });

  it("checks the reworded retention note and the new locale keys", () => {
    expect(en.tokens.usage.historyNote).toContain("{cutoff}");
    expect(pt.tokens.usage.historyNote).toContain("{cutoff}");
    expect(en.tokens.usage.historyNote).not.toContain("91");
    expect(pt.tokens.usage.historyNote).not.toContain("91");
    for (const messages of [en, pt]) {
      for (const key of ["dateFrom", "dateTo", "projectTotals", "projectTotalsSince", "projectTotalsNote"] as const) {
        expect(messages.tokens.usage[key]).toBeTruthy();
      }
    }
  });
});
