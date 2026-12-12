import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("use-intl", () => ({ useTranslations: () => (key: string) => key }));
vi.mock("react-router", () => ({
  Link: ({ to, state, children, ...rest }: { to: string; state?: unknown; children?: React.ReactNode } & Record<string, unknown>) =>
    createElement("a", { href: to, ...(state !== undefined ? { "data-router-state": JSON.stringify(state) } : {}), ...rest }, children),
}));
vi.mock("@/components/RelativeTime", () => ({ RelativeTime: ({ epochMs }: { epochMs: number }) => `RT(${epochMs})` }));

import { installTestDom, type MountedHarness } from "@/spa/testDom";
import { outputUrl } from "@/lib/outputUrl";
import { ExecutionRows, executionRunHref, formatExecutionDuration } from "./ExecutionRows";
import type { ExecutionRow } from "@/lib/executions";
import type { InspectionRow } from "@/types/workflow";

const RUN = "0123456789ab";

function row(overrides: Partial<ExecutionRow> = {}): ExecutionRow {
  return {
    destination: "jax-os", runId: RUN, latestEventId: 2, startEventId: 1, finishEventId: 2,
    role: "builder", kind: "build", runtime: "codex", model: "gpt-5.6", caller: "claude",
    profile: "Default", phase: "M3a", target: "feat/x", firstDispatchedAt: "2026-11-18T10:00:00.000Z",
    attemptStartedAt: "2026-11-18T10:00:00.000Z", finishedAt: "2026-11-18T10:05:00.000Z",
    outcome: "success", terminal: true, contractStatus: "ok", durationMs: 300_000, warnings: [],
    ...overrides,
  };
}

function inspection(overrides: Partial<InspectionRow> = {}): InspectionRow {
  return {
    destination: "jax-os", runId: RUN, branch: "feat/x", branchSource: "manifest",
    report: { rel: `jax-os/.local/reports/${RUN}.md` }, tests: { rel: `jax-os/.local/reports/${RUN}.tests.txt` },
    observation: { status: "not-checked" }, refreshNeeded: false,
    current: { outcome: "success", terminal: true, finishEventId: 2, finishedAt: "2026-11-18T10:05:00.000Z", contractStatus: "ok", durationMs: 300_000, warnings: [] },
    warnings: [], ...overrides,
  };
}

function render(
  rows: ExecutionRow[],
  inspections: Record<string, InspectionRow | undefined> = {},
  initialExpanded: string | null = null,
  returnTo?: string,
) {
  return renderToStaticMarkup(createElement(ExecutionRows, { rows, inspections, initialExpanded, returnTo }));
}

describe("ExecutionRows", () => {
  it("renders destination, kind, run, outcome, executor and dispatch facts", () => {
    const html = render([row()]);
    expect(html).toContain("jax-os");
    expect(html).toContain(RUN);
    expect(html).toContain("kind.build");
    expect(html).toContain("outcome.success");
    expect(html).toContain("executor.label");
    expect(html).toContain("codex");
    expect(html).toContain("gpt-5.6");
    expect(html).toContain(`RT(${Date.parse("2026-11-18T10:00:00.000Z")})`);
    expect(html).toContain("5m 0s");
  });

  it("shows a worker observation only for an open, current attempt", () => {
    const open = row({ outcome: "open", terminal: false, finishEventId: null, finishedAt: null, contractStatus: null, durationMs: null });
    const observed = render([open], {
      [`jax-os/${RUN}`]: inspection({
        branch: null, branchSource: null, report: null, tests: null,
        observation: { status: "observed", pid: 100 },
        current: { outcome: "open", terminal: false, finishEventId: null, finishedAt: null, contractStatus: null, durationMs: null, warnings: [] },
      }),
    });
    expect(observed).toContain("worker.observed");

    const refresh = render([open], {
      [`jax-os/${RUN}`]: inspection({ observation: { status: "observed" }, refreshNeeded: true }),
    });
    expect(refresh).toContain("worker.refresh");
    expect(refresh).not.toContain("worker.observed");

    const terminal = render([row()], { [`jax-os/${RUN}`]: inspection({ observation: { status: "observed" } }) });
    expect(terminal).not.toContain("worker.observed");
  });

  it("overlays a terminal recorded after the durable page read", () => {
    const open = row({ outcome: "open", terminal: false, contractStatus: null, durationMs: null, finishedAt: null });
    const html = render([open], {
      [`jax-os/${RUN}`]: inspection({
        current: { outcome: "failure", terminal: true, finishEventId: 9, finishedAt: "2026-11-18T10:06:00.000Z", contractStatus: "ok", durationMs: 360_000, warnings: [] },
      }),
    });
    expect(html).toContain("outcome.failure");
    expect(html).toContain("6m 0s");
  });

  it("keeps a durable warning when inspection returns an empty warning list", () => {
    const html = render([row({ warnings: ["contract-invalid"] })], {
      [`jax-os/${RUN}`]: inspection({ warnings: [] }),
    }, `jax-os/${RUN}`);
    expect(html).toContain("contract-invalid");
  });

  it("combines same-attempt row, current and inspection warnings", () => {
    const open = row({
      outcome: "open", terminal: false, finishEventId: null, finishedAt: null,
      contractStatus: null, durationMs: null, warnings: ["orphan"],
    });
    const html = render([open], {
      [`jax-os/${RUN}`]: inspection({
        warnings: ["report-missing"],
        current: {
          outcome: "failure", terminal: true, finishEventId: 9, finishedAt: "2026-11-18T10:06:00.000Z",
          contractStatus: "invalid", durationMs: 360_000, warnings: ["contract-invalid"],
        },
      }),
    }, `jax-os/${RUN}`);
    expect(html).toContain("orphan");
    expect(html).toContain("contract-invalid");
    expect(html).toContain("report-missing");
  });

  it("keeps the frozen attempt's facts and warnings while a newer attempt asks for refresh", () => {
    const html = render([row({ warnings: ["period-unknown"] })], {
      [`jax-os/${RUN}`]: inspection({
        refreshNeeded: true,
        current: {
          outcome: "failure", terminal: true, finishEventId: 99, finishedAt: "2026-11-18T11:06:00.000Z",
          contractStatus: "ok", durationMs: 60_000, warnings: ["finish-conflict"],
        },
      }),
    }, `jax-os/${RUN}`);
    expect(html).toContain("worker.refresh");
    expect(html).toContain("outcome.success");
    expect(html).toContain("5m 0s");
    expect(html).not.toContain("outcome.failure");
    expect(html).toContain("period-unknown");
    expect(html).not.toContain("finish-conflict");
  });

  it("expands details with recorded context and retained links", () => {
    const html = render([row()], { [`jax-os/${RUN}`]: inspection() }, `jax-os/${RUN}`);
    expect(html).toContain("phase");
    expect(html).toContain("M3a");
    expect(html).toContain("target");
    expect(html).toContain("feat/x");
    expect(html).toContain("caller");
    expect(html).toContain("branch");
    expect(html).toContain("report");
    expect(html).toContain("tests");
    expect(html).toContain(encodeURIComponent(`jax-os/.local/reports/${RUN}.md`).replace(/%2F/g, "%2F").slice(0, 10));
    expect(html).toContain("[overflow-wrap:anywhere]");
  });

  it("labels a skipped artifact inspection instead of unavailable artifacts", () => {
    const html = render([row()], {
      [`jax-os/${RUN}`]: inspection({ report: null, tests: null, warnings: [], artifactsChecked: false }),
    }, `jax-os/${RUN}`);
    expect(html).toContain("worker.notChecked");
    expect(html).toContain("report");
    expect(html).toContain("tests");
    expect(html).not.toContain("reportUnavailable");
    expect(html).not.toContain("testsUnavailable");
    expect(html).not.toContain("root-unavailable");
  });

  it("marks unavailable artifacts instead of linking a guessed path", () => {
    const html = render([row()], { [`jax-os/${RUN}`]: inspection({ report: null, tests: null, warnings: ["report-missing", "tests-missing"] }) }, `jax-os/${RUN}`);
    expect(html).toContain("reportUnavailable");
    expect(html).toContain("testsUnavailable");
    expect(html).toContain("report-missing");
  });

  it("labels unknown outcomes and unknown durations honestly", () => {
    const html = render([row({ outcome: "unknown", durationMs: null })], { [`jax-os/${RUN}`]: inspection({ current: null }) });
    expect(html).toContain("outcome.unknown");
    expect(html).toContain("durationUnknown");
  });

  it("shows View diff link on expanded build and diff rows linking to the pinned run with default from=/executions", () => {
    const buildHtml = render([row({ kind: "build" })], { [`jax-os/${RUN}`]: inspection() }, `jax-os/${RUN}`);
    expect(buildHtml).toContain("viewDiff");
    expect(buildHtml).toContain(`href="/executions/diff?project=jax-os&amp;run=${RUN}"`);
    expect(buildHtml).toContain('data-router-state="{&quot;from&quot;:&quot;/executions&quot;}"');

    const diffHtml = render([row({ kind: "diff", role: "reviewer" })], { [`jax-os/${RUN}`]: inspection() }, `jax-os/${RUN}`);
    expect(diffHtml).toContain("viewDiff");
    expect(diffHtml).toContain(`href="/executions/diff?project=jax-os&amp;run=${RUN}"`);
    expect(diffHtml).toContain('data-router-state="{&quot;from&quot;:&quot;/executions&quot;}"');
  });

  it("forwards returnTo into router state.from when provided", () => {
    const filteredReturn = "/executions?project=jax-os&cursor=abc";
    const html = render([row({ kind: "build" })], { [`jax-os/${RUN}`]: inspection() }, `jax-os/${RUN}`, filteredReturn);
    expect(html).toContain('data-router-state="{&quot;from&quot;:&quot;/executions?project=jax-os&amp;cursor=abc&quot;}"');
  });

  it("omits View diff link on expanded spec and plan rows", () => {
    const specHtml = render([row({ kind: "spec", role: "reviewer" })], { [`jax-os/${RUN}`]: inspection() }, `jax-os/${RUN}`);
    expect(specHtml).not.toContain("viewDiff");
    expect(specHtml).not.toContain("/executions/diff");

    const planHtml = render([row({ kind: "plan", role: "reviewer" })], { [`jax-os/${RUN}`]: inspection() }, `jax-os/${RUN}`);
    expect(planHtml).not.toContain("viewDiff");
    expect(planHtml).not.toContain("/executions/diff");
  });
});

function escapedOutputHref(project: string, run: string): string {
  return outputUrl({ project, run }).replaceAll("&", "&amp;");
}

describe("MOA-552 Slice 2 — Output Inspector entry links", () => {
  it("renders View output in the expanded bar for every run kind and outcome", () => {
    for (const kind of ["build", "spec", "plan", "diff"] as const) {
      for (const outcome of ["open", "success"] as const) {
        const open = outcome === "open";
        const html = render(
          [row({
            kind,
            role: kind === "build" ? "builder" : "reviewer",
            outcome,
            terminal: !open,
            finishEventId: open ? null : 2,
            finishedAt: open ? null : "2026-11-18T10:05:00.000Z",
            contractStatus: open ? null : "ok",
            durationMs: open ? null : 300_000,
          })],
          {},
          `jax-os/${RUN}`,
        );
        expect(html).toContain("viewOutput");
        expect(html).toContain(`href="${escapedOutputHref("jax-os", RUN)}"`);
        expect(html).toContain('data-router-state="{&quot;from&quot;:&quot;/executions&quot;}"');
      }
    }
  });

  it("renders the compact Live output link only while the run is open, independent of expansion", () => {
    const open = row({
      outcome: "open", terminal: false, finishEventId: null, finishedAt: null,
      contractStatus: null, durationMs: null,
    });
    const collapsed = render([open]);
    expect(collapsed).toContain("liveOutput");
    expect(collapsed).toContain(`href="${escapedOutputHref("jax-os", RUN)}"`);

    const expanded = render([open], {}, `jax-os/${RUN}`);
    expect(expanded).toContain("liveOutput");

    const terminal = render([row()]);
    expect(terminal).not.toContain("liveOutput");
  });

  it("keeps the compact link outside the details toggle and does not expand the row on click", async () => {
    dom = installTestDom();
    const open = row({
      outcome: "open", terminal: false, finishEventId: null, finishedAt: null,
      contractStatus: null, durationMs: null,
    });
    await dom.mountAsync(createElement(ExecutionRows, { rows: [open], initialExpanded: null }));
    const liveLink = dom.findAll((el) => el.tagName === "A" && el.textContent === "liveOutput")[0];
    expect(liveLink).toBeTruthy();
    expect(liveLink.getAttribute("href")).toBe(outputUrl({ project: "jax-os", run: RUN }));
    expect(liveLink.getAttribute("data-router-state")).toBe(JSON.stringify({ from: "/executions" }));
    expect(liveLink.closest("button")).toBeNull();

    dom.click(liveLink);
    const toggle = dom.findButton("details");
    expect(toggle).not.toBeNull();
    expect(toggle?.getAttribute("aria-expanded")).toBe("false");
    expect(dom.container.textContent).not.toContain("phase");
  });
});

let dom: MountedHarness | null = null;

afterEach(() => {
  dom?.unmount();
  dom = null;
  vi.unstubAllGlobals();
});

describe("execution helpers", () => {
  it("formats durations without negative or invented values", () => {
    expect(formatExecutionDuration(4_000)).toBe("4s");
    expect(formatExecutionDuration(125_000)).toBe("2m 5s");
    expect(formatExecutionDuration(3_750_000)).toBe("1h 2m");
    expect(formatExecutionDuration(null)).toBeNull();
    expect(formatExecutionDuration(-5)).toBeNull();
  });

  it("builds a validated destination/run context URL with period all", () => {
    const href = executionRunHref("jax-os", RUN);
    expect(href).toBe(`/executions?project=jax-os&run=${RUN}&period=all`);
  });
});
