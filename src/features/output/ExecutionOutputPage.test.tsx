import { act, createElement } from "react";
import { MemoryRouter, useLocation, useNavigate } from "react-router";
import { QueryClient, QueryClientProvider, environmentManager } from "@tanstack/react-query";
import { IntlProvider } from "use-intl";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import en from "../../../messages/en-US.json";
import pt from "../../../messages/pt-BR.json";
import { installTestDom, type FakeElement, type MountedHarness } from "@/spa/testDom";
import type { OutputEvent, RunOutputResponse } from "@/types/output";
import { ExecutionOutputPage } from "./ExecutionOutputPage";

const apiMock = vi.hoisted(() => ({
  fetchEnvelope: vi.fn(),
}));

vi.mock("@/lib/api", () => ({
  fetchEnvelope: apiMock.fetchEnvelope,
}));

const RUN = "0123456789ab";
const RUN_B = "bbbbbbbbbbbb";

function baseOutput(overrides: Partial<RunOutputResponse> = {}): RunOutputResponse {
  return {
    project: "jax-os",
    runId: RUN,
    runKind: "build",
    role: "builder",
    runtime: "opencode-builder",
    model: "deepseek-v4.1-flash",
    outcome: "open",
    terminal: false,
    running: true,
    workerObservation: "observed",
    liveCaptureCapped: false,
    startedAt: new Date(Date.now() - 65_000).toISOString(),
    outputState: "present",
    format: "structured",
    coverageHint: "structured",
    fileBytes: 2048,
    readBytes: 2048,
    tailTruncated: false,
    eventsTruncated: false,
    totalEventsParsed: 2,
    jaxflowOmitted: false,
    nonInteractive: true,
    summary: {
      toolCalls: 1,
      toolErrors: 0,
      messages: 1,
      thinking: 0,
      errors: 0,
      steps: 0,
      tokens: {},
    },
    events: [
      {
        id: "oc-aaaa-o100",
        kind: "tool",
        tool: "bash",
        title: "pnpm test",
        status: "completed",
        exitCode: 0,
        input: "pnpm test",
        output: "RUN-TOOL-OUTPUT",
      },
      { id: "oc-bbbb-o200", kind: "message", text: "RUN-MESSAGE-TEXT" },
    ],
    ...overrides,
  };
}

function toolEvent(overrides: Partial<OutputEvent> = {}): OutputEvent {
  return {
    id: "oc-tool-o100",
    kind: "tool",
    tool: "bash",
    title: "TOOL-TITLE",
    status: "completed",
    exitCode: 0,
    input: "pnpm test",
    output: "TOOL-OUTPUT",
    ...overrides,
  };
}

function RouterProbe() {
  const location = useLocation();
  const navigate = useNavigate();
  return (
    <>
      <span data-testid="route-probe">{`${location.pathname}${location.search}`}</span>
      <span data-testid="state-probe">{JSON.stringify(location.state)}</span>
      <button
        type="button"
        data-testid="go-b"
        onClick={() => void navigate(`/executions/output?project=jax-os&run=${RUN_B}`)}
      >
        go-b
      </button>
    </>
  );
}

const flush = async () => {
  if (vi.isFakeTimers()) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    return;
  }
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
};

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

let dom: MountedHarness | null = null;
let qc: QueryClient | null = null;

async function mountPage(
  path: string,
  options: { state?: unknown; locale?: "en-US" | "pt-BR"; queryClient?: QueryClient } = {},
): Promise<MountedHarness> {
  qc = options.queryClient ?? new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const env = installTestDom();
  dom = env;
  const [pathname, search] = path.split("?");
  await env.mountAsync(
    <QueryClientProvider client={qc}>
      <IntlProvider locale={options.locale ?? "en-US"} messages={options.locale === "pt-BR" ? pt : en}>
        <MemoryRouter initialEntries={[{ pathname, search: search ? `?${search}` : "", state: options.state }]}>
          <RouterProbe />
          <ExecutionOutputPage />
        </MemoryRouter>
      </IntlProvider>
    </QueryClientProvider>,
  );
  await flush();
  return env;
}

function resolveOnce(data: RunOutputResponse) {
  apiMock.fetchEnvelope.mockResolvedValueOnce({ ok: true, data });
}

beforeEach(() => {
  apiMock.fetchEnvelope.mockReset();
});

afterEach(async () => {
  qc?.clear();
  qc = null;
  dom?.unmount();
  dom = null;
  await flush();
  vi.unstubAllGlobals();
});

describe("ExecutionOutputPage — URL contract", () => {
  it("preserves a space-padded project verbatim into the API URL and omits View diff", async () => {
    resolveOnce(baseOutput({ project: " my-repo " }));
    const env = await mountPage(`/executions/output?project=+my-repo+&run=${RUN}`);
    expect(apiMock.fetchEnvelope.mock.calls[0][0]).toBe(
      `/api/executions/output?project=+my-repo+&run=${RUN}`,
    );
    expect(env.container.textContent).not.toContain(en.output.viewDiff);
  });

  it("renders View diff for build runs and navigates with state.from equal to the current output URL", async () => {
    resolveOnce(baseOutput({ runKind: "build" }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    const link = env.findAll((el) => el.tagName === "A" && el.textContent.trim() === en.output.viewDiff)[0];
    expect(link).toBeTruthy();
    expect(link.href).toBe(`/executions/diff?project=jax-os&run=${RUN}`);

    env.click(link);
    await flush();
    expect(env.findByTestId("route-probe")?.textContent).toBe(`/executions/diff?project=jax-os&run=${RUN}`);
    expect(JSON.parse(env.findByTestId("state-probe")?.textContent ?? "null")).toEqual({
      from: `/executions/output?project=jax-os&run=${RUN}`,
    });
  });

  it("omits View diff for spec and plan runs", async () => {
    for (const runKind of ["spec", "plan"] as const) {
      apiMock.fetchEnvelope.mockReset();
      resolveOnce(baseOutput({ runKind, role: "reviewer" }));
      const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
      expect(env.container.textContent).not.toContain(en.output.viewDiff);
      env.unmount();
      dom?.unmount();
      dom = null;
    }
  });
});

describe("ExecutionOutputPage — header telemetry", () => {
  it("renders the Live pulse badge while running and the read-only seal", async () => {
    resolveOnce(baseOutput());
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain(en.output.live);
    expect(env.container.textContent).toContain(en.output.readOnlySealed);
    expect(env.container.textContent).toContain("opencode-builder · deepseek-v4.1-flash");
  });

  it("renders a calm warning badge when not running and the worker was not observed", async () => {
    resolveOnce(baseOutput({ running: false, terminal: false, outcome: "open", workerObservation: "no-worker-observed" }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain(en.output.workerNotObserved);
    expect(env.container.textContent).not.toContain(en.output.live);
  });

  it("renders the final outcome badge for a terminal run", async () => {
    resolveOnce(baseOutput({ running: false, terminal: true, outcome: "success", workerObservation: undefined }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain(en.output.outcome.success);
    expect(env.container.textContent).not.toContain(en.output.live);
  });
});

describe("ExecutionOutputPage — polling", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    environmentManager.setIsServer(() => false);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("polls every 3000 ms while running and not capped", async () => {
    apiMock.fetchEnvelope.mockResolvedValue({ ok: true, data: baseOutput() });
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(1);
    await advance(2_900);
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(1);
    await advance(100);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(2);
    void env;
  });

  it("slows to 15000 ms when the live capture is capped", async () => {
    apiMock.fetchEnvelope.mockResolvedValue({
      ok: true,
      data: baseOutput({ liveCaptureCapped: true, fileBytes: 40 << 20 }),
    });
    await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(1);
    await advance(3_000);
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(1);
    await advance(12_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(2);
  });

  it("stops polling on a terminal run", async () => {
    apiMock.fetchEnvelope.mockResolvedValue({
      ok: true,
      data: baseOutput({ running: false, terminal: true, outcome: "success", workerObservation: undefined }),
    });
    await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(1);
    await advance(10_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(1);
  });

  it("cross-run cache isolation never shows run A under run B while B is pending", async () => {
    resolveOnce(baseOutput({ events: [{ id: "a", kind: "message", text: "A-ONLY" }] }));
    let resolveB!: (value: unknown) => void;
    apiMock.fetchEnvelope.mockImplementationOnce(
      () => new Promise((resolve) => { resolveB = resolve; }),
    );
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain("A-ONLY");

    env.click(env.findByTestId("go-b")!);
    await flush();
    expect(env.container.textContent).not.toContain("A-ONLY");
    expect(env.container.textContent).toContain(en.output.loading);
    expect(apiMock.fetchEnvelope.mock.calls.at(-1)?.[0]).toContain(`run=${RUN_B}`);

    resolveB({
      ok: true,
      data: baseOutput({ runId: RUN_B, events: [{ id: "b", kind: "message", text: "B-ONLY" }] }),
    });
    await flush();
    expect(env.container.textContent).toContain("B-ONLY");
  });

  it("completion grace polls at 2000 ms and picks up the terminal row without manual refresh", async () => {
    const running = baseOutput();
    const open = baseOutput({ running: false, terminal: false, outcome: "open", workerObservation: "no-worker-observed" });
    const terminal = baseOutput({ running: false, terminal: true, outcome: "success", workerObservation: undefined });
    apiMock.fetchEnvelope
      .mockResolvedValueOnce({ ok: true, data: running })
      .mockResolvedValueOnce({ ok: true, data: open })
      .mockResolvedValueOnce({ ok: true, data: terminal });

    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(1);
    await advance(3_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(2);

    await advance(2_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(3);
    expect(env.container.textContent).toContain(en.output.outcome.success);
    await advance(10_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(3);
  });

  it("stops after exactly three grace fetches with structural sharing when the run stays open and switches the worker banner once grace stops", async () => {
    const running = baseOutput();
    const open = baseOutput({
      running: false,
      terminal: false,
      outcome: "open",
      workerObservation: "no-worker-observed",
      warnings: ["worker-not-observed"],
    });
    apiMock.fetchEnvelope
      .mockResolvedValueOnce({ ok: true, data: running })
      .mockResolvedValue({ ok: true, data: open });

    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(1);
    await advance(3_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(2);
    expect(env.container.textContent).toContain(en.output.banners.workerCheckingCompletionTitle);
    expect(env.container.textContent).toContain(en.output.banners.workerCheckingCompletionBody);
    expect(env.container.textContent).not.toContain(en.output.banners.workerNotObservedBody);

    await advance(2_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(3);
    expect(env.container.textContent).toContain(en.output.banners.workerCheckingCompletionTitle);
    await advance(2_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(4);
    expect(env.container.textContent).toContain(en.output.banners.workerCheckingCompletionTitle);
    await advance(2_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(5);
    expect(env.container.textContent).toContain(en.output.banners.workerNotObservedTitle);
    expect(env.container.textContent).toContain(en.output.banners.workerNotObservedBody);
    expect(env.container.textContent).not.toContain(en.output.banners.workerCheckingCompletionTitle);

    await advance(10_000);
    await flush();
    expect(apiMock.fetchEnvelope).toHaveBeenCalledTimes(5);
  });

  it("halts on error, preserves the snapshot, and ignores focus/online until Retry", async () => {
    const running = baseOutput();
    apiMock.fetchEnvelope
      .mockResolvedValueOnce({ ok: true, data: running })
      .mockRejectedValueOnce(new Error("output-read-failed"));

    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain("RUN-MESSAGE-TEXT");
    await advance(3_000);
    await flush();
    expect(env.container.textContent).toContain(en.output.errors.refetchErrorTitle);
    expect(env.container.textContent).toContain(en.output.errors["output-read-failed"]);
    expect(env.container.textContent).toContain("RUN-MESSAGE-TEXT");

    const callsBefore = apiMock.fetchEnvelope.mock.calls.length;
    await act(async () => {
      dom?.window.dispatchEvent(new dom.window.Event("focus"));
      dom?.window.dispatchEvent(new dom.window.Event("online"));
    });
    await advance(10_000);
    await flush();
    expect(apiMock.fetchEnvelope.mock.calls.length).toBe(callsBefore);

    apiMock.fetchEnvelope.mockResolvedValueOnce({ ok: true, data: running });
    const retry = env.findButton(en.output.retry);
    expect(retry).not.toBeNull();
    env.click(retry!);
    await flush();
    expect(apiMock.fetchEnvelope.mock.calls.length).toBeGreaterThan(callsBefore);
  });
});

describe("ExecutionOutputPage — live capture and silence", () => {
  it("renders the cap banner and suppresses Silent for Xm even when idle over 120s", async () => {
    resolveOnce(baseOutput({
      liveCaptureCapped: true,
      fileBytes: 40 << 20,
      lastOutputAt: new Date(Date.now() - 200_000).toISOString(),
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain(en.output.banners.liveCaptureCappedTitle);
    expect(env.container.textContent).not.toContain("Silent for");
  });

  it("shows Silent for Xm when running, uncapped, structured, and idle 120s+", async () => {
    resolveOnce(baseOutput({
      lastOutputAt: new Date(Date.now() - 200_000).toISOString(),
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain("Silent for 3m");
  });
});

describe("ExecutionOutputPage — auto-follow", () => {
  it("keeps programmatic scrolling from pausing auto-follow, pauses on user scroll-up, and jumps back to latest", async () => {
    resolveOnce(baseOutput({ events: [{ id: "m1", kind: "message", text: "FIRST" }] }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    const scroll = env.findByTestId("output-scroll") as unknown as FakeElement & {
      scrollTop: number;
      scrollHeight: number;
      clientHeight: number;
    };
    Object.assign(scroll, { scrollHeight: 1000, clientHeight: 400, scrollTop: 600 });

    resolveOnce(baseOutput({
      events: [
        { id: "m1", kind: "message", text: "FIRST" },
        { id: "m2", kind: "message", text: "SECOND" },
      ],
    }));
    env.click(env.findButton(en.output.refresh)!);
    await flush();
    expect(scroll.scrollTop).toBe(scroll.scrollHeight);

    Object.assign(scroll, { scrollHeight: 1000, clientHeight: 400, scrollTop: 400 });
    await act(async () => {
      scroll.dispatchEvent(new dom!.window.Event("scroll", { bubbles: true }));
    });
    const jump = env.findButton(en.output.jumpToLatest);
    expect(jump).not.toBeNull();

    env.click(jump!);
    await flush();
    expect(scroll.scrollTop).toBe(scroll.scrollHeight);
    expect(env.findButton(en.output.jumpToLatest)).toBeNull();
  });

  it("never re-enables auto-follow on scroll-to-bottom after the user explicitly toggled it off", async () => {
    resolveOnce(baseOutput({ events: [{ id: "m1", kind: "message", text: "FIRST" }] }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    const scroll = env.findByTestId("output-scroll") as unknown as FakeElement & {
      scrollTop: number;
      scrollHeight: number;
      clientHeight: number;
    };
    const toggle = env.findButton(en.output.autoFollow)!;
    expect(toggle.getAttribute("aria-pressed")).toBe("true");

    env.click(toggle);
    await flush();
    expect(toggle.getAttribute("aria-pressed")).toBe("false");

    Object.assign(scroll, { scrollHeight: 1000, clientHeight: 400, scrollTop: 580 });
    await act(async () => {
      scroll.dispatchEvent(new dom!.window.Event("scroll", { bubbles: true }));
    });
    expect(toggle.getAttribute("aria-pressed")).toBe("false");

    env.click(env.findButton(en.output.jumpToLatest)!);
    await flush();
    expect(toggle.getAttribute("aria-pressed")).toBe("true");

    env.click(toggle);
    await flush();
    expect(toggle.getAttribute("aria-pressed")).toBe("false");
    env.click(toggle);
    await flush();
    expect(toggle.getAttribute("aria-pressed")).toBe("true");
  });
});

describe("ExecutionOutputPage — timeline and safe Markdown", () => {
  it("collapses completed tool cards and expands them on click", async () => {
    resolveOnce(baseOutput({ events: [toolEvent({ output: "COLLAPSED-OUTPUT" })] }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).not.toContain("COLLAPSED-OUTPUT");

    const header = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("TOOL-TITLE"))[0];
    env.click(header);
    await flush();
    expect(env.container.textContent).toContain("COLLAPSED-OUTPUT");
    expect(env.container.textContent).toContain(en.output.card.output);
  });

  it("auto-expands running and error tool cards and shows exit code with danger styling on failed tools", async () => {
    resolveOnce(baseOutput({
      events: [
        toolEvent({ id: "running", status: "running", output: "RUNNING-OUTPUT", exitCode: undefined }),
        toolEvent({ id: "failed-no-code", status: "error", title: "FAILED-NO-CODE", output: "FAILED-OUTPUT", exitCode: undefined }),
        toolEvent({ id: "failed-exit", status: "error", title: "FAILED-EXIT", output: "EXIT-2-OUTPUT", exitCode: 2 }),
      ],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain("RUNNING-OUTPUT");
    expect(env.container.textContent).toContain("FAILED-OUTPUT");
    expect(env.container.textContent).toContain("EXIT-2-OUTPUT");
    expect(env.container.textContent).toContain(en.output.card.running);
    expect(env.container.textContent).toContain(en.output.card.error);
    const exitBadge = env.findAll((el) => el.tagName === "SPAN" && el.textContent.trim() === "exit 2")[0];
    expect(exitBadge).toBeTruthy();
    expect(exitBadge.className).toContain("border-danger/40");
    expect(exitBadge.className).toContain("bg-danger-soft");
    expect(exitBadge.className).toContain("text-danger");
  });

  it("renders tool cards with Object.prototype tool names like constructor without crashing", async () => {
    resolveOnce(baseOutput({
      events: [
        toolEvent({ id: "proto-1", tool: "constructor", title: "CONSTRUCTOR-TOOL" }),
        toolEvent({ id: "proto-2", tool: "toString", title: "TOSTRING-TOOL" }),
        toolEvent({ id: "proto-3", tool: "__proto__", title: "PROTO-TOOL" }),
      ],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain("CONSTRUCTOR-TOOL");
    expect(env.container.textContent).toContain("TOSTRING-TOOL");
    expect(env.container.textContent).toContain("PROTO-TOOL");
  });

  it("localizes the fallback tool label when event.tool is missing", async () => {
    resolveOnce(baseOutput({
      events: [toolEvent({ id: "no-tool", tool: undefined, title: "UNNAMED-TOOL" })],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`, { locale: "pt-BR" });
    expect(env.container.textContent).toContain(pt.output.card.toolFallback);
    expect(env.container.textContent).toContain("UNNAMED-TOOL");
  });

  it("omits out-of-range and NaN timestamps cleanly and formats extended-year UTC timestamps without slicing ISO strings", async () => {
    resolveOnce(baseOutput({
      events: [
        { id: "m-big", kind: "message", text: "OUT-OF-RANGE-TS", timestampMs: 9e15 },
        { id: "m-nan", kind: "message", text: "NAN-TS", timestampMs: Number.NaN },
        { id: "m-max", kind: "message", text: "MAX-DATE-TS", timestampMs: 8.64e15 },
        { id: "m-ok", kind: "message", text: "VALID-TS", timestampMs: Date.UTC(2026, 0, 1, 12, 34, 56) },
      ],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain("OUT-OF-RANGE-TS");
    expect(env.container.textContent).toContain("NAN-TS");
    expect(env.container.textContent).toContain("MAX-DATE-TS");
    expect(env.container.textContent).toContain("00:00:00");
    expect(env.container.textContent).not.toContain("13T00:00");
    expect(env.container.textContent).toContain("VALID-TS");
    expect(env.container.textContent).toContain("12:34:56");
  });

  it("truncates long unbroken tool badge names while preserving the full tool name in title", async () => {
    const longTool = "very_long_unbroken_mcp_tool_name_0123456789abcdef0123456789abcd";
    resolveOnce(baseOutput({
      events: [toolEvent({ id: "long-tool", tool: longTool, title: "LONG-TOOL-TITLE", durationMs: 1200 })],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    const badge = env.findAll((el) => el.tagName === "SPAN" && el.textContent.trim() === longTool)[0];
    expect(badge).toBeTruthy();
    expect(badge.getAttribute("title")).toBe(longTool);
    expect(badge.className).toContain("truncate");
    expect(badge.className).toContain("shrink-0");
    expect(badge.className).toContain("max-w-[9rem]");
  });

  it("wraps Markdown tables in overflow-x-auto and constrains the runtime/model header chip", async () => {
    resolveOnce(baseOutput({
      runtime: "opencode-builder",
      model: "very-long-unbroken-provider-model-identifier-0123456789abcdef",
      events: [{
        id: "md-table",
        kind: "message",
        text: "| Col A | Col B |\n| --- | --- |\n| val1 | val2 |",
      }],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    const table = env.findByTag("table")[0];
    expect(table).toBeTruthy();
    expect(table.parentNode && "className" in table.parentNode ? (table.parentNode as FakeElement).className : "").toContain("overflow-x-auto");
    const chipSpans = env.findAll((el) => el.tagName === "SPAN" && el.textContent.includes("very-long-unbroken-provider-model-identifier"));
    expect(chipSpans).toHaveLength(2);
    expect(chipSpans[0].className).toContain("max-w-full");
    expect(chipSpans[0].className).toContain("min-w-0");
    expect(chipSpans[1].className).toContain("min-w-0");
    expect(chipSpans[1].className).toContain("truncate");
  });

  it("toggles the thinking card", async () => {
    resolveOnce(baseOutput({
      events: [{ id: "think", kind: "thinking", text: "THINKING-BODY" }],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.findButton(en.output.card.showReasoning)).not.toBeNull();
    env.click(env.findButton(en.output.card.showReasoning)!);
    await flush();
    expect(env.findButton(en.output.card.hideReasoning)).not.toBeNull();
  });

  it("renders step tokens and cost", async () => {
    resolveOnce(baseOutput({
      events: [{ id: "step", kind: "step", status: "finish", tokens: { input: 12400, output: 1800 }, costUsd: 0.03 }],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain("12.4k");
    expect(env.container.textContent).toContain("1.8k");
    expect(env.container.textContent).toContain("$0.03");
  });

  it("keeps error cards always expanded", async () => {
    resolveOnce(baseOutput({
      events: [{ id: "err", kind: "error", title: "boom", text: "ERR-DETAIL" }],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain("ERR-DETAIL");
  });

  it("renders safe Markdown with no script, no img beacons, and no javascript links", async () => {
    resolveOnce(baseOutput({
      events: [{
        id: "md",
        kind: "message",
        text: "Hello <script>alert(1)</script>\n\n![tracker](https://evil.example/p.png)\n\n![]()\n\n[bad](javascript:alert(1))",
      }],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.findByTag("script")).toHaveLength(0);
    expect(env.findByTag("img")).toHaveLength(0);
    expect(env.container.textContent).toContain("[image: tracker]");
    expect(env.container.textContent).toContain("[image: omitted]");
    expect(
      env.findAll((el) => el.tagName === "A" && el.href.includes("javascript")),
    ).toHaveLength(0);
    expect(env.container.textContent).toContain("bad");
  });

  it("localizes image omission placeholders in pt-BR", async () => {
    resolveOnce(baseOutput({
      events: [{
        id: "md",
        kind: "message",
        text: "![tracker](https://evil.example/p.png)\n\n![]()",
      }],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`, { locale: "pt-BR" });
    expect(env.container.textContent).toContain("[imagem: tracker]");
    expect(env.container.textContent).toContain("[imagem: omitida]");
  });

  it("keeps expansion by source-coordinate ID across live polls and never transfers it to a new offset", async () => {
    const older = toolEvent({ id: "oc-hash-o0", title: "OLD-TOOL", output: "OLD-OUTPUT" });
    const retained = toolEvent({ id: "oc-hash-o100", title: "A-TOOL", output: "A-OUTPUT" });
    const raw1 = { id: "raw-1-40", kind: "raw" as const, text: "RAW-1" };
    const raw2 = { id: "raw-2-80", kind: "raw" as const, text: "RAW-2" };
    resolveOnce(baseOutput({ events: [older, retained, raw1, raw2] }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);

    const retainedHeader = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("A-TOOL"))[0];
    env.click(retainedHeader);
    await flush();
    expect(retainedHeader.getAttribute("aria-expanded")).toBe("true");
    expect(env.container.textContent).toContain("A-OUTPUT");

    const newer = toolEvent({ id: "oc-hash-o200", title: "B-TOOL", output: "B-OUTPUT" });
    resolveOnce(baseOutput({ events: [retained, newer, raw1, raw2] }));
    env.click(env.findButton(en.output.refresh)!);
    await flush();

    const retainedAfter = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("A-TOOL"))[0];
    const newerAfter = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("B-TOOL"))[0];
    expect(retainedAfter.getAttribute("aria-expanded")).toBe("true");
    expect(env.container.textContent).toContain("A-OUTPUT");
    expect(newerAfter.getAttribute("aria-expanded")).toBe("false");
    expect(env.container.textContent).not.toContain("B-OUTPUT");
    expect(env.container.textContent).toContain("RAW-1");
    expect(env.container.textContent).toContain("RAW-2");
  });

  it("resets manual expansion when jaxflowOmitted transitions from false to true", async () => {
    resolveOnce(baseOutput({
      jaxflowOmitted: false,
      events: [toolEvent({ id: "oc-tool-o100", title: "OMIT-TOOL", output: "OMIT-OUTPUT" })],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    const header = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("OMIT-TOOL"))[0];
    env.click(header);
    await flush();
    expect(header.getAttribute("aria-expanded")).toBe("true");
    expect(env.container.textContent).toContain("OMIT-OUTPUT");

    resolveOnce(baseOutput({
      jaxflowOmitted: true,
      events: [toolEvent({ id: "oc-tool-o100", title: "OMIT-TOOL", output: "OMIT-OUTPUT" })],
    }));
    env.click(env.findButton(en.output.refresh)!);
    await flush();
    const headerAfter = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("OMIT-TOOL"))[0];
    expect(headerAfter.getAttribute("aria-expanded")).toBe("false");
    expect(env.container.textContent).not.toContain("OMIT-OUTPUT");
  });

  it("resets expansion on a live to final transition and freshly auto-expands errors", async () => {
    resolveOnce(baseOutput({
      events: [
        toolEvent({ id: "oc-tool-o100", title: "FINAL-TOOL", output: "FINAL-TOOL-OUTPUT" }),
      ],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    env.click(env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("FINAL-TOOL"))[0]);
    await flush();
    expect(env.container.textContent).toContain("FINAL-TOOL-OUTPUT");

    resolveOnce(baseOutput({
      running: false,
      terminal: true,
      outcome: "success",
      workerObservation: undefined,
      events: [
        toolEvent({ id: "oc-tool-o100", title: "FINAL-TOOL", output: "FINAL-TOOL-OUTPUT" }),
        { id: "err", kind: "error", title: "final error", text: "FINAL-ERROR-DETAIL" },
      ],
    }));
    env.click(env.findButton(en.output.refresh)!);
    await flush();
    expect(env.container.textContent).not.toContain("FINAL-TOOL-OUTPUT");
    expect(env.container.textContent).toContain("FINAL-ERROR-DETAIL");
  });

  it("resets expansion when fileBytes decreases", async () => {
    resolveOnce(baseOutput({
      fileBytes: 2048,
      events: [toolEvent({ id: "oc-tool-o100", title: "SHRINK-TOOL", output: "SHRINK-OUTPUT" })],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    env.click(env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("SHRINK-TOOL"))[0]);
    await flush();
    expect(env.container.textContent).toContain("SHRINK-OUTPUT");

    resolveOnce(baseOutput({
      fileBytes: 1024,
      events: [toolEvent({ id: "oc-tool-o100", title: "SHRINK-TOOL", output: "SHRINK-OUTPUT" })],
    }));
    env.click(env.findButton(en.output.refresh)!);
    await flush();
    expect(env.container.textContent).not.toContain("SHRINK-OUTPUT");
  });
});

describe("ExecutionOutputPage — views, filters, and states", () => {
  it("switches to the line-numbered plain-text transcript with copy and accurate truncation notices", async () => {
    resolveOnce(baseOutput({
      events: [toolEvent({ output: "PLAIN-OUTPUT" })],
      fileBytes: 4096,
      readBytes: 2048,
      tailTruncated: true,
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    env.click(env.findButton(en.output.view.plainText)!);
    await flush();
    expect(env.findByTestId("output-raw")).not.toBeNull();
    expect(env.container.textContent).toContain("[tool:bash exit=0] TOOL-TITLE");
    expect(env.container.textContent).toContain("PLAIN-OUTPUT");
    expect(env.findByTestId("output-raw-notices")?.textContent).toContain("Showing the latest 2.0 KiB of 4.0 KiB.");
    expect(env.container.textContent).toContain(en.output.copy);
    expect(env.container.textContent).toContain("1");
  });

  it("reports event-count truncation and jaxflowOmitted independently in plain text without claiming 2 MiB", async () => {
    resolveOnce(baseOutput({
      events: [toolEvent({ output: "EVENT-TRUNC" })],
      tailTruncated: false,
      eventsTruncated: true,
      totalEventsParsed: 500,
      jaxflowOmitted: false,
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    env.click(env.findButton(en.output.view.plainText)!);
    await flush();
    const notices = env.findByTestId("output-raw-notices")?.textContent ?? "";
    expect(notices).toContain("Showing the latest 1 of 500 events.");
    expect(notices).not.toContain("2 MiB");

    resolveOnce(baseOutput({
      events: [toolEvent({ output: "OMITTED-ONLY" })],
      tailTruncated: false,
      eventsTruncated: false,
      jaxflowOmitted: true,
    }));
    env.click(env.findButton(en.output.refresh)!);
    await flush();
    const omitNotices = env.findByTestId("output-raw-notices")?.textContent ?? "";
    expect(omitNotices).toContain(en.output.banners.jaxflowOmitted);
    expect(omitNotices).not.toContain("2 MiB");
    expect(omitNotices).not.toContain("events.");
  });

  it("bounds raw view to fixed 1000-line pages with Earlier/Newer navigation, copies full transcript, and stays steady on 1s ticks", async () => {
    vi.useFakeTimers();
    environmentManager.setIsServer(() => false);
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    try {
      const manyLines = Array.from({ length: 2_500 }, (_, i) => `RAW-LINE-${i + 1}`).join("\n");
      apiMock.fetchEnvelope.mockResolvedValue({
        ok: true,
        data: baseOutput({
          events: [{ id: "raw-big", kind: "raw", text: manyLines }],
        }),
      });
      const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
      env.click(env.findButton(en.output.view.plainText)!);
      await flush();

      const initialItems = env.findAll((el) => el.tagName === "LI");
      expect(initialItems).toHaveLength(1_000);
      expect(initialItems[0].textContent).toContain("1501");
      expect(initialItems[0].textContent).toContain("RAW-LINE-1501");
      expect(initialItems[999].textContent).toContain("2500");
      expect(initialItems[999].textContent).toContain("RAW-LINE-2500");
      expect(env.findButton("Newer lines (1000)")).toBeNull();

      env.click(env.findButton(en.output.copy)!);
      await flush();
      expect(writeText).toHaveBeenCalledTimes(1);
      expect(writeText.mock.calls[0][0]).toContain("RAW-LINE-1");
      expect(writeText.mock.calls[0][0]).toContain("RAW-LINE-2500");

      await advance(2_000);
      await flush();
      expect(env.findAll((el) => el.tagName === "LI")).toHaveLength(1_000);

      const earlierBtn = env.findButton("Show earlier lines (1500)");
      expect(earlierBtn).not.toBeNull();
      env.click(earlierBtn!);
      await flush();
      const olderItems = env.findAll((el) => el.tagName === "LI");
      expect(olderItems).toHaveLength(1_000);
      expect(olderItems[0].textContent).toContain("501");
      expect(olderItems[0].textContent).toContain("RAW-LINE-501");
      expect(olderItems[999].textContent).toContain("1500");
      expect(olderItems[999].textContent).toContain("RAW-LINE-1500");
      expect(env.findButton("Show earlier lines (500)")).not.toBeNull();
      const newerBtn = env.findButton("Newer lines (1000)");
      expect(newerBtn).not.toBeNull();

      env.click(newerBtn!);
      await flush();
      const returnedItems = env.findAll((el) => el.tagName === "LI");
      expect(returnedItems).toHaveLength(1_000);
      expect(returnedItems[0].textContent).toContain("1501");
      expect(returnedItems[0].textContent).toContain("RAW-LINE-1501");
      expect(returnedItems[999].textContent).toContain("2500");
      expect(returnedItems[999].textContent).toContain("RAW-LINE-2500");
      expect(env.findButton("Newer lines (1000)")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps raw view anchored across live polls while Auto-follow is off and snaps to latest when re-enabled", async () => {
    const firstChunk = Array.from({ length: 1_000 }, (_, i) => `CHUNK1-LINE-${i + 1}`).join("\n");
    const secondChunk = Array.from({ length: 1_000 }, (_, i) => `CHUNK2-LINE-${i + 1}`).join("\n");
    resolveOnce(baseOutput({
      events: [{ id: "ev-1", kind: "raw", text: firstChunk }],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    env.click(env.findButton(en.output.view.plainText)!);
    await flush();

    const toggle = env.findButton(en.output.autoFollow)!;
    expect(toggle.getAttribute("aria-pressed")).toBe("true");
    env.click(toggle);
    await flush();
    expect(toggle.getAttribute("aria-pressed")).toBe("false");

    const beforeItems = env.findAll((el) => el.tagName === "LI");
    expect(beforeItems).toHaveLength(1_000);
    expect(beforeItems[0].textContent).toContain("CHUNK1-LINE-1");
    expect(beforeItems[999].textContent).toContain("CHUNK1-LINE-1000");

    resolveOnce(baseOutput({
      events: [
        { id: "ev-1", kind: "raw", text: firstChunk },
        { id: "ev-2", kind: "raw", text: secondChunk },
      ],
    }));
    env.click(env.findButton(en.output.refresh)!);
    await flush();

    const anchoredItems = env.findAll((el) => el.tagName === "LI");
    expect(anchoredItems).toHaveLength(1_000);
    expect(anchoredItems[0].textContent).toContain("CHUNK1-LINE-1");
    expect(anchoredItems[999].textContent).toContain("CHUNK1-LINE-1000");
    expect(env.findButton("Newer lines (1000)")).not.toBeNull();

    // If the anchored event drops out of the server's window, fall back cleanly to index 0
    const thirdChunk = Array.from({ length: 1_200 }, (_, i) => `CHUNK3-LINE-${i + 1}`).join("\n");
    resolveOnce(baseOutput({
      events: [{ id: "ev-3", kind: "raw", text: thirdChunk }],
    }));
    env.click(env.findButton(en.output.refresh)!);
    await flush();
    const fallbackItems = env.findAll((el) => el.tagName === "LI");
    expect(fallbackItems).toHaveLength(1_000);
    expect(fallbackItems[0].textContent).toContain("CHUNK3-LINE-1");
    expect(fallbackItems[999].textContent).toContain("CHUNK3-LINE-1000");

    // Re-enabling Auto-follow snaps straight to the latest 1,000 lines
    env.click(toggle);
    await flush();
    expect(toggle.getAttribute("aria-pressed")).toBe("true");
    const snappedItems = env.findAll((el) => el.tagName === "LI");
    expect(snappedItems).toHaveLength(1_000);
    expect(snappedItems[0].textContent).toContain("CHUNK3-LINE-201");
    expect(snappedItems[999].textContent).toContain("CHUNK3-LINE-1200");
  });

  it("ignores stale overlapping clipboard promises so only the latest CopyButton attempt owns feedback and timer", async () => {
    vi.useFakeTimers();
    environmentManager.setIsServer(() => false);
    const deferred = () => {
      let resolve!: () => void;
      let reject!: (err: Error) => void;
      const promise = new Promise<void>((res, rej) => {
        resolve = res;
        reject = rej;
      });
      return { promise, resolve, reject };
    };
    const d1 = deferred();
    const d2 = deferred();
    const d3 = deferred();
    const d4 = deferred();
    const writeText = vi.fn()
      .mockReturnValueOnce(d1.promise)
      .mockReturnValueOnce(d2.promise)
      .mockReturnValueOnce(d3.promise)
      .mockReturnValueOnce(d4.promise);
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    try {
      apiMock.fetchEnvelope.mockResolvedValue({
        ok: true,
        data: baseOutput({
          running: false,
          terminal: true,
          outcome: "success",
          workerObservation: undefined,
          events: [{ id: "c1", kind: "raw", text: "COPY-RACE-TEXT" }],
        }),
      });
      const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
      env.click(env.findButton(en.output.view.plainText)!);
      await flush();

      // Case 1: first rejects after second resolves
      env.click(env.findButton(en.output.copy)!);
      env.click(env.findButton(en.output.copy)!);
      d2.resolve();
      await flush();
      expect(env.findButton(en.output.copied)).not.toBeNull();

      await advance(1_000);
      d1.reject(new Error("stale reject"));
      await flush();
      expect(env.findButton(en.output.copied)).not.toBeNull();
      expect(env.findButton(en.output.copyFailed)).toBeNull();

      await advance(1_400);
      expect(env.findButton(en.output.copied)).not.toBeNull();
      await advance(200);
      expect(env.findButton(en.output.copy)).not.toBeNull();

      // Case 2: first resolves after second rejects
      env.click(env.findButton(en.output.copy)!);
      env.click(env.findButton(en.output.copy)!);
      d4.reject(new Error("newer reject"));
      await flush();
      expect(env.findButton(en.output.copyFailed)).not.toBeNull();

      await advance(1_000);
      d3.resolve();
      await flush();
      expect(env.findButton(en.output.copyFailed)).not.toBeNull();
      expect(env.findButton(en.output.copied)).toBeNull();

      await advance(1_400);
      expect(env.findButton(en.output.copyFailed)).not.toBeNull();
      await advance(200);
      expect(env.findButton(en.output.copy)).not.toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows localized copy failure when clipboard rejects or is unavailable and resets when text changes", async () => {
    const writeText = vi.fn().mockRejectedValue(new Error("denied"));
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    resolveOnce(baseOutput({
      events: [{ id: "m1", kind: "raw", text: "FIRST-COPY-TEXT" }],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    env.click(env.findButton(en.output.view.plainText)!);
    await flush();

    env.click(env.findButton(en.output.copy)!);
    await flush();
    expect(env.findButton(en.output.copyFailed)).not.toBeNull();
    expect(env.findButton(en.output.copied)).toBeNull();

    resolveOnce(baseOutput({
      events: [{ id: "m1", kind: "raw", text: "SECOND-COPY-TEXT" }],
    }));
    env.click(env.findButton(en.output.refresh)!);
    await flush();
    expect(env.findButton(en.output.copy)).not.toBeNull();
    expect(env.findButton(en.output.copyFailed)).toBeNull();

    vi.stubGlobal("navigator", {});
    env.click(env.findButton(en.output.copy)!);
    await flush();
    expect(env.findButton(en.output.copyFailed)).not.toBeNull();
    expect(env.findButton(en.output.copied)).toBeNull();
  });

  it("filters events and resets from the filtered-empty card", async () => {
    resolveOnce(baseOutput({
      events: [
        toolEvent({ title: "TOOL-TITLE" }),
        { id: "m", kind: "message", text: "MESSAGE-TEXT" },
        { id: "e", kind: "error", title: "err", text: "ERROR-TEXT" },
      ],
    }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);

    const messagesPill = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.startsWith(en.output.filters.messages))[0];
    env.click(messagesPill);
    await flush();
    expect(env.container.textContent).toContain("MESSAGE-TEXT");
    expect(env.container.textContent).not.toContain("TOOL-TITLE");

    const thinkingPill = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.startsWith(en.output.filters.thinking))[0];
    env.click(thinkingPill);
    await flush();
    expect(env.container.textContent).toContain(en.output.empty.filteredEmpty);

    env.click(env.findButton(en.output.empty.showAllEvents)!);
    await flush();
    expect(env.container.textContent).toContain("ERROR-TEXT");
  });

  it("renders the Claude stderr-only callout", async () => {
    resolveOnce(baseOutput({ coverageHint: "stderr-only", events: [], outputState: "empty", format: "empty", fileBytes: 0 }));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`, { locale: "en-US" });
    expect(env.container.textContent).toContain(en.output.banners.stderrOnlyTitle);
  });

  it.each([
    [{ outputState: "missing", running: true, terminal: false, events: [] }, en.output.empty.missingRunning],
    [{ outputState: "missing", running: false, terminal: true, outcome: "success", workerObservation: undefined, events: [] }, en.output.empty.missingTerminal],
    [{ outputState: "missing", running: false, terminal: false, outcome: "unknown", workerObservation: undefined, events: [] }, en.output.empty.missingUnconfirmed],
    [{ outputState: "empty", running: true, terminal: false, fileBytes: 0, events: [] }, en.output.empty.waitingFirstOutput],
    [{ outputState: "empty", running: false, terminal: true, outcome: "success", workerObservation: undefined, fileBytes: 0, events: [] }, en.output.empty.emptyTerminal],
    [{ outputState: "present", running: false, terminal: true, outcome: "success", workerObservation: undefined, fileBytes: 100, events: [] }, en.output.empty.noEventsTerminal],
    [{ outputState: "empty", running: false, terminal: false, outcome: "unknown", workerObservation: undefined, fileBytes: 0, events: [] }, en.output.empty.emptyUnconfirmed],
    [{ outputState: "present", running: false, terminal: false, outcome: "unknown", workerObservation: undefined, fileBytes: 100, events: [] }, en.output.empty.noEventsUnconfirmed],
  ] as [Partial<RunOutputResponse>, string][])("renders the state copy for %j", async (overrides, expected) => {
    resolveOnce(baseOutput(overrides));
    const env = await mountPage(`/executions/output?project=jax-os&run=${RUN}`);
    expect(env.container.textContent).toContain(expected);
  });
});
