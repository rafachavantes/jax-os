import { act, createElement } from "react";
import { MemoryRouter, useLocation } from "react-router";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { IntlProvider } from "use-intl";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import en from "../../../messages/en-US.json";
import { installTestDom, type MountedHarness } from "@/spa/testDom";
import type { DiffFileContent, DiffFileEntry, DiffSummary } from "@/types/diff";

const apiMock = vi.hoisted(() => ({
  fetchEnvelope: vi.fn(),
}));

const monacoMock = vi.hoisted(() => ({
  calls: [] as {
    original: string;
    modified: string;
    language: string;
    readOnly?: boolean;
    renderSideBySide?: boolean;
    ignoreTrimWhitespace?: boolean;
    useInlineViewWhenSpaceIsLimited?: boolean;
  }[],
}));

vi.mock("@/lib/api", () => ({
  fetchEnvelope: apiMock.fetchEnvelope,
}));

vi.mock("@/features/files/MonacoEditors", () => ({
  MonacoDiffEditor: (props: {
    original: string;
    modified: string;
    language: string;
    readOnly?: boolean;
    renderSideBySide?: boolean;
    ignoreTrimWhitespace?: boolean;
    useInlineViewWhenSpaceIsLimited?: boolean;
  }) => {
    monacoMock.calls.push(props);
    return createElement(
      "div",
      {
        "data-testid": "mock-monaco-diff",
        "data-language": props.language,
        "data-side-by-side": String(props.renderSideBySide),
        "data-ignore-ws": String(props.ignoreTrimWhitespace),
        "data-inline-limited": String(props.useInlineViewWhenSpaceIsLimited),
      },
      `${props.original}=>${props.modified}`,
    );
  },
}));

import { diffFileKey } from "./DiffFileList";
import { ExecutionDiffPage } from "./ExecutionDiffPage";

const SHA_BASE = "1111111111111111111111111111111111111111";
const SHA_HEAD = "2222222222222222222222222222222222222222";
const SHA_HEAD_NEXT = "3333333333333333333333333333333333333333";

function makeSummary(overrides: Partial<DiffSummary> = {}): DiffSummary {
  const files: DiffFileEntry[] = overrides.files ?? [
    { path: "internal/executions/diff.go", status: "added", added: 12, deleted: 0, binary: false, sensitive: false },
    { path: "src/spa/App.tsx", status: "modified", added: 3, deleted: 1, binary: false, sensitive: false },
  ];
  return {
    project: "jax-os",
    runId: "0123456789ab",
    runKind: "build",
    branch: "feat/diff-viewer",
    baseRef: "main",
    baseSha: SHA_BASE,
    headSha: SHA_HEAD,
    available: true,
    totalAdded: 15,
    totalDeleted: 1,
    totalFiles: files.length,
    truncated: false,
    files,
    ...overrides,
  };
}

function makeFileContent(overrides: Partial<DiffFileContent> = {}): DiffFileContent {
  return {
    path: "internal/executions/diff.go",
    status: "added",
    original: "",
    modified: "package executions\n",
    binary: false,
    sensitive: false,
    tooLarge: false,
    ...overrides,
  };
}

const flush = async () => {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
};

function LocationProbe() {
  const loc = useLocation();
  return <span data-testid="loc-probe">{`${loc.pathname}${loc.search}`}</span>;
}

let dom: MountedHarness | null = null;
let qc: QueryClient | null = null;

function installMatchMedia(env: MountedHarness, matchesDesktop: boolean) {
  const mql = {
    matches: matchesDesktop,
    media: "(min-width: 1024px)",
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  };
  (env.window as unknown as { matchMedia?: (q: string) => typeof mql }).matchMedia = vi.fn(() => mql);
}

type InitialRouterEntry = string | { pathname: string; search?: string; state?: unknown };

async function mountDiffPage(initialEntry: InitialRouterEntry, options: { desktop?: boolean } = {}) {
  qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  dom = installTestDom();
  installMatchMedia(dom, options.desktop ?? true);
  await dom.mountAsync(
    <QueryClientProvider client={qc}>
      <IntlProvider locale="en-US" messages={en}>
        <MemoryRouter initialEntries={[initialEntry]}>
          <LocationProbe />
          <ExecutionDiffPage />
        </MemoryRouter>
      </IntlProvider>
    </QueryClientProvider>,
  );
  await flush();
  await flush();
  return { dom, qc };
}

beforeEach(() => {
  apiMock.fetchEnvelope.mockReset();
  monacoMock.calls.length = 0;
});

afterEach(async () => {
  qc?.clear();
  qc = null;
  dom?.unmount();
  dom = null;
  await flush();
  vi.unstubAllGlobals();
});

describe("ExecutionDiffPage", () => {
  it("shows missing project warning without calling the API when project param is absent", async () => {
    const { dom: env } = await mountDiffPage("/executions/diff");
    expect(apiMock.fetchEnvelope).not.toHaveBeenCalled();
    expect(env.container.textContent).toContain(en.diff.missingProject);
    expect(env.container.textContent).toContain(en.diff.backToExecutions);
  });

  it("shows loading state while summary fetch is in flight", async () => {
    let resolveSummary!: (value: unknown) => void;
    apiMock.fetchEnvelope.mockImplementation(
      () => new Promise((resolve) => { resolveSummary = resolve; }),
    );
    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&run=0123456789ab");
    expect(env.container.textContent).toContain(en.diff.loadingSummary);
    resolveSummary({ ok: true, data: makeSummary({ files: [], totalFiles: 0, totalAdded: 0, totalDeleted: 0 }) });
    await flush();
  });

  it("shows error banner with retry on summary failure", async () => {
    apiMock.fetchEnvelope.mockRejectedValueOnce(new Error("unknown-base-ref"));
    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&branch=feat/x&base=missing");
    expect(env.container.textContent).toContain(en.diff.loadError);
    expect(env.container.textContent).toContain("unknown-base-ref");
    expect(env.findButton(en.diff.retry)).not.toBeNull();
  });

  it.each([
    ["commits-pruned", en.diff.unavailable["commits-pruned"]],
    ["no-commits-yet", en.diff.unavailable["no-commits-yet"]],
    ["branch-not-found", en.diff.unavailable["branch-not-found"]],
    ["no-base-branch", en.diff.unavailable["no-base-branch"]],
    ["no-merge-base", en.diff.unavailable["no-merge-base"]],
    ["no-commits", en.diff.unavailable["no-commits"]],
    ["git-version-unsupported", en.diff.unavailable["git-version-unsupported"]],
    ["repo-attributes-unsupported", en.diff.unavailable["repo-attributes-unsupported"]],
  ] as const)("renders calm unavailable panel for %s", async (reason, expectedText) => {
    apiMock.fetchEnvelope.mockResolvedValueOnce({
      ok: true,
      data: makeSummary({ available: false, unavailableReason: reason, files: [], totalFiles: 0 }),
    });
    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&run=0123456789ab");
    expect(env.container.textContent).toContain(en.diff.unavailableTitle);
    expect(env.container.textContent).toContain(expectedText);
  });

  it("renders quiet empty state when available with zero files", async () => {
    apiMock.fetchEnvelope.mockResolvedValueOnce({
      ok: true,
      data: makeSummary({ files: [], totalFiles: 0, totalAdded: 0, totalDeleted: 0 }),
    });
    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&run=0123456789ab");
    expect(env.container.textContent).toContain(en.diff.empty);
  });

  it("auto-selects first selectable file, syncs ?file= in URL, passes baseSha/headSha, and switches files on click", async () => {
    const summary = makeSummary({
      files: [
        { path: "bad\\name.txt", status: "added", added: 0, deleted: 0, binary: false, sensitive: false, unsupportedPath: true },
        { path: "internal/executions/diff.go", status: "added", added: 12, deleted: 0, binary: false, sensitive: false },
        { path: "src/spa/App.tsx", oldPath: "src/spa/OldApp.tsx", status: "renamed", added: 3, deleted: 1, binary: false, sensitive: false },
      ],
      totalFiles: 3,
    });
    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) return { ok: true, data: summary };
      if (url.includes("diff.go")) {
        return { ok: true, data: makeFileContent({ path: "internal/executions/diff.go", modified: "package executions" }) };
      }
      if (url.includes("App.tsx")) {
        return {
          ok: true,
          data: makeFileContent({
            path: "src/spa/App.tsx",
            oldPath: "src/spa/OldApp.tsx",
            status: "renamed",
            original: "old",
            modified: "new",
            symlink: true,
          }),
        };
      }
      throw new Error(`unexpected url: ${url}`);
    });

    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&run=0123456789ab");

    // Skipped unsupportedPath row and auto-selected diff.go
    expect(env.findByTestId("loc-probe")?.textContent).toContain("file=internal%2Fexecutions%2Fdiff.go");
    const fileCall = apiMock.fetchEnvelope.mock.calls.find((c) => String(c[0]).startsWith("/api/executions/diff/file"));
    expect(String(fileCall?.[0])).toContain(`baseSha=${SHA_BASE}`);
    expect(String(fileCall?.[0])).toContain(`headSha=${SHA_HEAD}`);

    const monacoEl = env.findByTestId("mock-monaco-diff");
    expect(monacoEl).not.toBeNull();
    expect(monacoEl?.getAttribute("data-language")).toBe("go");
    expect(monacoEl?.getAttribute("data-side-by-side")).toBe("true");
    expect(monacoEl?.getAttribute("data-ignore-ws")).toBe("false");
    expect(monacoEl?.getAttribute("data-inline-limited")).toBe("false");

    // Unsupported row is disabled; selectable file row is enabled
    const unsupportedBtn = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("bad\\name.txt"))[0];
    expect(unsupportedBtn?.hasAttribute("disabled")).toBe(true);

    // Click second selectable file (renamed + symlink)
    const appBtn = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("App.tsx"))[0];
    expect(appBtn).toBeDefined();
    expect(appBtn.hasAttribute("disabled")).toBe(false);
    env.click(appBtn);
    await flush();
    await flush();

    expect(env.findByTestId("loc-probe")?.textContent).toContain("file=src%2Fspa%2FApp.tsx");
    expect(env.container.textContent).toContain("src/spa/OldApp.tsx → src/spa/App.tsx");
    expect(env.container.textContent).toContain(en.diff.symlinkBadge);
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("old=>new");
  });

  it("renders calm sensitive, binary, tooLarge, and truncated notices without crashing", async () => {
    const summary = makeSummary({
      truncated: true,
      totalFiles: 612,
      files: [
        { path: ".env.local", status: "added", added: 0, deleted: 0, binary: false, sensitive: true },
        { path: "logo.png", status: "modified", added: 0, deleted: 0, binary: true, sensitive: false },
        { path: "huge.json", status: "modified", added: 1, deleted: 0, binary: false, sensitive: false },
      ],
    });
    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) return { ok: true, data: summary };
      if (url.includes("huge.json")) {
        return { ok: true, data: makeFileContent({ path: "huge.json", tooLarge: true, original: "", modified: "" }) };
      }
      throw new Error(`should not fetch sensitive/binary: ${url}`);
    });

    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&run=0123456789ab");
    expect(env.container.textContent).toContain("Showing the first 3 of 612 changed files.");
    expect(env.container.textContent).toContain(en.diff.sensitiveNotice);
    expect(env.findByTestId("mock-monaco-diff")).toBeNull();

    const binBtn = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("logo.png"))[0];
    env.click(binBtn);
    await flush();
    expect(env.container.textContent).toContain(en.diff.binaryNotice);
    expect(apiMock.fetchEnvelope.mock.calls.filter((c) => String(c[0]).includes("/diff/file"))).toHaveLength(0);

    const hugeBtn = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("huge.json"))[0];
    env.click(hugeBtn);
    await flush();
    await flush();
    expect(env.container.textContent).toContain(en.diff.tooLargeNotice);
  });

  it("automatically refetches summary and avoids rendering stale content when file response has stale: true", async () => {
    let summaryCalls = 0;
    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) {
        summaryCalls += 1;
        return {
          ok: true,
          data: makeSummary({ headSha: summaryCalls === 1 ? SHA_HEAD : SHA_HEAD_NEXT }),
        };
      }
      if (url.includes(`headSha=${SHA_HEAD}`)) {
        return {
          ok: true,
          data: makeFileContent({ stale: true, original: "", modified: "" }),
        };
      }
      if (url.includes(`headSha=${SHA_HEAD_NEXT}`)) {
        return {
          ok: true,
          data: makeFileContent({ original: "v1", modified: "v2" }),
        };
      }
      throw new Error(`unexpected url: ${url}`);
    });

    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&branch=feat/diff-viewer");
    await flush();
    await flush();

    expect(summaryCalls).toBe(2);
    expect(env.container.textContent).toContain(SHA_HEAD_NEXT.slice(0, 7));
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("v1=>v2");
  });

  it("recovers with one bounded file retry when summary refetch returns the same SHA pair, and settles on Retry if stale persists", async () => {
    let summaryCalls = 0;
    let fileCalls = 0;
    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) {
        summaryCalls += 1;
        return { ok: true, data: makeSummary({ baseSha: SHA_BASE, headSha: SHA_HEAD }) };
      }
      if (url.startsWith("/api/executions/diff/file?")) {
        fileCalls += 1;
        if (fileCalls === 1) {
          return { ok: true, data: makeFileContent({ stale: true, original: "", modified: "" }) };
        }
        return { ok: true, data: makeFileContent({ original: "same-v1", modified: "same-v2" }) };
      }
      throw new Error(`unexpected url: ${url}`);
    });

    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&branch=feat/diff-viewer");
    await flush();
    await flush();

    expect(summaryCalls).toBe(2);
    expect(fileCalls).toBe(2);
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("same-v1=>same-v2");

    // Now test persistent stale: second stale response settles on explicit Retry button instead of spinning forever
    qc?.clear();
    dom?.unmount();
    apiMock.fetchEnvelope.mockReset();

    let persistentSummaryCalls = 0;
    let persistentFileCalls = 0;
    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) {
        persistentSummaryCalls += 1;
        return { ok: true, data: makeSummary({ baseSha: SHA_BASE, headSha: SHA_HEAD }) };
      }
      if (url.startsWith("/api/executions/diff/file?")) {
        persistentFileCalls += 1;
        if (persistentFileCalls <= 2) {
          return { ok: true, data: makeFileContent({ stale: true, original: "", modified: "" }) };
        }
        return { ok: true, data: makeFileContent({ original: "recovered1", modified: "recovered2" }) };
      }
      throw new Error(`unexpected url: ${url}`);
    });

    const { dom: env2 } = await mountDiffPage("/executions/diff?project=jax-os&branch=feat/diff-viewer");
    await flush();
    await flush();
    await flush();

    expect(persistentSummaryCalls).toBe(2);
    expect(persistentFileCalls).toBe(2);
    expect(env2.container.textContent).toContain(en.diff.staleExhausted);
    expect(env2.findByTestId("mock-monaco-diff")).toBeNull();

    const retryBtn = env2.findButton(en.diff.retry);
    expect(retryBtn).not.toBeNull();
    env2.click(retryBtn!);
    await flush();
    await flush();
    await flush();

    expect(env2.findByTestId("mock-monaco-diff")?.textContent).toBe("recovered1=>recovered2");
  });

  it("does not consume file A's bounded retry if the user switches to file B while A's summary refetch is in flight", async () => {
    let summaryCalls = 0;
    let fileACalls = 0;
    let resolvePendingSummary!: (value: unknown) => void;

    apiMock.fetchEnvelope.mockImplementation((url: string) => {
      if (url.startsWith("/api/executions/diff?")) {
        summaryCalls += 1;
        if (summaryCalls === 2) {
          return new Promise((resolve) => {
            resolvePendingSummary = resolve;
          });
        }
        return Promise.resolve({ ok: true, data: makeSummary({ baseSha: SHA_BASE, headSha: SHA_HEAD }) });
      }
      if (url.includes("diff.go")) {
        fileACalls += 1;
        if (fileACalls === 1) {
          return Promise.resolve({ ok: true, data: makeFileContent({ path: "internal/executions/diff.go", stale: true, original: "", modified: "" }) });
        }
        return Promise.resolve({ ok: true, data: makeFileContent({ path: "internal/executions/diff.go", original: "a1", modified: "a2" }) });
      }
      if (url.includes("App.tsx")) {
        return Promise.resolve({ ok: true, data: makeFileContent({ path: "src/spa/App.tsx", original: "b1", modified: "b2" }) });
      }
      return Promise.reject(new Error(`unexpected url: ${url}`));
    });

    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&branch=feat/diff-viewer");
    expect(summaryCalls).toBe(2);
    expect(fileACalls).toBe(1);
    expect(env.container.textContent).toContain(en.diff.staleRefreshing);

    // Switch to file B while A's summary refetch is still pending
    const fileBBtn = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("App.tsx"))[0];
    expect(fileBBtn).toBeDefined();
    env.click(fileBBtn);
    await flush();
    await flush();
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("b1=>b2");

    // Settle A's pending summary refetch with the same SHA pair while still viewing B
    resolvePendingSummary({ ok: true, data: makeSummary({ baseSha: SHA_BASE, headSha: SHA_HEAD }) });
    await flush();
    await flush();
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("b1=>b2");
    expect(fileACalls).toBe(1);

    // Return to file A: its bounded retry was NOT consumed, so it recovers cleanly instead of showing exhausted
    const fileABtn = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("diff.go"))[0];
    expect(fileABtn).toBeDefined();
    env.click(fileABtn);
    await flush();
    await flush();
    await flush();

    expect(summaryCalls).toBe(3);
    expect(fileACalls).toBe(2);
    expect(env.container.textContent).not.toContain(en.diff.staleExhausted);
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("a1=>a2");
  });

  it("scopes retry nonces per file so recovering file B does not trigger another request when reopening recovered file A", async () => {
    let summaryCalls = 0;
    let fileACalls = 0;
    let fileBCalls = 0;

    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) {
        summaryCalls += 1;
        return { ok: true, data: makeSummary({ baseSha: SHA_BASE, headSha: SHA_HEAD }) };
      }
      if (url.includes("diff.go")) {
        fileACalls += 1;
        if (fileACalls === 1) {
          return { ok: true, data: makeFileContent({ path: "internal/executions/diff.go", stale: true, original: "", modified: "" }) };
        }
        return { ok: true, data: makeFileContent({ path: "internal/executions/diff.go", original: "a1", modified: "a2" }) };
      }
      if (url.includes("App.tsx")) {
        fileBCalls += 1;
        if (fileBCalls === 1) {
          return { ok: true, data: makeFileContent({ path: "src/spa/App.tsx", stale: true, original: "", modified: "" }) };
        }
        return { ok: true, data: makeFileContent({ path: "src/spa/App.tsx", original: "b1", modified: "b2" }) };
      }
      throw new Error(`unexpected url: ${url}`);
    });

    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&branch=feat/diff-viewer");
    await flush();
    await flush();

    // File A recovered via 1 bounded retry at the same commit pair
    expect(summaryCalls).toBe(2);
    expect(fileACalls).toBe(2);
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("a1=>a2");

    // Switch to file B and let it recover via 1 bounded retry at the same commit pair
    const fileBBtn = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("App.tsx"))[0];
    expect(fileBBtn).toBeDefined();
    env.click(fileBBtn);
    await flush();
    await flush();
    await flush();

    expect(summaryCalls).toBe(3);
    expect(fileBCalls).toBe(2);
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("b1=>b2");

    // Reopen file A: its query key was untouched by B's recovery, so NO additional file request is issued for A
    const fileABtn = env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("diff.go"))[0];
    expect(fileABtn).toBeDefined();
    env.click(fileABtn);
    await flush();
    await flush();

    expect(fileACalls).toBe(2);
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("a1=>a2");
  });

  it("recovers in one click from summary Retry when automatic stale recovery fails and summary returns the same commit pair", async () => {
    let summaryCalls = 0;
    let fileCalls = 0;

    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) {
        summaryCalls += 1;
        if (summaryCalls === 2) {
          throw new Error("temporary summary error");
        }
        return { ok: true, data: makeSummary({ baseSha: SHA_BASE, headSha: SHA_HEAD }) };
      }
      if (url.startsWith("/api/executions/diff/file?")) {
        fileCalls += 1;
        if (fileCalls === 1) {
          return { ok: true, data: makeFileContent({ stale: true, original: "", modified: "" }) };
        }
        return { ok: true, data: makeFileContent({ original: "one-click-v1", modified: "one-click-v2" }) };
      }
      throw new Error(`unexpected url: ${url}`);
    });

    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&branch=feat/diff-viewer");
    await flush();
    await flush();

    // Automatic summary recovery failed: error banner is shown with Retry
    expect(summaryCalls).toBe(2);
    expect(fileCalls).toBe(1);
    expect(env.container.textContent).toContain(en.diff.loadError);
    expect(env.container.textContent).toContain("temporary summary error");
    const retryBtn = env.findButton(en.diff.retry);
    expect(retryBtn).not.toBeNull();

    // Clicking Retry ONCE refetches summary (same SHAs), clears exhausted state, and immediately renders file diff
    env.click(retryBtn!);
    await flush();
    await flush();
    await flush();

    expect(summaryCalls).toBe(3);
    expect(fileCalls).toBe(2);
    expect(env.container.textContent).not.toContain(en.diff.staleExhausted);
    expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("one-click-v1=>one-click-v2");
  });

  it("navigates Back to /executions on direct URLs and preserves in-app state.from (including filtered /executions URLs) across ?file= changes", async () => {
    const summary = makeSummary();
    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) return { ok: true, data: summary };
      if (url.includes("diff.go")) return { ok: true, data: makeFileContent({ path: "internal/executions/diff.go" }) };
      if (url.includes("App.tsx")) return { ok: true, data: makeFileContent({ path: "src/spa/App.tsx", original: "x", modified: "y" }) };
      throw new Error(`unexpected url: ${url}`);
    });

    // Direct URL (no router state) -> Back goes to /executions
    const { dom: directEnv } = await mountDiffPage("/executions/diff?project=jax-os&run=0123456789ab");
    const directBack = directEnv.findAll((el) => el.tagName === "A" && el.textContent.includes(en.diff.back))[0];
    expect(directBack?.getAttribute("href")).toBe("/executions");
    directEnv.click(directBack);
    await flush();
    expect(directEnv.findByTestId("loc-probe")?.textContent).toBe("/executions");

    // Unsafe protocol-relative state.from falls back to /executions
    qc?.clear();
    dom?.unmount();
    const { dom: unsafeEnv } = await mountDiffPage({
      pathname: "/executions/diff",
      search: "?project=jax-os&run=0123456789ab",
      state: { from: "//evil.example" },
    });
    const unsafeBack = unsafeEnv.findAll((el) => el.tagName === "A" && el.textContent.includes(en.diff.back))[0];
    expect(unsafeBack?.getAttribute("href")).toBe("/executions");

    // Filtered/paginated /executions state.from survives auto-select and manual ?file= replacement
    qc?.clear();
    dom?.unmount();
    const filteredExecutions = "/executions?project=jax-os&cursor=abc";
    const { dom: filteredEnv } = await mountDiffPage({
      pathname: "/executions/diff",
      search: "?project=jax-os&run=0123456789ab",
      state: { from: filteredExecutions },
    });
    const filteredAppBtn = filteredEnv.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("App.tsx"))[0];
    filteredEnv.click(filteredAppBtn);
    await flush();
    await flush();
    expect(filteredEnv.findByTestId("loc-probe")?.textContent).toContain("file=src%2Fspa%2FApp.tsx");

    const filteredBack = filteredEnv.findAll((el) => el.tagName === "A" && el.textContent.includes(en.diff.back))[0];
    expect(filteredBack?.getAttribute("href")).toBe(filteredExecutions);
    filteredEnv.click(filteredBack);
    await flush();
    expect(filteredEnv.findByTestId("loc-probe")?.textContent).toBe(filteredExecutions);

    // In-app navigation from "/" survives auto-select and manual ?file= replacement
    qc?.clear();
    dom?.unmount();
    const { dom: missionEnv } = await mountDiffPage({
      pathname: "/executions/diff",
      search: "?project=jax-os&run=0123456789ab",
      state: { from: "/" },
    });
    const appBtn = missionEnv.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("App.tsx"))[0];
    missionEnv.click(appBtn);
    await flush();
    await flush();
    expect(missionEnv.findByTestId("loc-probe")?.textContent).toContain("file=src%2Fspa%2FApp.tsx");

    const missionBack = missionEnv.findAll((el) => el.tagName === "A" && el.textContent.includes(en.diff.back))[0];
    expect(missionBack?.getAttribute("href")).toBe("/");
    missionEnv.click(missionBack);
    await flush();
    expect(missionEnv.findByTestId("loc-probe")?.textContent).toBe("/");
  });

  it("renders renamed a -> b and literal a->b simultaneously with collision-free keys and independent selection", async () => {
    const renamed: DiffFileEntry = {
      status: "renamed",
      oldPath: "a",
      path: "b",
      added: 1,
      deleted: 0,
      binary: false,
      sensitive: false,
    };
    const literal: DiffFileEntry = {
      status: "modified",
      path: "a->b",
      added: 2,
      deleted: 1,
      binary: false,
      sensitive: false,
    };
    expect(diffFileKey(renamed)).not.toBe(diffFileKey(literal));

    const summary = makeSummary({ files: [renamed, literal], totalFiles: 2 });
    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) return { ok: true, data: summary };
      if (url.includes("path=b&")) {
        return { ok: true, data: makeFileContent({ path: "b", oldPath: "a", status: "renamed", original: "r1", modified: "r2" }) };
      }
      if (url.includes("path=a-%3Eb&")) {
        return { ok: true, data: makeFileContent({ path: "a->b", status: "modified", original: "l1", modified: "l2" }) };
      }
      throw new Error(`unexpected url: ${url}`);
    });

    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&run=0123456789ab");
      const keyWarnings = errorSpy.mock.calls.filter((args) =>
        args.some((arg) => typeof arg === "string" && arg.toLowerCase().includes("same key")),
      );
      expect(keyWarnings).toHaveLength(0);

      const renamedBtn = env.findAll((el) => el.tagName === "BUTTON" && el.getAttribute("title") === "a → b")[0];
      const literalBtn = env.findAll((el) => el.tagName === "BUTTON" && el.getAttribute("title") === "a->b")[0];
      expect(renamedBtn).toBeDefined();
      expect(literalBtn).toBeDefined();
      expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("r1=>r2");

      env.click(literalBtn);
      await flush();
      await flush();
      expect(env.findByTestId("loc-probe")?.textContent).toContain("file=a-%3Eb");
      expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("l1=>l2");

      env.click(renamedBtn);
      await flush();
      await flush();
      expect(env.findByTestId("loc-probe")?.textContent).toContain("file=b");
      expect(env.findByTestId("mock-monaco-diff")?.textContent).toBe("r1=>r2");
    } finally {
      errorSpy.mockRestore();
    }
  });

  it("defaults to Unified below 1024px, shows truncation banner on mobile, keeps Split enabled with user override, toggles whitespace, refreshes, and navigates mobile prev/next", async () => {
    const summary = makeSummary({ truncated: true, totalFiles: 612 });
    apiMock.fetchEnvelope.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/executions/diff?")) return { ok: true, data: summary };
      if (url.includes("diff.go")) return { ok: true, data: makeFileContent({ path: "internal/executions/diff.go", original: "a", modified: "b" }) };
      if (url.includes("App.tsx")) return { ok: true, data: makeFileContent({ path: "src/spa/App.tsx", original: "x", modified: "y" }) };
      throw new Error(`unexpected url: ${url}`);
    });

    const { dom: env } = await mountDiffPage("/executions/diff?project=jax-os&run=0123456789ab", { desktop: false });

    // Truncation banner is visible outside desktop-only hidden wrapper on mobile
    const truncatedNotice = env.findAll(
      (el) => el.getAttribute("role") === "status" && el.textContent.includes("Showing the first 2 of 612 changed files."),
    )[0];
    expect(truncatedNotice).toBeDefined();
    expect(truncatedNotice.closest(".hidden")).toBeNull();

    // Below 1024px defaults to Unified (renderSideBySide: false) while keeping useInlineViewWhenSpaceIsLimited: false
    expect(env.findByTestId("mock-monaco-diff")?.getAttribute("data-side-by-side")).toBe("false");
    expect(env.findByTestId("mock-monaco-diff")?.getAttribute("data-inline-limited")).toBe("false");

    // User clicks Split -> overrides viewport default
    const splitBtn = env.findButton(en.diff.split);
    expect(splitBtn).not.toBeNull();
    expect(splitBtn?.hasAttribute("disabled")).toBe(false);
    env.click(splitBtn!);
    await flush();
    expect(env.findByTestId("mock-monaco-diff")?.getAttribute("data-side-by-side")).toBe("true");

    // Toggle Ignore whitespace
    const wsBtn = env.findButton(en.diff.ignoreWhitespace);
    expect(wsBtn).not.toBeNull();
    env.click(wsBtn!);
    await flush();
    expect(env.findByTestId("mock-monaco-diff")?.getAttribute("data-ignore-ws")).toBe("true");

    // Mobile next/prev navigation
    const nextBtn = env.findAll((el) => el.tagName === "BUTTON" && el.getAttribute("aria-label") === en.diff.nextFile)[0];
    const prevBtn = env.findAll((el) => el.tagName === "BUTTON" && el.getAttribute("aria-label") === en.diff.prevFile)[0];
    expect(prevBtn?.hasAttribute("disabled")).toBe(true);
    expect(nextBtn?.hasAttribute("disabled")).toBe(false);
    env.click(nextBtn);
    await flush();
    await flush();
    expect(env.findByTestId("loc-probe")?.textContent).toContain("file=src%2Fspa%2FApp.tsx");
    expect(env.container.textContent).toContain("2 / 2");
    const prevBtnAfter = env.findAll((el) => el.tagName === "BUTTON" && el.getAttribute("aria-label") === en.diff.prevFile)[0];
    const nextBtnAfter = env.findAll((el) => el.tagName === "BUTTON" && el.getAttribute("aria-label") === en.diff.nextFile)[0];
    expect(prevBtnAfter?.hasAttribute("disabled")).toBe(false);
    expect(nextBtnAfter?.hasAttribute("disabled")).toBe(true);

    // Refresh invalidates summary + file queries
    const beforeRefresh = apiMock.fetchEnvelope.mock.calls.length;
    const refreshBtn = env.findButton(en.diff.refresh);
    expect(refreshBtn).not.toBeNull();
    env.click(refreshBtn!);
    await flush();
    await flush();
    expect(apiMock.fetchEnvelope.mock.calls.length).toBeGreaterThan(beforeRefresh);
  });
});
