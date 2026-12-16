import { act, createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// F1-7: render tests need `open`/`query`/`selected`/`index` state forced open, so useState
// is stubbed to return fixed values in call order (same technique as FileSearch.test.tsx's
// single-useState override, extended to QuickOpen's four calls).
const harness = vi.hoisted(() => ({
  open: true,
  query: "test",
  selected: -1,
  index: {
    ok: true as const,
    data: [{ root: "repos" as const, rel: "src/test.ts", name: "test.ts" }],
    truncated: false,
    truncatedRoots: [],
    builtAt: "",
  } as unknown,
  callIndex: 0,
  passThroughState: false,
  ws: { selected: null as { root: "repos" | "vault"; rel: string; isDir: boolean } | null, scope: { kind: "all" } as { kind: "all" } | { kind: "repo"; name: string } | { kind: "vault" }, indexVersion: 0 },
}));

vi.mock("react", async (importOriginal) => {
  const actual = await importOriginal<typeof import("react")>();
  return {
    ...actual,
    useState: (initial: unknown) => {
      if (harness.passThroughState) return actual.useState(initial);
      const values = [harness.open, harness.query, harness.selected, harness.index];
      const i = harness.callIndex++;
      return i < values.length ? [values[i], vi.fn()] : actual.useState(initial);
    },
  };
});

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
}));

vi.mock("./ScopeChip", () => ({ ScopeChip: () => null }));
vi.mock("./FilesWorkspaceProvider", () => ({ useFilesTreeWorkspace: () => harness.ws }));

import { installTestDom } from "@/spa/testDom";
import { fuzzyScore, indexFetchUrl, quickOpenEmptyState, QuickOpen, rankHits, shouldApplyIndexFetch, type IndexHit } from "./QuickOpen";

type PendingIndexRequest = { url: string; signal?: AbortSignal; resolve: (body: unknown) => void };

function jsonFetchResponse(body: unknown, ok = true) {
  return { ok, status: ok ? 200 : 500, json: async () => body } as unknown as Response;
}

async function mountOpenQuickOpen(scope: { kind: "all" } | { kind: "repo"; name: string } | { kind: "vault" } = { kind: "repo", name: "proj" }) {
  harness.passThroughState = true;
  harness.ws = { selected: null, scope, indexVersion: 0 };
  const requests: PendingIndexRequest[] = [];
  vi.stubGlobal("fetch", vi.fn((input: string | URL | Request, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    return new Promise<Response>((resolve) => {
      requests.push({
        url,
        signal: init?.signal ?? undefined,
        resolve: (body) => resolve(jsonFetchResponse(body)),
      });
    });
  }));
  const dom = installTestDom();
  await dom.mountAsync(createElement(QuickOpen, {
    onOpenFilePinned: () => {}, activeFile: null, scopeOverride: null, onScopeChange: () => {},
  }));
  return { dom, requests };
}

async function pressKey(dom: ReturnType<typeof installTestDom>, key: string, opts: { metaKey?: boolean; target?: "document" | "element"; element?: Parameters<typeof dom.click>[0] } = {}) {
  const event = new dom.window.KeyboardEvent("keydown", { bubbles: true });
  Object.assign(event, { key, metaKey: Boolean(opts.metaKey), ctrlKey: false });
  const target = opts.element ?? dom.document;
  act(() => { target.dispatchEvent(event as never); });
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
}

async function typeQuery(dom: ReturnType<typeof installTestDom>, value: string) {
  const input = dom.findByTag("input")[0];
  await act(async () => {
    dom.document.activeElement = dom.document.body;
    input.dispatchEvent(new dom.window.Event("focusin", { bubbles: true }));
    input.value = value;
    input.dispatchEvent(new dom.window.Event("keyup", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
  return input;
}

async function settle() {
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
}


async function pressInputKey(dom: ReturnType<typeof installTestDom>, input: ReturnType<ReturnType<typeof installTestDom>["findByTag"]>[number], key: string) {
  const propsKey = Object.keys(input).find((entry) => entry.startsWith("__reactProps$"));
  if (!propsKey) throw new Error("input has no React props");
  const props = (input as unknown as Record<string, { onKeyDown?: (event: { key: string; preventDefault: () => void }) => void }>)[propsKey];
  await act(async () => {
    props.onKeyDown?.({ key, preventDefault: () => {} });
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

function resultButton(dom: ReturnType<typeof installTestDom>, name: string) {
  return dom.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes(name))[0] ?? null;
}

function render() {
  harness.callIndex = 0;
  return renderToStaticMarkup(createElement(QuickOpen, {
    onOpenFilePinned: () => {}, activeFile: null, scopeOverride: null, onScopeChange: () => {},
  }));
}

describe("fuzzyScore", () => {
  it("ranks exact > prefix > scattered subsequence > no match (null)", () => {
    const exact = fuzzyScore("editor.tsx", "editor.tsx")!;
    const prefix = fuzzyScore("edit", "editor.tsx")!;
    const scattered = fuzzyScore("edtr", "editor.tsx")!;
    expect(exact).toBeGreaterThan(prefix);
    expect(prefix).toBeGreaterThan(scattered);
    expect(scattered).not.toBeNull();
    expect(fuzzyScore("zzz", "editor.tsx")).toBeNull();
  });

  it("is case-insensitive", () => {
    expect(fuzzyScore("EDITOR", "editor.tsx")).not.toBeNull();
  });

  it("treats an empty query as a universal, lowest-effort match", () => {
    expect(fuzzyScore("", "anything")).toBe(0);
  });

  it("ranks an earlier substring match above a later one", () => {
    const early = fuzzyScore("edit", "src/edit/a.ts")!;
    const late = fuzzyScore("edit", "src/aaaaaa/edit.ts")!;
    expect(early).toBeGreaterThan(late);
  });

  it("fails a subsequence that isn't in order", () => {
    expect(fuzzyScore("tide", "editor.tsx")).toBeNull(); // t-i-d-e not a subsequence of editor.tsx
  });
});

describe("rankHits", () => {
  it("filters non-matches, sorts by score descending, caps the result at 50", () => {
    const hits: IndexHit[] = [
      { root: "repos", rel: "src/FileEditor.tsx", name: "FileEditor.tsx" },
      { root: "repos", rel: "src/nope.ts", name: "nope.ts" },
      { root: "repos", rel: "src/edit.ts", name: "edit.ts" },
    ];
    const ranked = rankHits("edit", hits);
    expect(ranked.map((h) => h.name)).toEqual(["edit.ts", "FileEditor.tsx"]);
  });

  it("caps at 50 results even with more matches available", () => {
    const hits: IndexHit[] = Array.from({ length: 80 }, (_, i) => ({
      root: "repos" as const, rel: `f${i}.ts`, name: `f${i}.ts`,
    }));
    expect(rankHits("f", hits)).toHaveLength(50);
  });
});

describe("quickOpenEmptyState (F3 error contract)", () => {
  const okIndex = { ok: true as const, data: [], truncated: false, truncatedRoots: [], builtAt: "" };
  const failedIndex = { ok: false as const, error: "unavailable" };

  it("is unavailable on a failed index, regardless of query", () => {
    expect(quickOpenEmptyState(failedIndex, "", 0)).toBe("unavailable");
    expect(quickOpenEmptyState(failedIndex, "abc", 0)).toBe("unavailable");
  });

  it("is noRecents for an empty query with no results and no index failure", () => {
    expect(quickOpenEmptyState(null, "", 0)).toBe("noRecents");
    expect(quickOpenEmptyState(okIndex, "", 0)).toBe("noRecents");
  });

  it("is noResults for a non-empty query with no results and no index failure", () => {
    expect(quickOpenEmptyState(null, "abc", 0)).toBe("noResults");
    expect(quickOpenEmptyState(okIndex, "abc", 0)).toBe("noResults");
  });

  it("is null whenever there are results, even with a failed index", () => {
    expect(quickOpenEmptyState(failedIndex, "abc", 3)).toBeNull();
    expect(quickOpenEmptyState(okIndex, "", 1)).toBeNull();
  });
});

describe("QuickOpen rows (FI-7)", () => {
  beforeEach(() => {
    harness.open = true;
    harness.query = "test";
    harness.selected = -1;
    harness.index = {
      ok: true,
      data: [{ root: "repos", rel: "src/test.ts", name: "test.ts" }],
      truncated: false,
      truncatedRoots: [],
      builtAt: "",
    };
  });

  it("splits a result row into a bold name and a dimmed parent path", () => {
    const html = render();
    expect(html).toContain('<span class="text-ink font-semibold">test.ts</span>');
    expect(html).toContain('<span class="text-muted"> repos/src/</span>');
    expect(html).not.toContain("repos/src/test.ts</button>");
  });

  it("shows a static keyboard-hint footer under the results", () => {
    const html = render();
    expect(html).toContain("quickOpenHint");
  });
});

describe("indexFetchUrl (spec §7)", () => {
  it("serializes each scope kind into the query string", () => {
    expect(indexFetchUrl({ kind: "all" })).toBe("/api/files/index?scope=all");
    expect(indexFetchUrl({ kind: "vault" })).toBe("/api/files/index?scope=vault");
    expect(indexFetchUrl({ kind: "repo", name: "jax-os" })).toBe("/api/files/index?scope=repo%3Ajax-os");
  });
  it("encodes a repo name containing reserved URL characters so the scope param round-trips (round-2 F4)", () => {
    const url = indexFetchUrl({ kind: "repo", name: "weird#&?%name" });
    // searchParams.get already percent-decodes; the raw value must round-trip byte-for-byte.
    expect(new URL(url, "http://127.0.0.1").searchParams.get("scope")).toBe("repo:weird#&?%name");
  });
});

describe("shouldApplyIndexFetch (round-2 F3 — stale-scope response guard)", () => {
  it("applies only the latest request's result; an older, later-resolving one is ignored, even if a scope is revisited (repeat seq still ties to its OWN request, never an earlier one)", () => {
    expect(shouldApplyIndexFetch(1, 1)).toBe(true);
    expect(shouldApplyIndexFetch(1, 2)).toBe(false); // scope changed again before request 1's response arrived
    expect(shouldApplyIndexFetch(2, 2)).toBe(true);
  });
});

describe("QuickOpen confirmed-change refresh (Task 5)", () => {
  afterEach(() => {
    harness.passThroughState = false;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("supersedes a held pre-write response on confirmed change without resetting query text or selection", async () => {
    const { dom, requests } = await mountOpenQuickOpen();
    await pressKey(dom, "k", { metaKey: true });
    expect(requests).toHaveLength(1);
    expect(requests[0].url).toBe("/api/files/index?scope=repo%3Aproj");
    await typeQuery(dom, "a");
    expect(dom.findByTag("input")[0].value).toBe("a");

    harness.ws = { ...harness.ws, indexVersion: 1 };
    dom.rerender(createElement(QuickOpen, { onOpenFilePinned: () => {}, activeFile: null, scopeOverride: null, onScopeChange: () => {} }));
    await settle();
    expect(requests).toHaveLength(2);
    expect(requests[0].signal?.aborted).toBe(true);
    requests[1].resolve({
      ok: true,
      data: [
        { root: "repos", rel: "proj/a1.ts", name: "a1.ts" },
        { root: "repos", rel: "proj/a2.ts", name: "a2.ts" },
      ],
      truncated: false, truncatedRoots: [], builtAt: "2",
    });
    await settle();
    expect(resultButton(dom, "a1.ts")).not.toBeNull();
    expect(resultButton(dom, "a2.ts")).not.toBeNull();
    expect(dom.findByTag("input")[0].value).toBe("a");

    const input = dom.findByTag("input")[0];
    await pressInputKey(dom, input, "ArrowDown");
    expect(resultButton(dom, "a2.ts")?.className).toContain("bg-brand");

    harness.ws = { ...harness.ws, indexVersion: 2 };
    dom.rerender(createElement(QuickOpen, { onOpenFilePinned: () => {}, activeFile: null, scopeOverride: null, onScopeChange: () => {} }));
    await settle();
    expect(requests).toHaveLength(3);
    requests[2].resolve({
      ok: true,
      data: [
        { root: "repos", rel: "proj/a1.ts", name: "a1.ts" },
        { root: "repos", rel: "proj/a2.ts", name: "a2.ts" },
        { root: "repos", rel: "proj/a3.ts", name: "a3.ts" },
      ],
      truncated: false, truncatedRoots: [], builtAt: "3",
    });
    await settle();
    expect(resultButton(dom, "a3.ts")).not.toBeNull();
    expect(dom.findByTag("input")[0].value).toBe("a");
    expect(resultButton(dom, "a2.ts")?.className).toContain("bg-brand");

    requests[0].resolve({
      ok: true,
      data: [{ root: "repos", rel: "proj/stale.ts", name: "stale.ts" }],
      truncated: false, truncatedRoots: [], builtAt: "1",
    });
    await settle();
    expect(resultButton(dom, "stale.ts")).toBeNull();
    expect(resultButton(dom, "a2.ts")?.className).toContain("bg-brand");
    dom.unmount();
  });

  it("aborts on close and fetches fresh current index only when reopened", async () => {
    const { dom, requests } = await mountOpenQuickOpen();
    await pressKey(dom, "k", { metaKey: true });
    expect(requests).toHaveLength(1);
    await pressKey(dom, "Escape");
    expect(dom.findByTag("input")).toHaveLength(0);
    expect(requests[0].signal?.aborted).toBe(true);

    harness.ws = { ...harness.ws, indexVersion: 1 };
    dom.rerender(createElement(QuickOpen, { onOpenFilePinned: () => {}, activeFile: null, scopeOverride: null, onScopeChange: () => {} }));
    await settle();
    expect(requests).toHaveLength(1);

    await pressKey(dom, "k", { metaKey: true });
    expect(requests).toHaveLength(2);
    requests[1].resolve({
      ok: true,
      data: [{ root: "repos", rel: "proj/reopened.ts", name: "reopened.ts" }],
      truncated: false, truncatedRoots: [], builtAt: "4",
    });
    await settle();
    expect(dom.findByTag("input")[0].value).toBe("");
    await typeQuery(dom, "reopened");
    expect(resultButton(dom, "reopened.ts")).not.toBeNull();
    dom.unmount();
  });

  it("resets and cancels on a scope swap, ignoring the old scope's late response", async () => {
    const { dom, requests } = await mountOpenQuickOpen({ kind: "repo", name: "proj" });
    await pressKey(dom, "k", { metaKey: true });
    await typeQuery(dom, "proj");
    expect(requests[0].url).toBe("/api/files/index?scope=repo%3Aproj");

    harness.ws = { ...harness.ws, scope: { kind: "repo", name: "other" } };
    dom.rerender(createElement(QuickOpen, { onOpenFilePinned: () => {}, activeFile: null, scopeOverride: null, onScopeChange: () => {} }));
    await settle();
    expect(requests).toHaveLength(2);
    expect(requests[1].url).toBe("/api/files/index?scope=repo%3Aother");
    expect(requests[0].signal?.aborted).toBe(true);
    expect(dom.findByTag("input")[0].value).toBe("");

    requests[1].resolve({
      ok: true,
      data: [{ root: "repos", rel: "other/current.ts", name: "current.ts" }],
      truncated: false, truncatedRoots: [], builtAt: "5",
    });
    await settle();
    await typeQuery(dom, "current");
    expect(resultButton(dom, "current.ts")).not.toBeNull();
    requests[0].resolve({
      ok: true,
      data: [{ root: "repos", rel: "proj/old.ts", name: "old.ts" }],
      truncated: false, truncatedRoots: [], builtAt: "0",
    });
    await settle();
    expect(resultButton(dom, "old.ts")).toBeNull();
    expect(resultButton(dom, "current.ts")).not.toBeNull();
    dom.unmount();
  });

  it("shows the unavailable warning on a refused index response while keeping the typed query", async () => {
    const { dom, requests } = await mountOpenQuickOpen();
    await pressKey(dom, "k", { metaKey: true });
    await typeQuery(dom, "needle");
    requests[0].resolve({ ok: false, error: "unavailable" });
    await settle();
    expect(dom.container.textContent).toContain("unavailable");
    expect(dom.findByTag("input")[0].value).toBe("needle");
    dom.unmount();
  });
});
