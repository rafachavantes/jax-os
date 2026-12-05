import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, createElement } from "react";
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FakeEvent, installTestDom, type MountedHarness } from "@/spa/testDom";
import { RECENTS_KEY } from "@/lib/filesState";

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));

vi.mock("@/features/files/MonacoEditors", () => ({
  MonacoEditor: () => null,
  MonacoDiffViewer: () => null,
}));

import FilesPage from "./page";
import { FilesWorkspaceProvider, useFilesWorkspace } from "@/components/files/FilesWorkspaceProvider";

let dom: MountedHarness | null = null;

function LocationProbe() {
  const location = useLocation();
  const navigate = useNavigate();
  return createElement(
    "div",
    null,
    createElement("span", { "data-testid": "url" }, `${location.pathname}${location.search}`),
    createElement("button", { "data-testid": "back", onClick: () => navigate(-1) }, "back"),
  );
}

function ActiveProbe() {
  const ws = useFilesWorkspace();
  const active = ws.activeIdx !== null ? (ws.tabs[ws.activeIdx] ?? null) : null;
  return createElement(
    "span",
    { "data-testid": "active" },
    active ? `${active.root}:${active.rel}:${active.pinned ? "pinned" : "preview"}` : "",
  );
}

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

function stubFilesApi(): void {
  vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
    cb(0);
    return 1;
  });
  vi.stubGlobal("fetch", vi.fn(async (input: string | URL | Request) => {
    const raw = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const url = new URL(raw, "http://localhost:3101");
    if (url.pathname === "/api/settings/general") {
      return jsonResponse({
        ok: true,
        data: {
          ownerName: "Owner",
          locale: "en-US",
          reposRoot: "/repos",
          vaultPath: "",
          monitoredUnits: [],
          integrations: { linear: false, github: false, webhook: false, classifier: false },
          agents: { claude: true, codex: true, opencode: true, agy: true },
        },
      });
    }
    if (url.pathname === "/api/files/tree") {
      const root = url.searchParams.get("root") ?? "repos";
      const rel = url.searchParams.get("rel") ?? "";
      if (root === "repos" && rel === "") {
        return jsonResponse({
          ok: true,
          data: {
            root: "repos",
            rel: "",
            dirs: [{ name: "demo", mtime: "2026-01-01T00:00:00.000Z" }],
            files: [],
          },
        });
      }
      if (root === "repos" && rel === "demo") {
        return jsonResponse({
          ok: true,
          data: {
            root: "repos",
            rel: "demo",
            dirs: [],
            files: [
              { name: "a.md", size: 12, mtime: "2026-01-01T00:00:00.000Z" },
              { name: "b.md", size: 14, mtime: "2026-01-01T00:00:00.000Z" },
            ],
          },
        });
      }
      return jsonResponse({ ok: true, data: { root, rel, dirs: [], files: [] } });
    }
    if (url.pathname === "/api/files/index") {
      return jsonResponse({
        ok: true,
        data: [
          { root: "repos", rel: "demo/a.md", name: "a.md" },
          { root: "repos", rel: "demo/b.md", name: "b.md" },
        ],
        truncated: false,
        truncatedRoots: [],
        builtAt: "2026-01-01T00:00:00.000Z",
      });
    }
    if (url.pathname === "/api/files/read") {
      const root = url.searchParams.get("root") ?? "repos";
      const rel = url.searchParams.get("rel") ?? "";
      return jsonResponse({
        ok: true,
        data: {
          root,
          rel,
          content: `# ${rel}\n`,
          hash: `hash-${rel}`,
          binary: false,
          size: rel.length + 3,
          mtime: "2026-01-01T00:00:00.000Z",
        },
      });
    }
    return jsonResponse({ ok: false, error: `unhandled ${url.pathname}` });
  }));
}

let activeClient: QueryClient | null = null;

async function flush(): Promise<void> {
  await act(async () => {
    await Promise.resolve();
    await new Promise((r) => setTimeout(r, 0));
  });
}

async function waitForValue<T>(probe: () => T | null | undefined, timeoutMs = 1500): Promise<T> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const value = probe();
    if (value !== null && value !== undefined) return value;
    await act(async () => {
      await new Promise((r) => setTimeout(r, 10));
    });
  }
  const final = probe();
  if (final !== null && final !== undefined) return final;
  throw new Error("timed out waiting for expected element");
}

async function mountFiles(initialEntries: string[], storage: Record<string, string> = {}): Promise<MountedHarness> {
  dom = installTestDom({ storage });
  stubFilesApi();
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  activeClient = client;
  await dom.mountAsync(
    createElement(
      QueryClientProvider,
      { client },
      createElement(
        FilesWorkspaceProvider,
        null,
        createElement(
          MemoryRouter,
          { initialEntries },
          createElement(LocationProbe),
          createElement(ActiveProbe),
          createElement(
            Routes,
            null,
            createElement(Route, { path: "/", element: createElement("div", null, "home") }),
            createElement(Route, { path: "/files", element: createElement(FilesPage) }),
          ),
        ),
      ),
    ),
  );
  await flush();
  return dom;
}

afterEach(async () => {
  if (activeClient) {
    activeClient.cancelQueries();
    activeClient.clear();
    activeClient = null;
  }
  await flush();
  dom?.unmount();
  dom = null;
  vi.unstubAllGlobals();
});

describe("FilesPage URL sync on a real MemoryRouter with production controls", () => {
  it("pushes a pinned open via QuickOpen and TabBar switch, then Back restores previous file URL and workspace state", async () => {
    const env = await mountFiles(["/files", "/files?root=repos&rel=demo/a.md"], {
      [RECENTS_KEY]: JSON.stringify([{ root: "repos", rel: "demo/b.md" }]),
    });

    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=demo/a.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:demo/a.md:pinned");

    // Trigger QuickOpen via Ctrl+K on document.
    const keydown = Object.assign(new FakeEvent("keydown", { bubbles: true, cancelable: true }), {
      key: "k",
      ctrlKey: true,
      metaKey: false,
    });
    act(() => {
      env.document.dispatchEvent(keydown);
    });
    await flush();

    const quickOpenDialog = await waitForValue(
      () => env.findAll((el) => el.getAttribute("role") === "dialog" && el.getAttribute("aria-label") === "quickOpenLabel")[0],
    );
    const bResult = await waitForValue(
      () => env.findAll((el) => el.tagName === "BUTTON" && quickOpenDialog.contains(el) && el.textContent.includes("b.md"))[0],
    );

    env.click(bResult);
    await flush();

    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=demo%2Fb.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:demo/b.md:pinned");

    // Back restores demo/a.md and its active tab state.
    env.click(env.findByTestId("back")!);
    await flush();

    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=demo/a.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:demo/a.md:pinned");

    // Switching back to b.md via the real TabBar button pushes again; Back restores a.md.
    const bTab = env.findButton("b.md");
    expect(bTab).not.toBeNull();
    env.click(bTab!);
    await flush();

    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=demo%2Fb.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:demo/b.md:pinned");

    env.click(env.findByTestId("back")!);
    await flush();

    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=demo/a.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:demo/a.md:pinned");
  });

  it("replaces the entry for an in-place preview opened through the production file list, so Back leaves Files", async () => {
    const env = await mountFiles(["/", "/files"]);

    expect(env.findByTestId("url")?.textContent).toBe("/files");
    expect(env.findByTestId("active")?.textContent).toBe("");

    // Pick the "demo" repo using the real scope button rendered from /api/files/tree.
    const demoButton = await waitForValue(() => env.findButton("demo"));
    env.click(demoButton);

    // Click "a.md" in the real file list to open a preview tab (replace, not push).
    const fileButton = await waitForValue(
      () => env.findAll((el) => el.tagName === "BUTTON" && el.textContent.includes("a.md"))[0],
    );
    env.click(fileButton);
    await flush();

    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=demo%2Fa.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:demo/a.md:preview");

    env.click(env.findByTestId("back")!);
    await flush();

    expect(env.findByTestId("url")?.textContent).toBe("/");
    expect(env.findByTestId("active")?.textContent).toBe("repos:demo/a.md:preview");
  });
});
