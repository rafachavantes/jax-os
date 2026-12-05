import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createElement } from "react";
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { installTestDom, type MountedHarness } from "@/spa/testDom";

vi.mock("use-intl", () => ({ useTranslations: () => (key: string) => key }));

vi.mock("@/components/files/FileTree", () => ({ FileTree: () => null }));
vi.mock("@/components/files/FileSearch", () => ({ FileSearch: () => null }));
vi.mock("@/components/files/FileEditor", () => ({ FileEditor: () => null }));
vi.mock("@/components/files/TabBar", () => ({ TabBar: () => null }));
vi.mock("@/components/files/QuickOpen", () => ({ QuickOpen: () => null }));
vi.mock("@/components/files/RepoSwitcher", () => ({ RepoSwitcher: () => null }));
vi.mock("@/components/files/MobileFileNav", () => ({ MobileFileNav: () => null }));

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

function WorkspaceProbe() {
  const ws = useFilesWorkspace();
  const active = ws.activeIdx !== null ? (ws.tabs[ws.activeIdx] ?? null) : null;
  return createElement(
    "div",
    null,
    createElement("span", { "data-testid": "active" }, active ? `${active.root}:${active.rel}:${active.pinned ? "pinned" : "preview"}` : ""),
    createElement("button", { "data-testid": "preview-a", onClick: () => ws.openFile("repos", "a.md") }, "preview-a"),
    createElement("button", { "data-testid": "pin-b", onClick: () => ws.openFilePinned("repos", "b.md") }, "pin-b"),
  );
}

function mountFiles(initialEntries: string[]): MountedHarness {
  dom = installTestDom();
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  dom.mount(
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
          createElement(WorkspaceProbe),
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
  return dom;
}

afterEach(() => {
  dom?.unmount();
  dom = null;
  vi.unstubAllGlobals();
});

describe("FilesPage URL sync on a real MemoryRouter", () => {
  it("pushes a pinned open, then Back restores the previous file URL and workspace state", () => {
    const env = mountFiles(["/files", "/files?root=repos&rel=a.md"]);

    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=a.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:a.md:pinned");

    env.click(env.findByTestId("pin-b")!);
    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=b.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:b.md:pinned");

    env.click(env.findByTestId("back")!);

    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=a.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:a.md:pinned");
  });

  it("replaces the entry for an in-place preview, so Back leaves Files instead of returning to the pre-action URL", () => {
    const env = mountFiles(["/", "/files"]);

    expect(env.findByTestId("url")?.textContent).toBe("/files");
    expect(env.findByTestId("active")?.textContent).toBe("");

    env.click(env.findByTestId("preview-a")!);
    expect(env.findByTestId("url")?.textContent).toBe("/files?root=repos&rel=a.md");
    expect(env.findByTestId("active")?.textContent).toBe("repos:a.md:preview");

    env.click(env.findByTestId("back")!);

    expect(env.findByTestId("url")?.textContent).toBe("/");
    expect(env.findByTestId("active")?.textContent).toBe("repos:a.md:preview");
  });
});
