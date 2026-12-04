import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import en from "../../messages/en-US.json";
import pt from "../../messages/pt-BR.json";

const pages = vi.hoisted(() => {
  const stub = (testid: string) => async () => {
    const { createElement } = await import("react");
    return { default: () => createElement("div", { "data-testid": testid }) };
  };
  return {
    home: stub("route-home"),
    kanban: stub("route-kanban"),
    tmux: stub("route-tmux"),
    executions: stub("route-executions"),
    files: stub("route-files"),
    tokens: stub("route-tokens"),
    health: stub("route-health"),
    audit: stub("route-audit"),
    settings: stub("route-settings"),
  };
});

vi.mock("@/app/page", pages.home);
vi.mock("@/app/kanban/page", pages.kanban);
vi.mock("@/app/tmux/page", pages.tmux);
vi.mock("@/app/executions/page", pages.executions);
vi.mock("@/app/files/page", pages.files);
vi.mock("@/app/tokens/page", pages.tokens);
vi.mock("@/app/health/page", pages.health);
vi.mock("@/app/audit/page", pages.audit);
vi.mock("@/app/settings/page", pages.settings);

vi.mock("next/navigation", () => ({
  usePathname: () => "/",
  useSearchParams: () => new URLSearchParams(),
  useRouter: () => ({
    push() {},
    replace() {},
    back() {},
    forward() {},
    prefetch() {},
    refresh() {},
  }),
}));

vi.mock("next/link", async () => {
  const { createElement } = await import("react");
  return {
    default: ({ href, children }: { href: unknown; children?: unknown }) =>
      createElement("a", { href: typeof href === "string" ? href : "#" }, children as never),
  };
});

vi.mock("next/dynamic", () => ({ default: () => () => null }));

const harness = vi.hoisted(() => ({
  settings: undefined as unknown,
}));

vi.mock("@/lib/settingsQuery", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/settingsQuery")>();
  return { ...actual, useGeneralSettings: () => ({ data: harness.settings }) };
});

import { AppContent, applyLocaleSwitch, settingsLocaleFor } from "./App";

type FakeStorage = {
  data: Map<string, string>;
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
};

function memoryStorage(initial: Record<string, string> = {}): FakeStorage {
  const data = new Map(Object.entries(initial));
  return {
    data,
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => {
      data.set(key, value);
    },
  };
}

function installBrowser(storage: FakeStorage, cookie = "") {
  const documentElement = { lang: "", dataset: {} as Record<string, string> };
  const doc = {
    cookie,
    documentElement,
  };
  const win = {
    localStorage: storage,
    location: { pathname: "/", search: "" },
    history: { pushState() {}, replaceState() {} },
    addEventListener() {},
    removeEventListener() {},
  };
  vi.stubGlobal("window", win);
  vi.stubGlobal("document", doc);
  return documentElement;
}

function renderAt(path: string) {
  return renderToStaticMarkup(
    createElement(MemoryRouter, { initialEntries: [path] }, createElement(AppContent)),
  );
}

beforeEach(() => {
  harness.settings = undefined;
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("AppContent first render", () => {
  it("initializes ThemeToggle and Sidebar from persisted localStorage", () => {
    installBrowser(memoryStorage({ "jax-os.theme": "light", "jax-os.sidebar": "collapsed" }));
    const html = renderAt("/kanban");
    expect(html).toContain("lucide-moon");
    expect(html).not.toContain("Work Cockpit");
  });

  it("falls back to the cookies when localStorage is empty, and migrates them", () => {
    const storage = memoryStorage();
    installBrowser(storage, "theme=light; sidebar=collapsed");
    const html = renderAt("/kanban");
    expect(html).toContain("lucide-moon");
    expect(html).not.toContain("Work Cockpit");
    expect(storage.data.get("jax-os.theme")).toBe("light");
    expect(storage.data.get("jax-os.sidebar")).toBe("collapsed");
  });

  it("defaults to dark + expanded with no stored preferences", () => {
    installBrowser(memoryStorage());
    const html = renderAt("/kanban");
    expect(html).toContain("lucide-sun");
    expect(html).toContain(en.shell.tagline);
  });
});

describe("locale switching", () => {
  it("renders the stored pt-BR locale immediately", () => {
    installBrowser(memoryStorage({ "jax-os.locale": "pt-BR" }));
    const html = renderAt("/kanban");
    expect(html).toContain(pt.shell.skipToContent);
  });

  it("applyLocaleSwitch updates the explicit locale state and documentElement.lang with no reload", () => {
    const setExplicitLocale = vi.fn();
    const documentElement = { lang: "en-US" };
    applyLocaleSwitch("pt-BR", { setExplicitLocale, documentElement });
    expect(setExplicitLocale).toHaveBeenCalledWith("pt-BR");
    expect(documentElement.lang).toBe("pt-BR");
  });

  it("adopts a valid settings.locale only while no explicit locale is set", () => {
    const result = (locale: string) => ({ ok: true as const, data: { locale } }) as never;
    expect(settingsLocaleFor(undefined, result("pt-BR"))).toBe("pt-BR");
    expect(settingsLocaleFor("en-US", result("pt-BR"))).toBeUndefined();
    expect(settingsLocaleFor(undefined, { ok: false, error: "settings-malformed" })).toBeUndefined();
    expect(settingsLocaleFor(undefined, undefined)).toBeUndefined();
  });
});

describe("SettingsErrorBanner", () => {
  it("renders the warning on a malformed settings payload", () => {
    installBrowser(memoryStorage());
    harness.settings = { ok: false, error: "settings-malformed" };
    expect(renderAt("/kanban")).toContain(en.settings.malformed);
  });

  it("renders nothing on an unrecognized error string", () => {
    installBrowser(memoryStorage());
    harness.settings = { ok: false, error: "network-error" };
    const html = renderAt("/kanban");
    expect(html).not.toContain(en.settings.malformed);
    expect(html).not.toContain(en.settings.unreadable);
  });
});

describe("route wiring", () => {
  it.each([
    ["/", "route-home"],
    ["/kanban", "route-kanban"],
    ["/tmux", "route-tmux"],
    ["/executions", "route-executions"],
    ["/files", "route-files"],
    ["/tokens", "route-tokens"],
    ["/health", "route-health"],
    ["/audit", "route-audit"],
    ["/settings", "route-settings"],
  ])("renders %s", (path, testid) => {
    installBrowser(memoryStorage());
    expect(renderAt(path)).toContain(`data-testid="${testid}"`);
  });

  it("renders the localized 404 with a link home for an unknown path", () => {
    installBrowser(memoryStorage());
    const html = renderAt("/no-such-route");
    expect(html).toContain(en.shell.notFoundTitle);
    expect(html).toContain(en.shell.notFoundBack);
    expect(html).toContain('href="/"');
  });

  it("NotFoundPage renders in the active locale", () => {
    installBrowser(memoryStorage({ "jax-os.locale": "pt-BR" }));
    const html = renderAt("/no-such-route");
    expect(html).toContain(pt.shell.notFoundTitle);
    expect(html).toContain(pt.shell.notFoundBack);
  });
});
