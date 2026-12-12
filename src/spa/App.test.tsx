import { createElement } from "react";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import en from "../../messages/en-US.json";
import pt from "../../messages/pt-BR.json";
import { installTestDom, type MountedHarness } from "./testDom";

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
    executionsDiff: stub("route-executions-diff"),
    executionsOutput: stub("route-executions-output"),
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
vi.mock("@/features/diff/ExecutionDiffPage", pages.executionsDiff);
vi.mock("@/features/output/ExecutionOutputPage", pages.executionsOutput);
vi.mock("@/app/files/page", pages.files);
vi.mock("@/app/tokens/page", pages.tokens);
vi.mock("@/app/health/page", pages.health);
vi.mock("@/app/audit/page", pages.audit);
vi.mock("@/app/settings/page", pages.settings);

const harness = vi.hoisted(() => ({
  settings: undefined as unknown,
}));

vi.mock("@/lib/settingsQuery", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/settingsQuery")>();
  return { ...actual, useGeneralSettings: () => ({ data: harness.settings }) };
});

vi.mock("@/lib/useMission", () => ({
  useMission: () => ({ data: undefined }),
}));

vi.mock("@/lib/useTokensApi", () => ({
  useTokensApi: () => ({ data: undefined }),
}));

vi.mock("@/lib/updatesQuery", () => ({
  useUpdates: () => ({ data: undefined }),
  useCheckUpdatesMutation: () => ({ mutate: () => {}, isPending: false }),
}));

vi.mock("@/components/mission/AfkToggle", () => ({
  AfkToggle: () => null,
}));

import { AppContent, settingsLocaleFor } from "./App";

let dom: MountedHarness | null = null;

function mountApp(
  path: string,
  options: { storage?: Record<string, string>; cookie?: string } = {},
): MountedHarness {
  dom = installTestDom({ storage: options.storage, cookie: options.cookie });
  dom.mount(createElement(MemoryRouter, { initialEntries: [path] }, createElement(AppContent)));
  return dom;
}

function hasSvgClass(env: MountedHarness, token: string): boolean {
  return env.findAll((el) => el.tagName.toLowerCase() === "svg" && el.className.includes(token)).length > 0;
}

beforeEach(() => {
  harness.settings = undefined;
});

afterEach(() => {
  dom?.unmount();
  dom = null;
  vi.unstubAllGlobals();
});

describe("AppContent first render", () => {
  it("initializes ThemeToggle and Sidebar from persisted localStorage", () => {
    const env = mountApp("/kanban", {
      storage: { "jax-os.theme": "light", "jax-os.sidebar": "collapsed" },
    });
    expect(hasSvgClass(env, "lucide-moon")).toBe(true);
    expect(env.container.textContent).not.toContain(en.shell.tagline);
  });

  it("falls back to the cookies when localStorage is empty, and migrates them", () => {
    const env = mountApp("/kanban", { cookie: "theme=light; sidebar=collapsed" });
    expect(hasSvgClass(env, "lucide-moon")).toBe(true);
    expect(env.container.textContent).not.toContain(en.shell.tagline);
    expect(env.storage.data.get("jax-os.theme")).toBe("light");
    expect(env.storage.data.get("jax-os.sidebar")).toBe("collapsed");
  });

  it("defaults to dark + expanded with no stored preferences", () => {
    const env = mountApp("/kanban");
    expect(hasSvgClass(env, "lucide-sun")).toBe(true);
    expect(env.container.textContent).toContain(en.shell.tagline);
  });
});

describe("locale switching (mounted)", () => {
  it("renders the stored pt-BR locale immediately and mirrors documentElement.lang", () => {
    const env = mountApp("/kanban", { storage: { "jax-os.locale": "pt-BR" } });
    expect(env.container.textContent).toContain(pt.shell.skipToContent);
    expect(env.document.documentElement.lang).toBe("pt-BR");
  });

  it("clicking PT and EN in LanguageSelector updates rendered text and documentElement.lang reactively", () => {
    const env = mountApp("/kanban");
    expect(env.container.textContent).toContain(en.shell.skipToContent);
    expect(env.container.textContent).toContain(en.shell.tagline);
    expect(env.document.documentElement.lang).toBe("en-US");

    const ptButton = env.findButton("PT");
    expect(ptButton).not.toBeNull();
    env.click(ptButton!);

    expect(env.container.textContent).toContain(pt.shell.skipToContent);
    expect(env.container.textContent).toContain(pt.shell.tagline);
    expect(env.document.documentElement.lang).toBe("pt-BR");
    expect(env.storage.data.get("jax-os.locale")).toBe("pt-BR");
    expect(env.document.cookie).toContain("locale=pt-BR");

    const enButton = env.findButton("EN");
    expect(enButton).not.toBeNull();
    env.click(enButton!);

    expect(env.container.textContent).toContain(en.shell.skipToContent);
    expect(env.container.textContent).toContain(en.shell.tagline);
    expect(env.document.documentElement.lang).toBe("en-US");
    expect(env.storage.data.get("jax-os.locale")).toBe("en-US");
  });

  it("a fresh AppContent remount reads the persisted preference and restores the selected locale", () => {
    const env = mountApp("/kanban");
    env.click(env.findButton("PT")!);
    expect(env.storage.data.get("jax-os.locale")).toBe("pt-BR");
    expect(env.document.cookie).toContain("locale=pt-BR");

    // Simulate a reload: fresh mount, same persisted storage.
    env.unmount();
    env.mount(createElement(MemoryRouter, { initialEntries: ["/kanban"] }, createElement(AppContent)));

    expect(env.container.textContent).toContain(pt.shell.skipToContent);
    expect(env.document.documentElement.lang).toBe("pt-BR");
    expect(env.findButton("PT")).not.toBeNull();
  });

  it("SettingsLocaleSync adopts settings.locale while explicit locale is unset and never overrides an explicit choice", () => {
    const env = mountApp("/kanban");
    expect(env.container.textContent).toContain(en.shell.skipToContent);
    expect(env.document.documentElement.lang).toBe("en-US");

    harness.settings = {
      ok: true,
      data: {
        ownerName: "Owner",
        locale: "pt-BR",
        reposRoot: "/tmp/repos",
        vaultPath: null,
        monitoredUnits: { user: [], system: [] },
        integrations: {
          linear: false,
          ttyd: false,
          webhook: false,
          agents: { claude: true, codex: true, opencode: false, agy: false },
          classifier: false,
          github: false,
          vault: false,
        },
      },
    };
    env.rerender(createElement(MemoryRouter, { initialEntries: ["/kanban"] }, createElement(AppContent)));

    expect(env.container.textContent).toContain(pt.shell.skipToContent);
    expect(env.document.documentElement.lang).toBe("pt-BR");

    // Once the user picks EN explicitly, settings.locale must not pull it back to pt-BR.
    env.click(env.findButton("EN")!);
    expect(env.container.textContent).toContain(en.shell.skipToContent);
    expect(env.document.documentElement.lang).toBe("en-US");

    env.rerender(createElement(MemoryRouter, { initialEntries: ["/kanban"] }, createElement(AppContent)));
    expect(env.container.textContent).toContain(en.shell.skipToContent);
    expect(env.document.documentElement.lang).toBe("en-US");
  });

  it("settingsLocaleFor ignores malformed or missing payloads", () => {
    const result = (locale: string) => ({ ok: true as const, data: { locale } }) as never;
    expect(settingsLocaleFor(undefined, result("pt-BR"))).toBe("pt-BR");
    expect(settingsLocaleFor("en-US", result("pt-BR"))).toBeUndefined();
    expect(settingsLocaleFor(undefined, { ok: false, error: "settings-malformed" })).toBeUndefined();
    expect(settingsLocaleFor(undefined, undefined)).toBeUndefined();
  });
});

describe("SettingsErrorBanner", () => {
  it("renders the warning on a malformed settings payload", () => {
    harness.settings = { ok: false, error: "settings-malformed" };
    const env = mountApp("/kanban");
    expect(env.container.textContent).toContain(en.settings.malformed);
  });

  it("renders nothing on an unrecognized error string", () => {
    harness.settings = { ok: false, error: "network-error" };
    const env = mountApp("/kanban");
    expect(env.container.textContent).not.toContain(en.settings.malformed);
    expect(env.container.textContent).not.toContain(en.settings.unreadable);
  });
});

describe("route wiring", () => {
  it.each([
    ["/", "route-home"],
    ["/kanban", "route-kanban"],
    ["/tmux", "route-tmux"],
    ["/executions", "route-executions"],
    ["/executions/diff", "route-executions-diff"],
    ["/executions/output", "route-executions-output"],
    ["/files", "route-files"],
    ["/tokens", "route-tokens"],
    ["/health", "route-health"],
    ["/audit", "route-audit"],
    ["/settings", "route-settings"],
  ])("renders %s", (path, testid) => {
    const env = mountApp(path);
    expect(env.findByTestId(testid)).not.toBeNull();
  });

  it("renders the localized 404 with a link home for an unknown path", () => {
    const env = mountApp("/no-such-route");
    expect(env.container.textContent).toContain(en.shell.notFoundTitle);
    expect(env.container.textContent).toContain(en.shell.notFoundBack);
    expect(env.findAll((el) => el.tagName === "A" && el.getAttribute("href") === "/").length).toBeGreaterThan(0);
  });

  it("NotFoundPage renders in the active locale", () => {
    const env = mountApp("/no-such-route", { storage: { "jax-os.locale": "pt-BR" } });
    expect(env.container.textContent).toContain(pt.shell.notFoundTitle);
    expect(env.container.textContent).toContain(pt.shell.notFoundBack);
  });
});
