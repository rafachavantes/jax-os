import { act, createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));
const harness = vi.hoisted(() => ({ settings: undefined as unknown }));
const routerHarness = vi.hoisted(() => ({ hash: "", key: "0" }));
const queryHarness = vi.hoisted(() => ({
  calls: [] as { queryKey?: unknown[]; enabled?: unknown }[],
  invalidateQueries: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("react-router", () => ({
  useLocation: () => ({ hash: routerHarness.hash, key: routerHarness.key, pathname: "/settings", search: "", state: null }),
  Link: ({ to, children, ...rest }: { to: string; children?: unknown } & Record<string, unknown>) =>
    createElement("a", { href: to, ...rest }, children as never),
}));
vi.mock("@/components/NavList", () => ({ NavList: () => null }));
vi.mock("@tanstack/react-query", () => ({
  useMutation: () => ({ mutate: vi.fn(), mutateAsync: vi.fn(), isPending: false, isError: false, error: null }),

  useQuery: (opts?: { queryKey?: unknown[]; enabled?: unknown }) => {
    queryHarness.calls.push({ queryKey: opts?.queryKey, enabled: opts?.enabled });
    return {
      data: opts?.queryKey?.[0] === "settings" ? harness.settings : undefined,
      isError: false, dataUpdatedAt: 0, error: undefined,
    };
  },
  useQueryClient: () => ({
    getQueryData: () => undefined,
    setQueryData: vi.fn(),
    cancelQueries: vi.fn().mockResolvedValue(undefined),
    invalidateQueries: queryHarness.invalidateQueries,
    removeQueries: vi.fn(),
  }),
}));

import en from "../../../messages/en-US.json";
import pt from "../../../messages/pt-BR.json";
import { installTestDom } from "@/spa/testDom";
import { SETTINGS_QUERY_KEY, useGeneralSettings } from "@/lib/settingsQuery";
import { Sidebar } from "@/components/Sidebar";
import { AfkToggle } from "@/components/mission/AfkToggle";
import SettingsPage from "./page";

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("SettingsPage tabs", () => {
  it("keeps the mockup tab order and mounts every panel", () => {
    const html = renderToStaticMarkup(createElement(SettingsPage));
    const order = ["agents", "providers", "rules", "inventory"].map((id) => html.indexOf(`tools-tab-${id}`));
    expect(order.every((index) => index >= 0)).toBe(true);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
    for (const id of ["agents", "providers", "rules", "inventory"]) {
      expect(html).toContain(`id="tools-panel-${id}"`);
    }
  });

  it("keeps the tab strip horizontally scrollable at narrow widths", () => {
    const html = renderToStaticMarkup(createElement(SettingsPage));
    expect(html).toContain("overflow-x-auto");
    expect(html).toContain("min-[601px]:gap-[26px]");
  });

  it("renders a general tab button first, before agents", () => {
    const html = renderToStaticMarkup(createElement(SettingsPage));
    const generalIdx = html.indexOf('id="tools-tab-general"');
    const agentsIdx = html.indexOf('id="tools-tab-agents"');
    expect(generalIdx).toBeGreaterThan(-1);
    expect(generalIdx).toBeLessThan(agentsIdx);
  });

  it("renders the approved page heading, subtitle and tab icons", () => {
    const html = renderToStaticMarkup(createElement(SettingsPage));
    expect(html).toContain("heading");
    expect(html).toContain("headingSubtitle");
    for (const id of ["agents", "providers", "rules", "inventory"]) {
      expect(html).toContain(`tool-icon-${id}`);
    }
  });

  // The render mock above returns message KEYS, so the visible copy itself can only be checked
  // at the message files (this repo's convention for copy-only changes: mission.test.ts and the
  // tools sections' own tests import both locales' JSON the same way).
  it("shows the settings title/subtitle, not the stale agents-and-tools copy (visual fix)", () => {
    expect(en.tools.heading).toBe(en.title.tools);
    expect(en.tools.headingSubtitle).toBe(en.subtitle.tools);
    expect(pt.tools.heading).toBe(pt.title.tools);
    expect(pt.tools.headingSubtitle).toBe(pt.subtitle.tools);
    expect(en.tools.heading).not.toBe("Agents and tools");
    expect(pt.tools.heading).not.toBe("Agentes e ferramentas");
  });
});

const settingsWith = (opencode: boolean) => ({
  ok: true, webhookConfigured: false, envFileState: "ok",
  data: {
    ownerName: "", locale: "en-US", reposRoot: "/x", vaultPath: null, monitoredUnits: { user: [], system: [] },
    integrations: { linear: false, ttyd: false, webhook: false,
      agents: { claude: true, codex: true, opencode, agy: false }, classifier: false, github: false, vault: false },
  },
});

describe("SettingsPage — Updates section (MOA-550)", () => {
  it("mounts the updates section inside the general panel", () => {
    const html = renderToStaticMarkup(createElement(SettingsPage));
    expect(html).toContain('id="updates"');
    const panel = html.slice(html.indexOf('id="tools-panel-general"'), html.indexOf('id="tools-panel-agents"'));
    expect(panel).toContain('id="updates"');
  });

  it("switches to general and scrolls #updates once visible, re-scrolling on repeated clicks", async () => {
    routerHarness.hash = "";
    routerHarness.key = "0";
    harness.settings = undefined;
    const dom = installTestDom();
    dom.mount(createElement(SettingsPage));
    const rules = dom.findButton("tabs.rules");
    expect(rules).toBeTruthy();
    dom.click(rules!);

    const updatesEl = dom.document.getElementById("updates");
    expect(updatesEl).toBeTruthy();
    let hiddenWhenScrolled: string | null | undefined;
    const scrollSpy = vi.fn(() => {
      hiddenWhenScrolled = dom.document.getElementById("tools-panel-general")?.getAttribute("hidden") ?? null;
    });
    (updatesEl as unknown as { scrollIntoView: () => void }).scrollIntoView = scrollSpy;

    routerHarness.hash = "#updates";
    routerHarness.key = "1";
    dom.rerender(createElement(SettingsPage));
    await flush();
    expect(scrollSpy).toHaveBeenCalledTimes(1);
    expect(hiddenWhenScrolled).toBeNull();

    routerHarness.key = "2";
    dom.rerender(createElement(SettingsPage));
    await flush();
    expect(scrollSpy).toHaveBeenCalledTimes(2);

    dom.unmount();
    routerHarness.hash = "";
    routerHarness.key = "0";
  });
});

describe("SettingsPage — Providers tab follows OpenCode", () => {
  afterEach(() => { harness.settings = undefined; });
  it("OpenCode off: no providers tab button and no providers panel; the other tabs stay", () => {
    harness.settings = settingsWith(false);
    const html = renderToStaticMarkup(createElement(SettingsPage));
    expect(html).not.toContain('id="tools-tab-providers"');
    expect(html).not.toContain('id="tools-panel-providers"');
    for (const id of ["general", "agents", "rules", "inventory"]) expect(html).toContain(`id="tools-tab-${id}"`);
  });
  it("OpenCode on, or settings still unknown (fail open): the providers tab is there", () => {
    harness.settings = settingsWith(true);
    expect(renderToStaticMarkup(createElement(SettingsPage))).toContain('id="tools-tab-providers"');
    harness.settings = undefined;
    expect(renderToStaticMarkup(createElement(SettingsPage))).toContain('id="tools-tab-providers"');
  });
});


describe("SettingsPage — tab-owned reads and preserved drafts", () => {
  let dom: ReturnType<typeof installTestDom> | null = null;
  afterEach(() => {
    dom?.unmount();
    dom = null;
    harness.settings = undefined;
    queryHarness.calls.length = 0;
    queryHarness.invalidateQueries.mockClear();
    vi.unstubAllGlobals();
  });

  const lastEnabled = (match: (key: unknown[]) => boolean) => {
    const call = [...queryHarness.calls].reverse().find((entry) => Array.isArray(entry.queryKey) && match(entry.queryKey));
    return call?.enabled;
  };
  const byKey = (...prefix: unknown[]) => (key: unknown[]) =>
    prefix.every((part, index) => key[index] === part);

  it("enables only the active tab's observers, preserves the General draft and refreshes shared settings once per entry", async () => {
    harness.settings = settingsWith(true);
    dom = installTestDom();
    await dom.mountAsync(createElement(SettingsPage));
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });

    const expectTab = (active: { afk: boolean; agents: boolean; providers: boolean; rules: boolean; inventory: boolean; updates: boolean }) => {
      expect(lastEnabled(byKey("agent-settings"))).toBe(active.agents);
      expect(lastEnabled(byKey("opencode-providers"))).toBe(active.providers);
      expect(lastEnabled(byKey("workflow", "afk"))).toBe(active.afk);
      expect(lastEnabled(byKey("rules"))).toBe(active.rules);
      expect(lastEnabled(byKey("tools-inventory"))).toBe(active.inventory);
      expect(lastEnabled(byKey("updates"))).toBe(active.updates);
      // Shared general settings stay live for all tabs.
      expect(lastEnabled(byKey("settings"))).not.toBe(false);
    };

    expectTab({ afk: false, agents: false, providers: false, rules: false, inventory: false, updates: true });
    expect(queryHarness.invalidateQueries).toHaveBeenCalledTimes(1);
    expect(queryHarness.invalidateQueries).toHaveBeenCalledWith(
      { queryKey: SETTINGS_QUERY_KEY, exact: true },
      { cancelRefetch: false },
    );

    const ownerInput = dom.findAll((el) => el.tagName === "INPUT" && el.getAttribute("name") === "ownerName")[0];
    expect(ownerInput).toBeTruthy();
    await act(async () => {
      ownerInput.dispatchEvent(new dom!.window.Event("focusin", { bubbles: true }));
      ownerInput.value = "DraftOwner";
      ownerInput.dispatchEvent(new dom!.window.Event("input", { bubbles: true }));
      ownerInput.dispatchEvent(new dom!.window.Event("keyup", { bubbles: true }));
    });
    expect(ownerInput.value).toBe("DraftOwner");

    const go = async (tab: string) => {
      const button = dom!.findButton(`tabs.${tab}`);
      expect(button).toBeTruthy();
      dom!.click(button!);
      await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
    };

    await go("agents");
    expectTab({ afk: true, agents: true, providers: false, rules: false, inventory: false, updates: false });
    expect(queryHarness.invalidateQueries).toHaveBeenCalledTimes(1);

    await go("providers");
    expectTab({ afk: false, agents: false, providers: true, rules: false, inventory: false, updates: false });

    await go("rules");
    expectTab({ afk: false, agents: false, providers: false, rules: true, inventory: false, updates: false });

    await go("inventory");
    expectTab({ afk: false, agents: false, providers: false, rules: false, inventory: true, updates: false });

    await go("general");
    expectTab({ afk: false, agents: false, providers: false, rules: false, inventory: false, updates: true });
    expect(queryHarness.invalidateQueries).toHaveBeenCalledTimes(2);

    await go("general");
    expect(queryHarness.invalidateQueries).toHaveBeenCalledTimes(2);

    const restoredInput = dom.findAll((el) => el.tagName === "INPUT" && el.getAttribute("name") === "ownerName")[0];
    expect(restoredInput.value).toBe("DraftOwner");
  });
});

describe("Shell consumers stay live independently of the active Settings tab", () => {
  afterEach(() => {
    queryHarness.calls.length = 0;
    harness.settings = undefined;
  });

  it("keeps general settings, the AFK toggle and the Sidebar update indicator observers enabled", () => {
    queryHarness.calls.length = 0;
    harness.settings = settingsWith(true);
    function GeneralProbe() {
      useGeneralSettings();
      return null;
    }
    renderToStaticMarkup(createElement(GeneralProbe));
    const settingsCall = queryHarness.calls.find((c) => Array.isArray(c.queryKey) && c.queryKey.length === 1 && c.queryKey[0] === "settings");
    expect(settingsCall).toBeDefined();
    expect(settingsCall?.enabled).not.toBe(false);

    queryHarness.calls.length = 0;
    renderToStaticMarkup(createElement(AfkToggle));
    const afkCall = queryHarness.calls.find((c) => Array.isArray(c.queryKey) && c.queryKey[0] === "workflow" && c.queryKey[1] === "afk");
    expect(afkCall).toBeDefined();
    expect(afkCall?.enabled).not.toBe(false);

    queryHarness.calls.length = 0;
    renderToStaticMarkup(createElement(Sidebar, { mode: "expanded", onToggle: () => {} }));
    const updatesCall = queryHarness.calls.find((c) => Array.isArray(c.queryKey) && c.queryKey[0] === "updates");
    expect(updatesCall).toBeDefined();
    expect(updatesCall?.enabled).not.toBe(false);
  });
});
