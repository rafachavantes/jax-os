import { act, createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import en from "../../../messages/en-US.json";
import pt from "../../../messages/pt-BR.json";

vi.mock("use-intl", () => ({ useTranslations: () => (key: string, vars?: Record<string, unknown>) => (vars ? `${key}:${JSON.stringify(vars)}` : key) }));

// vi.hoisted, not a plain const — a vi.mock factory runs before any of this file's own top-level
// `const`s initialize, so the closure below must close over a binding vi.mock's own hoisting
// already guarantees exists (same fix as F2's route-test harness).
const { useQueryMock, useRealReactQuery } = vi.hoisted(() => ({
  useQueryMock: vi.fn(),
  useRealReactQuery: { current: false },
}));
vi.mock("@tanstack/react-query", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@tanstack/react-query")>();
  return {
    ...actual,
    useMutation: (...args: Parameters<typeof actual.useMutation>) => (
      useRealReactQuery.current
        ? actual.useMutation(...args)
        : ({ mutate: vi.fn(), mutateAsync: vi.fn(), isPending: false, isError: false, error: null })
    ),
    useQuery: (...args: Parameters<typeof actual.useQuery>) => (
      useRealReactQuery.current ? actual.useQuery(...args) : useQueryMock()
    ),
    useQueryClient: () => (
      useRealReactQuery.current
        ? actual.useQueryClient()
        : ({ invalidateQueries: vi.fn(), setQueryData: vi.fn(), getQueryData: () => undefined })
    ),
  };
});

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SETTINGS_QUERY_KEY } from "@/lib/settingsQuery";
import { installTestDom, type MountedHarness } from "@/spa/testDom";
import { buildGeneralSettingsPatch, GeneralSettingsSection, toggleSubscription } from "./GeneralSettingsSection";
import type { GeneralSettings } from "@/types/settings";

const BASE_SETTINGS: GeneralSettings = {
  ownerName: "", locale: "en-US", reposRoot: "/home/x/repos", vaultPath: null,
  monitoredUnits: { user: [], system: [] },
  integrations: { linear: false, ttyd: false, webhook: false,
    agents: { claude: false, codex: false, opencode: false, agy: false }, classifier: false, github: false, vault: false },
};
useQueryMock.mockReturnValue({ data: { ok: true, data: BASE_SETTINGS, webhookConfigured: false }, isLoading: false, isError: false });

describe("GeneralSettingsSection — fresh install (every toggle off)", () => {
  it("renders every integration row, all unchecked, discoverable even though off (spec: Geral's own toggles stay rendered)", () => {
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    for (const flag of ["linear", "ttyd", "agentClaude", "agentCodex", "agentOpenCode", "agentAgy", "classifier", "github", "vault"]) {
      expect(html).toContain(`data-integration="${flag}"`);
    }
    expect(html).not.toContain('aria-checked="true"'); // no toggle pre-checked on a fresh install
  });

  it("renders the owner/locale/paths/monitoring/notifications sections", () => {
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).toContain('name="ownerName"');
    expect(html).toContain('name="reposRoot"');
    expect(html).toContain('name="vaultPath"');
  });

  it("the notifications row keeps the webhook toggle editable AND shows a read-only missing status (F1)", () => {
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).toContain('data-integration="webhook"');
    expect(html).toContain('data-webhook-status="missing"');
    expect(html).not.toContain("NOTIFICATION_WEBHOOK"); // no URL/secret field anywhere (Non-goals)
  });
});

describe("GeneralSettingsSection — webhook env vars both set", () => {
  it("shows the configured status while the toggle stays independently editable", () => {
    useQueryMock.mockReturnValueOnce({ data: { ok: true, data: BASE_SETTINGS, webhookConfigured: true }, isLoading: false, isError: false });
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).toContain('data-webhook-status="configured"');
  });

  it("shows the env file status next to the webhook status", () => {
    useQueryMock.mockReturnValueOnce({
      data: { ok: true, data: BASE_SETTINGS, webhookConfigured: true, envFileState: "wrong-owner" },
      isLoading: false, isError: false,
    });
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).toContain('data-env-file-status="wrong-owner"');
  });
});

describe("GeneralSettingsSection — native credential status (diff review e52d9e6dc555 F3)", () => {
  it("shows configured/missing status for the three native credentials (F3)", () => {
    useQueryMock.mockReturnValueOnce({
      data: {
        ok: true, data: BASE_SETTINGS, webhookConfigured: false,
        credentialsConfigured: { claude: true, codex: false, opencodeGo: false },
      },
      isLoading: false, isError: false,
    });
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).toContain('data-credential-status="configured"'); // claude row
    expect(html).toContain('data-credential-status="missing"'); // codex + opencodeGo rows
  });
});

describe("GeneralSettingsSection — toggles render as switches", () => {
  it("uses role=switch (the app-wide toggle look), not a raw checkbox", () => {
    useQueryMock.mockReturnValueOnce({ data: { ok: true, data: BASE_SETTINGS, webhookConfigured: false }, isLoading: false, isError: false });
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).not.toContain('type="checkbox"');
    expect(html.match(/role="switch"/g)?.length).toBe(14); // 8 integration rows + webhook + agy + 4 meters
  });
});

describe("GeneralSettingsSection — settings-malformed", () => {
  it("renders the form backed by defaults plus a visible warning (repairable via Save)", () => {
    useQueryMock.mockReturnValueOnce({ data: { ok: false, error: "settings-malformed" }, isLoading: false, isError: false });
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).toContain('name="ownerName"');
    expect(html).toContain("general.settingsMalformed");
    // Save is enabled even with no local edits — no `disabled` HTML attribute on its <button>.
    expect(html).not.toMatch(/<button[^>]*\bdisabled\b(?!:)[^>]*>save</);
  });
});

describe("GeneralSettingsSection — Agents block", () => {
  it("renders the Agents heading + hint, four agent rows, and the separate experimental meters", () => {
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).toContain("general.agentsHeading");
    expect(html).toContain("general.agentsHint");
    expect(html.indexOf("general.agentsHeading")).toBeLessThan(html.indexOf("general.integrationsHeading"));
    for (const flag of ["agentClaude", "agentCodex", "agentOpenCode", "agentAgy"]) expect(html).toContain(`data-integration="${flag}"`);
    expect(html).toContain("general.subsHeading");
    for (const flag of ["subsClaude", "subsCodex", "subsOpenCode", "subsAgy"]) expect(html).toContain(`data-integration="${flag}"`);
  });

  it("checks the switch of an agent that is on", () => {
    useQueryMock.mockReturnValueOnce({
      data: { ok: true, data: { ...BASE_SETTINGS, integrations: { ...BASE_SETTINGS.integrations, agents: { claude: true, codex: false, opencode: false, agy: false } } }, webhookConfigured: false },
      isLoading: false, isError: false,
    });
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    const row = html.slice(html.indexOf('data-integration="agentClaude"'));
    expect(row.slice(0, row.indexOf("</div>"))).toContain('aria-checked="true"');
  });

  it("has the new agent + meter keys in both locales", () => {
    for (const m of [en, pt]) {
      for (const k of ["agentsHeading", "agentsHint", "agentClaudeLabel", "agentCodexLabel", "agentOpenCodeLabel", "agentAgyLabel", "meterConfiguredStatus", "meterMissingStatus", "subsHeading", "subsHint", "subsClaudeLabel", "subsCodexLabel", "subsOpenCodeLabel", "subsAgyLabel"]) {
        expect((m.tools.general as unknown as Record<string, string>)[k]).toBeTruthy();
      }
    }
  });
});

describe("GeneralSettingsSection — Antigravity agent row", () => {
  it("shows the Gemini meter credential status on the agy row", () => {
    useQueryMock.mockReturnValueOnce({
      data: {
        ok: true, data: BASE_SETTINGS, webhookConfigured: false,
        credentialsConfigured: { claude: false, codex: false, opencodeGo: false, agy: true },
      },
      isLoading: false, isError: false,
    });
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).toContain('data-integration="agentAgy"');
    expect(html.match(/role="switch"/g)?.length).toBe(14);
    const row = html.slice(html.indexOf('data-integration="agentAgy"'));
    expect(row.slice(0, row.indexOf("</div>"))).toContain('data-credential-status="configured"');
  });
});

describe("GeneralSettingsSection — settings-unreadable", () => {
  it("renders a refusal message with no form", () => {
    useQueryMock.mockReturnValueOnce({ data: { ok: false, error: "settings-unreadable" }, isLoading: false, isError: false });
    const html = renderToStaticMarkup(createElement(GeneralSettingsSection));
    expect(html).not.toContain('name="ownerName"');
    expect(html).toContain("general.settingsUnreadable");
  });
});

describe("GeneralSettingsSection — dirty-field PUT payloads", () => {
  const server: typeof BASE_SETTINGS = {
    ...BASE_SETTINGS,
    monitoredUnits: { user: ["a.service"], system: ["b.service"] },
    integrations: {
      ...BASE_SETTINGS.integrations,
      ttyd: false,
      agents: { claude: true, codex: false, opencode: true, agy: false },
    },
  };

  it("sends ONLY the edited monitoredUnits list", () => {
    const userOnly = { ...server, monitoredUnits: { ...server.monitoredUnits, user: ["c.service"] } };
    expect(buildGeneralSettingsPatch(userOnly, server, false)).toEqual({ monitoredUnits: { user: ["c.service"] } });
    const systemOnly = { ...server, monitoredUnits: { ...server.monitoredUnits, system: ["d.service"] } };
    expect(buildGeneralSettingsPatch(systemOnly, server, false)).toEqual({ monitoredUnits: { system: ["d.service"] } });
  });

  it("sends ONLY the changed integration flag and agent key", () => {
    const ttyd = { ...server, integrations: { ...server.integrations, ttyd: true } };
    expect(buildGeneralSettingsPatch(ttyd, server, false)).toEqual({ integrations: { ttyd: true } });
    const agent = { ...server, integrations: { ...server.integrations, agents: { ...server.integrations.agents, codex: true } } };
    expect(buildGeneralSettingsPatch(agent, server, false)).toEqual({ integrations: { agents: { codex: true } } });
  });

  it("toggling one quota meter sends only that provider, preserving the other inherited values", () => {
    expect(toggleSubscription(server.integrations, "claude")).toEqual({
      ...server.integrations,
      subscriptions: { claude: false, codex: false, opencodeGo: true, agy: false },
    });
    const current = { ...server, integrations: toggleSubscription(server.integrations, "agy") };
    expect(buildGeneralSettingsPatch(current, server, false)).toEqual({ integrations: { subscriptions: { agy: true } } });
  });

  it("a malformed repair sends all 6 TOP_KEYS", () => {
    const patch = buildGeneralSettingsPatch(BASE_SETTINGS, null, true);
    expect(Object.keys(patch).sort()).toEqual(["integrations", "locale", "monitoredUnits", "ownerName", "reposRoot", "vaultPath"]);
  });

  it("with explicit dirtySubs, emits ONLY providers explicitly toggled even when agents also changed", () => {
    const toggledAgent = {
      ...server,
      integrations: {
        ...server.integrations,
        agents: { ...server.integrations.agents, claude: false },
      },
    };
    const withSub = {
      ...toggledAgent,
      integrations: toggleSubscription(toggledAgent.integrations, "agy"),
    };
    expect(buildGeneralSettingsPatch(withSub, server, false, new Set(["agy"]))).toEqual({
      integrations: {
        agents: { claude: false },
        subscriptions: { agy: true },
      },
    });
  });
});

describe("GeneralSettingsSection — F2 concurrent cache refresh while draft is open", () => {
  let dom: MountedHarness | null = null;
  let activeQc: QueryClient | null = null;
  afterEach(async () => {
    useRealReactQuery.current = false;
    activeQc?.clear();
    activeQc = null;
    dom?.unmount();
    dom = null;
    await new Promise((resolve) => setTimeout(resolve, 0));
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("diffs against the opening draft baseline and never reverts concurrent cache updates or untouched subscriptions", async () => {
    useRealReactQuery.current = true;
    const initial: GeneralSettings = {
      ...BASE_SETTINGS,
      monitoredUnits: { user: ["a.service"], system: [] },
      integrations: {
        ...BASE_SETTINGS.integrations,
        ttyd: false,
        agents: { claude: true, codex: false, opencode: true, agy: false },
      },
    };
    const concurrent: GeneralSettings = {
      ...initial,
      monitoredUnits: { user: ["a.service", "concurrent.service"], system: [] },
      integrations: {
        ...initial.integrations,
        subscriptions: { claude: true, codex: true, opencodeGo: true, agy: false },
      },
    };
    const putBodies: unknown[] = [];
    vi.stubGlobal("fetch", vi.fn(async (_url: string, opts?: { method?: string; body?: string }) => {
      if (opts?.method === "PUT") {
        putBodies.push(JSON.parse(opts.body ?? "{}"));
        return {
          json: async () => ({
            ok: true,
            data: { ...concurrent, integrations: { ...concurrent.integrations, ttyd: true } },
            webhookConfigured: false,
            credentialsConfigured: { claude: false, codex: false, opencodeGo: false, agy: false },
            envFileState: "missing",
          }),
        };
      }
      return {
        json: async () => ({
          ok: true,
          data: { ...concurrent, integrations: { ...concurrent.integrations, ttyd: true } },
          webhookConfigured: false,
          credentialsConfigured: { claude: false, codex: false, opencodeGo: false, agy: false },
          envFileState: "missing",
        }),
      };
    }));

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    activeQc = qc;
    qc.setQueryData(SETTINGS_QUERY_KEY, {
      ok: true,
      data: initial,
      webhookConfigured: false,
      credentialsConfigured: { claude: false, codex: false, opencodeGo: false, agy: false },
      envFileState: "missing",
    });

    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(GeneralSettingsSection)));

    const ttydRow = dom.findAll((el) => el.getAttribute("data-integration") === "ttyd")[0];
    const ttydSwitch = ttydRow?.childNodes
      .flatMap((n) => (n instanceof dom!.window.Element ? [n, ...n.children] : []))
      .find((el) => el.getAttribute("role") === "switch");
    expect(ttydSwitch).toBeTruthy();
    dom.click(ttydSwitch!);

    // Simulate a concurrent save elsewhere updating monitoredUnits.user and subscriptions while draft is open.
    await act(async () => {
      qc.setQueryData(SETTINGS_QUERY_KEY, {
        ok: true,
        data: concurrent,
        webhookConfigured: false,
        credentialsConfigured: { claude: false, codex: false, opencodeGo: false, agy: false },
        envFileState: "missing",
      });
    });

    const saveBtn = dom.findButton("save");
    expect(saveBtn).toBeTruthy();
    await act(async () => {
      dom!.click(saveBtn!);
      await new Promise((resolve) => setTimeout(resolve, 0));
    });

    expect(putBodies).toEqual([{ integrations: { ttyd: true } }]);
  });

  it("F1: if a malformed file is repaired externally while a repair draft is open, Save sends ONLY edited fields", async () => {
    useRealReactQuery.current = true;
    const repaired: GeneralSettings = {
      ...BASE_SETTINGS,
      ownerName: "RepairedOwner",
      reposRoot: "/custom/repaired/repos",
      monitoredUnits: { user: ["repaired-user.service"], system: ["repaired-sys.service"] },
    };
    const putBodies: unknown[] = [];
    let getPayload: unknown = { ok: false, error: "settings-malformed" };
    vi.stubGlobal("fetch", vi.fn(async (_url: string, opts?: { method?: string; body?: string }) => {
      if (opts?.method === "PUT") {
        putBodies.push(JSON.parse(opts.body ?? "{}"));
        const saved = {
          ok: true,
          data: { ...repaired, ownerName: "EditedOwner" },
          webhookConfigured: false,
          credentialsConfigured: { claude: false, codex: false, opencodeGo: false, agy: false },
          envFileState: "missing",
        };
        getPayload = saved;
        return { json: async () => saved };
      }
      return { json: async () => getPayload };
    }));

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    activeQc = qc;
    // Mount against settings-malformed so the repair draft opens from DEFAULT_SETTINGS.
    qc.setQueryData(SETTINGS_QUERY_KEY, { ok: false, error: "settings-malformed" });

    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(GeneralSettingsSection)));
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });

    const ownerInput = dom.findAll((el) => el.tagName === "INPUT" && el.getAttribute("name") === "ownerName")[0];
    expect(ownerInput).toBeTruthy();
    await act(async () => {
      ownerInput!.dispatchEvent(new dom!.window.Event("focusin", { bubbles: true }));
      ownerInput!.value = "EditedOwner";
      ownerInput!.dispatchEvent(new dom!.window.Event("keyup", { bubbles: true }));
    });
    expect(ownerInput!.value).toBe("EditedOwner");
    expect(dom.container.textContent).toContain("dirtyState");

    // Simulate another session repairing settings.json with custom reposRoot & monitoredUnits.
    getPayload = {
      ok: true,
      data: repaired,
      webhookConfigured: false,
      credentialsConfigured: { claude: false, codex: false, opencodeGo: false, agy: false },
      envFileState: "missing",
    };
    await act(async () => {
      qc.setQueryData(SETTINGS_QUERY_KEY, getPayload);
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(dom.container.textContent).not.toContain("general.settingsMalformed");

    const saveBtn = dom.findButton("save");
    expect(saveBtn).toBeTruthy();
    await act(async () => {
      dom!.click(saveBtn!);
      await new Promise((resolve) => setTimeout(resolve, 0));
    });

    expect(putBodies).toEqual([{ ownerName: "EditedOwner" }]);
  });
});
