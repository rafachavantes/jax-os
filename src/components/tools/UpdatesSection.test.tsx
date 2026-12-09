import { act, createElement } from "react";
import { MemoryRouter } from "react-router";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { installTestDom, type MountedHarness } from "@/spa/testDom";
import { UPDATES_QUERY_KEY } from "@/lib/updatesQuery";
import { useUpdateGeneralSettingsMutation } from "@/lib/settingsQuery";
import { Sidebar } from "@/components/Sidebar";
import en from "../../../messages/en-US.json";
import { UpdatesSection } from "./UpdatesSection";

vi.mock("use-intl", () => ({
  useTranslations: () => (key: string) => key,
  useLocale: () => "en-US",
}));
vi.mock("@/components/NavList", () => ({ NavList: () => null }));

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

const makeSnapshot = (updatesAvailable: number, agents: unknown[] = []) => ({
  checkedAt: "2026-12-08T12:00:00Z",
  throttled: false,
  updatesAvailable,
  jaxos: {
    id: "jaxos", label: "Jax OS", currentVersion: "0.1.0", latestVersion: "0.2.0",
    status: "update_available", updateCommand: "jaxos update",
    releaseUrl: "https://github.com/rafachavantes/jax-os/releases/tag/v0.2.0", error: null,
  },
  agents,
});

const claudeItem = {
  id: "claude", label: "Claude Code", currentVersion: "2.1.339", latestVersion: "2.1.339",
  status: "up_to_date", updateCommand: "claude update", releaseUrl: null, error: null,
};

type Deferred<T> = { promise: Promise<T>; resolve: (value: T) => void; reject: (error: unknown) => void };
function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function jsonResponse(value: unknown) {
  return { ok: true, json: async () => value };
}

describe("UpdatesSection", () => {
  let dom: MountedHarness | null = null;
  let qc: QueryClient | null = null;
  afterEach(async () => {
    qc?.clear();
    qc = null;
    dom?.unmount();
    dom = null;
    await flush();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  async function mountSection(fetchMock: unknown) {
    vi.stubGlobal("fetch", fetchMock);
    qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    dom = installTestDom();
    await dom.mountAsync(createElement(QueryClientProvider, { client: qc }, createElement(UpdatesSection)));
    await flush();
    return { qc, dom };
  }

  it("renders formats, status pills, copy buttons, release links and the last-checked stamp", async () => {
    const clipboard = { writeText: vi.fn().mockResolvedValue(undefined) };
    vi.stubGlobal("navigator", { clipboard });
    const { dom } = await mountSection(vi.fn(async () => jsonResponse({ ok: true, data: makeSnapshot(1, [claudeItem]) })));

    const text = dom.container.textContent;
    for (const needle of ["v0.1.0", "v0.2.0", "statusUpdateAvailable", "statusUpToDate", "jaxos update", "claude update", "lastChecked", "releaseNotes"]) {
      expect(text).toContain(needle);
    }
    expect(text).not.toContain("#");
    const links = dom.findAll((el) => el.tagName.toLowerCase() === "a");
    const release = links.find((el) => el.getAttribute("href")?.includes("releases/tag/v0.2.0"));
    expect(release?.getAttribute("target")).toBe("_blank");
    expect(release?.getAttribute("rel")).toBe("noreferrer");

    const copyButtons = dom.findAll((el) => el.tagName.toLowerCase() === "button" && el.getAttribute("aria-label") === "copyCommand");
    expect(copyButtons.length).toBe(2);
    await act(async () => {
      dom!.click(copyButtons[0]);
      await flush();
    });
    expect(clipboard.writeText).toHaveBeenCalledWith("jaxos update");
    expect(dom.container.textContent).toContain("copied");
  });

  it("Check now disables while pending, shows the cooldown note and clears it on the next GET", async () => {
    const post = deferred<unknown>();
    const fetchMock = vi.fn(async (url: string, opts?: { method?: string }) => {
      if (opts?.method === "POST") return post.promise;
      return jsonResponse({ ok: true, data: makeSnapshot(1) });
    });
    const { qc, dom } = await mountSection(fetchMock);

    const checkButton = dom.findButton("checkNow");
    expect(checkButton).toBeTruthy();
    dom.click(checkButton!);
    await flush();
    const pendingButton = dom.findButton("checking");
    expect(pendingButton).toBeTruthy();
    expect(pendingButton?.getAttribute("disabled")).not.toBeNull();

    post.resolve(jsonResponse({ ok: true, data: { ...makeSnapshot(1), throttled: true } }));
    await flush();
    await flush();
    expect(dom.container.textContent).toContain("throttledNote");

    fetchMock.mockImplementation(async () => jsonResponse({ ok: true, data: makeSnapshot(1) }));
    await qc.invalidateQueries({ queryKey: UPDATES_QUERY_KEY });
    await flush();
    expect(dom.container.textContent).not.toContain("throttledNote");
  });

  it("keeps the snapshot and shows checkFailed for a rejected request and for an ok:false response", async () => {
    const fetchMock = vi.fn(async (_url: string, opts?: { method?: string }) => {
      if (opts?.method === "POST") throw new Error("network down");
      return jsonResponse({ ok: true, data: makeSnapshot(1) });
    });
    const { dom } = await mountSection(fetchMock);
    dom.click(dom.findButton("checkNow")!);
    await flush();
    await flush();
    expect(dom.container.textContent).toContain("checkFailed");
    expect(dom.container.textContent).toContain("Jax OS");

    fetchMock.mockImplementation(async (_url: string, opts?: { method?: string }) => {
      if (opts?.method === "POST") return jsonResponse({ ok: false, error: "settings-unreadable" });
      return jsonResponse({ ok: true, data: makeSnapshot(1) });
    });
    dom.click(dom.findButton("checkNow")!);
    await flush();
    await flush();
    expect(dom.container.textContent).toContain("checkFailed");
    expect(dom.container.textContent).toContain("Jax OS");
  });

  it("renders SourceWarning when GET fails or returns ok:false", async () => {
    const failing = vi.fn(async () => { throw new Error("offline"); });
    let mounted = await mountSection(failing);
    expect(mounted.dom.container.textContent).toContain("unavailableError");
    mounted.dom.unmount();
    mounted.qc.clear();

    const notOK = vi.fn(async () => jsonResponse({ ok: false, error: "settings-unreadable" }));
    mounted = await mountSection(notOK);
    expect(mounted.dom.container.textContent).toContain("unavailableError");
  });

  it("renders SourceWarning when GET returns ok:true with a null snapshot", async () => {
    const nullSnapshot = vi.fn(async () => jsonResponse({ ok: true, data: null }));
    const { dom } = await mountSection(nullSnapshot);
    expect(dom.container.textContent).toContain("unavailableError");
    expect(dom.container.textContent).not.toContain("columnApp");
    expect(dom.findAll((el) => el.className.includes("border-warning")).length).toBe(1);
  });

  it("toggling an agent off refreshes the Sidebar badge and the UpdatesSection rows", async () => {
    let claudeEnabled = true;
    const fetchMock = vi.fn(async (url: string, opts?: { method?: string }) => {
      if (url === "/api/settings" && opts?.method === "PUT") {
        claudeEnabled = false;
        return jsonResponse({
          ok: true,
          data: {
            ownerName: "", locale: "en-US", reposRoot: "/x", vaultPath: null,
            monitoredUnits: { user: [], system: [] },
            integrations: {
              linear: false, ttyd: false, webhook: false,
              agents: { claude: false, codex: true, opencode: true, agy: true },
              classifier: false, github: false, vault: false,
            },
          },
        });
      }
      if (url === "/api/settings") {
        return jsonResponse({
          ok: true,
          data: {
            ownerName: "", locale: "en-US", reposRoot: "/x", vaultPath: null,
            monitoredUnits: { user: [], system: [] },
            integrations: {
              linear: false, ttyd: false, webhook: false,
              agents: { claude: claudeEnabled, codex: true, opencode: true, agy: true },
              classifier: false, github: false, vault: false,
            },
          },
        });
      }
      return jsonResponse({
        ok: true,
        data: makeSnapshot(claudeEnabled ? 2 : 0, claudeEnabled ? [claudeItem] : []),
      });
    });
    vi.stubGlobal("fetch", fetchMock);
    qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    let mutate!: ReturnType<typeof useUpdateGeneralSettingsMutation>["mutateAsync"];
    function Probe() {
      mutate = useUpdateGeneralSettingsMutation().mutateAsync;
      return null;
    }
    dom = installTestDom();
    await dom.mountAsync(
      createElement(QueryClientProvider, { client: qc },
        createElement(MemoryRouter, { initialEntries: ["/settings"] },
          createElement(Sidebar, { mode: "expanded", onToggle: () => {} }),
          createElement(UpdatesSection),
          createElement(Probe),
        )),
    );
    await flush();
    expect(dom.container.textContent).toContain("updateAvailablePill");
    expect(dom.container.textContent).toContain("Claude Code");

    await mutate({ integrations: { agents: { claude: false } } });
    await flush();
    await flush();
    await flush();
    expect(dom.container.textContent).not.toContain("updateAvailablePill");
    expect(dom.container.textContent).not.toContain("Claude Code");
    expect(dom.container.textContent).toContain("v0.1.0");
  });

  it("shows the major update warning badge only for update_available items with majorUpdate: true", async () => {
    const openCodeMajor = {
      id: "opencode",
      label: "OpenCode",
      currentVersion: "1.18.34",
      latestVersion: "2.4.6",
      status: "update_available",
      majorUpdate: true,
      updateCommand: "opencode upgrade",
      releaseUrl: "https://github.com/anomalyco/opencode/releases/tag/v2.4.6",
      error: null,
    };
    const codexMinor = {
      id: "codex",
      label: "Codex",
      currentVersion: "0.42.0",
      latestVersion: "0.43.0",
      status: "update_available",
      majorUpdate: false,
      updateCommand: "npm i -g @openai/codex@latest",
      releaseUrl: null,
      error: null,
    };
    const snapshot = makeSnapshot(2, [openCodeMajor, codexMinor]);
    snapshot.jaxos = { ...snapshot.jaxos, majorUpdate: false } as typeof snapshot.jaxos;

    const { dom } = await mountSection(vi.fn(async () => jsonResponse({ ok: true, data: snapshot })));

    expect(en.tools.updates.majorBadge).toBe("Major — check breaking changes");
    const majorBadges = dom.findAll(
      (el) => el.tagName.toLowerCase() === "span" && el.textContent === "majorBadge",
    );
    expect(majorBadges).toHaveLength(1);
    expect(majorBadges[0].className).toContain("text-danger");

    dom.unmount();
    qc?.clear();

    const nonMajorSnapshot = makeSnapshot(1, [codexMinor]);
    nonMajorSnapshot.jaxos = { ...nonMajorSnapshot.jaxos, majorUpdate: false } as typeof nonMajorSnapshot.jaxos;
    const mounted = await mountSection(vi.fn(async () => jsonResponse({ ok: true, data: nonMajorSnapshot })));
    expect(mounted.dom.container.textContent).not.toContain("majorBadge");
  });
});
