import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { MemoryRouter, useLocation } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { installTestDom, type MountedHarness } from "@/spa/testDom";

vi.mock("use-intl", () => ({ useTranslations: () => (key: string) => key }));

const harness = vi.hoisted(() => ({
  linearEnabled: true,
  ttyd: true as boolean | undefined,
  bare: false,
  dirty: false,
}));
vi.mock("@/components/files/FilesWorkspaceProvider", () => ({
  useFilesEditWorkspace: () => ({ dirty: harness.dirty }),
}));
vi.mock("@/lib/settingsQuery", () => ({
  useGeneralSettings: () => ({
    data: harness.bare
      ? { ok: true, data: {} }
      : { ok: true, data: { integrations: { linear: harness.linearEnabled, ttyd: harness.ttyd } } },
  }),
}));

import { isNavItemActive, NavList } from "./NavList";

let dom: MountedHarness | null = null;

function LocationEcho() {
  const { pathname } = useLocation();
  return createElement("span", { "data-testid": "location" }, pathname);
}

function mountNav(path = "/files", mode: "expanded" | "collapsed" = "expanded"): MountedHarness {
  dom = installTestDom();
  dom.mount(
    createElement(
      MemoryRouter,
      { initialEntries: [path] },
      createElement(LocationEcho),
      createElement(NavList, { mode }),
    ),
  );
  return dom;
}

function hrefs(env: MountedHarness): string[] {
  return env.findAll((el) => el.tagName === "A").map((el) => el.getAttribute("href") ?? "");
}

function linkTo(env: MountedHarness, href: string) {
  const link = env.findAll((el) => el.tagName === "A" && el.getAttribute("href") === href)[0];
  expect(link).toBeDefined();
  return link;
}

function confirmSpy(env: MountedHarness, result: boolean) {
  const spy = vi.fn(() => result);
  (env.window as unknown as { confirm: (message?: string) => boolean }).confirm = spy;
  return spy;
}

beforeEach(() => {
  harness.linearEnabled = true;
  harness.ttyd = true;
  harness.bare = false;
  harness.dirty = false;
});

afterEach(() => {
  dom?.unmount();
  dom = null;
  vi.unstubAllGlobals();
});

describe("NavList — hidden nav items (round-1 F9)", () => {
  it("shows the Environment (/health) destination and keeps only /audit hidden", () => {
    const env = mountNav("/");
    const expanded = hrefs(env);
    expect(expanded).toContain("/health");
    expect(expanded).not.toContain("/audit");
    for (const href of ["/", "/kanban", "/tmux", "/executions", "/files", "/tokens", "/settings"]) expect(expanded).toContain(href);
    env.unmount();

    const collapsed = hrefs(mountNav("/", "collapsed"));
    expect(collapsed).toContain("/health");
    expect(collapsed).not.toContain("/audit");
    expect(collapsed).toContain("/");
  });

  it("no longer imports the combined useFilesWorkspace hook (spec §3 — must use the narrow edit hook)", () => {
    const src = readFileSync(fileURLToPath(new URL("./NavList.tsx", import.meta.url)), "utf8");
    expect(src).not.toMatch(/\buseFilesWorkspace\b/);
    expect(src).toContain("useFilesEditWorkspace");
  });

  it("omits /kanban when linear is disabled (spec per-integration table)", () => {
    harness.linearEnabled = false;
    const env = mountNav("/");
    expect(hrefs(env)).not.toContain("/kanban");
    env.unmount();
    expect(hrefs(mountNav("/", "collapsed"))).not.toContain("/kanban");
  });

  it("keeps /kanban when linear is enabled (regression)", () => {
    expect(hrefs(mountNav("/"))).toContain("/kanban");
  });

  it("shows /tmux when integrations.ttyd is true in both modes", () => {
    harness.ttyd = true;
    const env = mountNav("/");
    expect(hrefs(env)).toContain("/tmux");
    env.unmount();
    expect(hrefs(mountNav("/", "collapsed"))).toContain("/tmux");
  });

  it("hides /tmux when integrations.ttyd is explicitly false in both modes", () => {
    harness.ttyd = false;
    const env = mountNav("/");
    expect(hrefs(env)).not.toContain("/tmux");
    env.unmount();
    expect(hrefs(mountNav("/", "collapsed"))).not.toContain("/tmux");
  });

  it("keeps /tmux visible without crashing when settings has no integrations object (fail-open)", () => {
    harness.bare = true;
    expect(hrefs(mountNav("/"))).toContain("/tmux");
  });
});

describe("NavList — dirty-leave confirmation on a real MemoryRouter", () => {
  it("(a) a primary click while dirty cancels navigation when window.confirm returns false", () => {
    harness.dirty = true;
    const env = mountNav("/files");
    const confirm = confirmSpy(env, false);

    env.click(linkTo(env, "/health"));

    expect(confirm).toHaveBeenCalledTimes(1);
    expect(env.findByTestId("location")?.textContent).toBe("/files");
  });

  it("(b) a primary click while dirty navigates when window.confirm returns true", () => {
    harness.dirty = true;
    const env = mountNav("/files");
    const confirm = confirmSpy(env, true);

    env.click(linkTo(env, "/health"));

    expect(confirm).toHaveBeenCalledTimes(1);
    expect(env.findByTestId("location")?.textContent).toBe("/health");
  });

  it("(c) Ctrl, Cmd, Shift, Alt and middle clicks bypass window.confirm", () => {
    harness.dirty = true;
    const env = mountNav("/files");
    const confirm = confirmSpy(env, false);

    for (const init of [{ ctrlKey: true }, { metaKey: true }, { shiftKey: true }, { altKey: true }, { button: 1 }]) {
      env.click(linkTo(env, "/health"), init);
      expect(confirm).not.toHaveBeenCalled();
      expect(env.findByTestId("location")?.textContent).toBe("/files");
    }
  });
});

describe("NavList — sub-route active highlight (MOA-552)", () => {
  it("matches exact routes and slash-delimited sub-routes without matching root or prefix collisions", () => {
    expect(isNavItemActive("/", "/")).toBe(true);
    expect(isNavItemActive("/executions", "/")).toBe(false);
    expect(isNavItemActive("/executions/diff", "/")).toBe(false);
    expect(isNavItemActive("/executions", "/executions")).toBe(true);
    expect(isNavItemActive("/executions/diff", "/executions")).toBe(true);
    expect(isNavItemActive("/executions-extra", "/executions")).toBe(false);
  });

  it("highlights /executions (and not /) on /executions/diff in both expanded and collapsed modes", () => {
    const expanded = mountNav("/executions/diff", "expanded");
    expect(linkTo(expanded, "/executions").getAttribute("aria-current")).toBe("page");
    expect(linkTo(expanded, "/").getAttribute("aria-current")).toBeNull();
    expanded.unmount();

    const collapsed = mountNav("/executions/diff", "collapsed");
    expect(linkTo(collapsed, "/executions").getAttribute("aria-current")).toBe("page");
    expect(linkTo(collapsed, "/").getAttribute("aria-current")).toBeNull();
  });
});
