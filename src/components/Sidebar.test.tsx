import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("use-intl", () => ({ useTranslations: () => (key: string) => key }));
vi.mock("./NavList", () => ({ NavList: () => null }));
vi.mock("react-router", async () => {
  const React = await import("react");
  return {
    Link: ({ to, children, ...rest }: { to: string; children?: React.ReactNode } & Record<string, unknown>) =>
      React.createElement("a", { href: to, ...rest }, children),
  };
});
const updatesHarness = vi.hoisted(() => ({ data: undefined as unknown, isError: false }));
vi.mock("@/lib/updatesQuery", () => ({ useUpdates: () => ({ data: updatesHarness.data, isError: updatesHarness.isError }) }));

import { Sidebar } from "./Sidebar";

const snapshot = (updatesAvailable: number, currentVersion = "0.1.0") => ({
  ok: true,
  data: {
    checkedAt: "2026-12-08T12:00:00Z",
    throttled: false,
    updatesAvailable,
    jaxos: { id: "jaxos", label: "Jax OS", currentVersion, latestVersion: "0.2.0", status: "update_available", updateCommand: "jaxos update", releaseUrl: null, error: null },
    agents: [],
  },
});

const OLD_MARK = "rc-" + "mark"; // built so the retired name never appears literally
const render = (mode: "expanded" | "collapsed") => renderToStaticMarkup(createElement(Sidebar, { mode, onToggle: () => {} }));
const imgs = (html: string) => html.match(/<img\b/g)?.length ?? 0;

describe("Sidebar brand surfaces", () => {
  it("expanded: full lockup pair in the header, Relay pair in the footer, fixed dimensions, no old chrome", () => {
    const html = render("expanded");
    expect(imgs(html)).toBe(4); // lockup dark+light, mark dark+light
    for (const f of ["logo-dark", "logo-light", "mark-dark", "mark-light"]) expect(html).toContain(`src="/brand/${f}.svg"`);
    expect(html).toContain('width="149" height="30"');
    expect(html).toContain('width="29" height="26"');
    expect(html).not.toContain(OLD_MARK);
    expect(html).not.toContain("jax-ring");
    expect(html).not.toContain(">JAX OS<");
    expect(html).not.toContain(">J<");
    expect(html).not.toContain("font-display");
    expect(html).toContain("tagline");
    expect(html).toContain('aria-label="collapse"');
    expect(html).toContain("profileName");
    expect(html).toContain("profileStatus");
    expect(html).toContain('alt=""'); // the footer Relay is decorative next to the profile text
  });
  it("collapsed: Relay pair only (no lockup), footer toggle unchanged, no header control added", () => {
    const html = render("collapsed");
    expect(imgs(html)).toBe(4); // header mark dark+light, footer mark dark+light
    expect(html).not.toContain("/brand/logo-");
    expect(html).toContain('src="/brand/mark-dark.svg"');
    expect(html).toContain('title="profileName"');
    expect(html).toContain('aria-label="hide"');
    expect(html).not.toContain('aria-label="collapse"');
    expect(html).not.toContain(OLD_MARK);
    expect((html.match(/<button\b/g) ?? []).length).toBe(1);
  });
  it("hidden renders nothing", () => {
    expect(renderToStaticMarkup(createElement(Sidebar, { mode: "hidden", onToggle: () => {} }))).toBe("");
  });
});

describe("update indicator (MOA-550)", () => {
  afterEach(() => { updatesHarness.data = undefined; updatesHarness.isError = false; });
  it("expanded renders the jaxos version in muted monospace even without updates", () => {
    updatesHarness.data = snapshot(0);
    const html = render("expanded");
    expect(html).toContain("v0.1.0");
    expect(html).toContain("font-mono");
    expect(html).not.toContain("updateAvailablePill");
    expect(html).not.toContain('href="/settings#updates"');
  });
  it("expanded renders a discreet settings link only when updates are available", () => {
    updatesHarness.data = snapshot(2);
    const html = render("expanded");
    expect(html).toContain('href="/settings#updates"');
    expect(html).toContain("updateAvailablePill");
    expect(html).toContain("bg-warning/15");
    expect(html).toContain("text-warning");
  });
  it("collapsed keeps one button and adds an accessible indicator link when updates are available", () => {
    updatesHarness.data = snapshot(1);
    const html = render("collapsed");
    expect((html.match(/<button\b/g) ?? []).length).toBe(1);
    expect(html).toContain('href="/settings#updates"');
    expect(html).toContain('aria-label="updateAvailableTitle"');
    expect(html).toContain('title="updateAvailableTitle"');
  });
  it("renders nothing extra on loading, error or zero updates", () => {
    const cases = [undefined, { ok: false, error: "x" }, snapshot(0)];
    for (const data of cases) {
      updatesHarness.data = data;
      const collapsed = render("collapsed");
      expect(collapsed).not.toContain('href="/settings#updates"');
      const expanded = render("expanded");
      expect(expanded).not.toContain('href="/settings#updates"');
    }
    updatesHarness.data = undefined;
    expect(render("expanded")).not.toContain("font-mono text-[10.5px]");
  });
  it("renders dev builds as dev", () => {
    updatesHarness.data = snapshot(0, "dev");
    expect(render("expanded")).toContain(">dev<");
  });
  it("suppresses version label and update badge when query is in error even with cached data", () => {
    updatesHarness.isError = true;
    updatesHarness.data = snapshot(2, "0.1.0");
    const expanded = render("expanded");
    expect(expanded).not.toContain("v0.1.0");
    expect(expanded).not.toContain("updateAvailablePill");
    expect(expanded).not.toContain('href="/settings#updates"');
    const collapsed = render("collapsed");
    expect(collapsed).not.toContain('href="/settings#updates"');
    expect(collapsed).not.toContain('aria-label="updateAvailableTitle"');
  });
});

describe("brand pair theme switching (globals.css)", () => {
  const css = readFileSync(fileURLToPath(new URL("../app/globals.css", import.meta.url)), "utf8");
  it("shows exactly one variant from the server-rendered data-theme, with no OS-theme query", () => {
    expect(css).toContain(".brand-light { display: none; }");
    expect(css).toContain('[data-theme="light"] .brand-dark { display: none; }');
    expect(css).toContain('[data-theme="light"] .brand-light { display: inline; }');
    expect(css).not.toContain("jax-ring");
  });
});

describe("retired assets", () => {
  it("no longer ships the retired RC mark image", () => {
    expect(existsSync(fileURLToPath(new URL(`../../public/${OLD_MARK}.png`, import.meta.url)))).toBe(false);
  });
});
