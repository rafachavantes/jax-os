import { act, createElement, forwardRef, memo } from "react";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { installTestDom, type MountedHarness } from "../testDom";
import dynamic from "./next-dynamic";
import Link, { hrefToPath, type NextLinkProps } from "./next-link";
import { usePathname, useRouter, useSearchParams } from "./next-navigation";

let dom: MountedHarness | null = null;

function setupDom(origin = "http://localhost:3101"): MountedHarness {
  dom = installTestDom({ origin });
  return dom;
}

afterEach(() => {
  dom?.unmount();
  dom = null;
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function LocationDisplay() {
  const pathname = usePathname();
  const params = useSearchParams();
  return createElement("span", { "data-testid": "loc" }, `${pathname}|${params.toString()}`);
}

describe("next/link adapter", () => {
  it("translates string and object hrefs to a React Router path", () => {
    expect(hrefToPath("/kanban")).toBe("/kanban");
    expect(hrefToPath({ pathname: "/files", query: { root: "repos", rel: "a.ts", skip: undefined } })).toBe(
      "/files?root=repos&rel=a.ts",
    );
  });

  it("navigates with object href and replaces the current history entry in a mounted router", () => {
    const env = setupDom();
    type Router = ReturnType<typeof useRouter>;
    const captured: { router: Router | null } = { router: null };

    function CaptureRouter() {
      captured.router = useRouter();
      return null;
    }

    env.mount(
      createElement(
        MemoryRouter,
        { initialEntries: ["/start", "/mid"] },
        createElement(LocationDisplay),
        createElement(CaptureRouter),
        createElement(Link, { href: { pathname: "/files", query: { rel: "a.ts" } }, replace: true }, "Files"),
      ),
    );
    expect(env.findByTestId("loc")?.textContent).toBe("/mid|");
    const anchor = env.findByTag("a")[0];
    expect(anchor.getAttribute("href")).toBe("/files?rel=a.ts");
    env.click(anchor);
    expect(env.findByTestId("loc")?.textContent).toBe("/files|rel=a.ts");

    act(() => {
      captured.router!.back();
    });
    expect(env.findByTestId("loc")?.textContent).toBe("/start|");
  });

  it("runs onClick BEFORE onNavigate and skips onNavigate if onClick cancels", () => {
    const env = setupDom();
    const order: string[] = [];
    const skipped = vi.fn();
    env.mount(
      createElement(
        MemoryRouter,
        { initialEntries: ["/"] },
        createElement(LocationDisplay),
        createElement(
          Link,
          {
            href: "/kanban",
            onClick: () => order.push("onClick"),
            onNavigate: () => order.push("onNavigate"),
          },
          "Allow",
        ),
        createElement(
          Link,
          {
            href: "/health",
            onClick: (e) => e.preventDefault(),
            onNavigate: skipped,
          },
          "Cancel",
        ),
      ),
    );
    const [allow, cancel] = env.findByTag("a");
    env.click(allow);
    expect(order).toEqual(["onClick", "onNavigate"]);
    expect(env.findByTestId("loc")?.textContent).toBe("/kanban|");

    env.click(cancel);
    expect(skipped).not.toHaveBeenCalled();
    expect(env.findByTestId("loc")?.textContent).toBe("/kanban|");
  });

  it("never calls onNavigate for target=_blank, modified clicks, download links or cross-origin/external URLs", () => {
    const cases: {
      name: string;
      props: Partial<NextLinkProps> & { href: NextLinkProps["href"] };
      event?: Parameters<MountedHarness["click"]>[1];
    }[] = [
      { name: "target=_blank", props: { href: "/kanban", target: "_blank" } },
      { name: "target=_parent", props: { href: "/kanban", target: "_parent" } },
      { name: "meta click", props: { href: "/kanban" }, event: { metaKey: true } },
      { name: "ctrl click", props: { href: "/kanban" }, event: { ctrlKey: true } },
      { name: "shift click", props: { href: "/kanban" }, event: { shiftKey: true } },
      { name: "alt click", props: { href: "/kanban" }, event: { altKey: true } },
      { name: "middle click", props: { href: "/kanban" }, event: { button: 1 } },
      { name: "download", props: { href: "/kanban", download: "" } },
      { name: "cross-origin https", props: { href: "https://example.com/kanban" } },
      { name: "cross-origin http", props: { href: "http://example.com/kanban" } },
      { name: "mailto", props: { href: "mailto:rafa@example.com" } },
      { name: "tel", props: { href: "tel:+5511999999999" } },
      { name: "protocol-relative", props: { href: "//example.com/path" } },
    ];
    for (const testCase of cases) {
      const env = setupDom("http://localhost:3101");
      const onNavigate = vi.fn();
      env.mount(
        createElement(
          MemoryRouter,
          { initialEntries: ["/stay"] },
          createElement(LocationDisplay),
          createElement(Link, { ...testCase.props, onNavigate }, "Go"),
        ),
      );
      const anchor = env.findByTag("a")[0];
      env.click(anchor, testCase.event);
      expect(onNavigate, testCase.name).not.toHaveBeenCalled();
      env.unmount();
      dom = null;
    }
  });

  it("treats same-origin absolute URLs as internal links: calls onNavigate and honors preventDefault", () => {
    const env = setupDom("http://localhost:3101");
    const onNavigate = vi.fn((event: { preventDefault: () => void }) => {
      event.preventDefault();
    });
    env.mount(
      createElement(
        MemoryRouter,
        { initialEntries: ["/files"] },
        createElement(LocationDisplay),
        createElement(Link, { href: "http://localhost:3101/kanban?view=board", onNavigate }, "Blocked"),
      ),
    );
    const anchor = env.findByTag("a")[0];
    const event = env.click(anchor);
    expect(onNavigate).toHaveBeenCalledTimes(1);
    expect(event.defaultPrevented).toBe(true);
    expect(env.findByTestId("loc")?.textContent).toBe("/files|");
  });

  it("navigates in-app for an uncanceled same-origin absolute URL", () => {
    const env = setupDom("http://localhost:3101");
    const onNavigate = vi.fn();
    env.mount(
      createElement(
        MemoryRouter,
        { initialEntries: ["/files"] },
        createElement(LocationDisplay),
        createElement(Link, { href: "http://localhost:3101/kanban?view=board", onNavigate }, "Go"),
      ),
    );
    env.click(env.findByTag("a")[0]);
    expect(onNavigate).toHaveBeenCalledTimes(1);
    expect(env.findByTestId("loc")?.textContent).toBe("/kanban|view=board");
  });

  it("preserves the origin and honors onNavigate preventDefault for same-origin URLs with a leading // pathname", () => {
    const env = setupDom("http://localhost:3101");
    const onNavigate = vi.fn((event: { preventDefault: () => void }) => {
      event.preventDefault();
    });
    const url = "http://localhost:3101//example.com/path";
    env.mount(
      createElement(
        MemoryRouter,
        { initialEntries: ["/files"] },
        createElement(LocationDisplay),
        createElement(Link, { href: url, onNavigate }, "Ambiguous"),
      ),
    );
    const anchor = env.findByTag("a")[0];
    expect(anchor.getAttribute("href")).toBe(url);
    expect(anchor.getAttribute("href")).not.toBe("//example.com/path");
    const event = env.click(anchor);
    expect(onNavigate).toHaveBeenCalledTimes(1);
    expect(event.defaultPrevented).toBe(true);
    expect(env.findByTestId("loc")?.textContent).toBe("/files|");
  });
});

describe("next/navigation adapter", () => {
  it("delegates push, replace and back to a mounted React Router with zero warnings", () => {
    const env = setupDom();
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    type Router = ReturnType<typeof useRouter>;
    const captured: { router: Router | null } = { router: null };

    function Probe() {
      captured.router = useRouter();
      const params = useSearchParams();
      return createElement("span", { "data-testid": "probe" }, `${usePathname()}|${params.toString()}`);
    }

    env.mount(createElement(MemoryRouter, { initialEntries: ["/files?q=x"] }, createElement(Probe)));
    expect(env.findByTestId("probe")?.textContent).toBe("/files|q=x");
    expect(captured.router).not.toBeNull();

    act(() => {
      captured.router!.push("/kanban");
    });
    expect(env.findByTestId("probe")?.textContent).toBe("/kanban|");

    act(() => {
      captured.router!.replace("/files?root=repos", { scroll: false });
    });
    expect(env.findByTestId("probe")?.textContent).toBe("/files|root=repos");

    act(() => {
      captured.router!.back();
    });
    expect(env.findByTestId("probe")?.textContent).toBe("/files|q=x");

    act(() => {
      captured.router!.forward();
    });
    expect(env.findByTestId("probe")?.textContent).toBe("/files|root=repos");

    expect(() => captured.router!.prefetch("/kanban")).not.toThrow();
    expect(() => captured.router!.refresh()).not.toThrow();
    expect(warnSpy).not.toHaveBeenCalled();
    expect(errorSpy).not.toHaveBeenCalled();
  });
});

describe("next/dynamic adapter", () => {
  const DefaultLoaded = () => createElement("div", { "data-testid": "default" }, "default-loaded");
  const NamedLoaded = () => createElement("div", { "data-testid": "named" }, "named-loaded");
  const MemoLoaded = memo(function MemoLoaded({ label }: { label: string }) {
    return createElement("div", { "data-testid": "memo" }, `memo-${label}`);
  });
  const ForwardRefLoaded = forwardRef<HTMLDivElement, { label: string }>(function ForwardRefLoaded({ label }, _ref) {
    return createElement("div", { "data-testid": "forward" }, `forward-${label}`);
  });

  it("renders default, plain named, React.memo and React.forwardRef lazy components inside Suspense", async () => {
    const env = setupDom();
    const DefaultDynamic = dynamic(() => Promise.resolve({ default: DefaultLoaded }));
    const NamedDynamic = dynamic(() => Promise.resolve(NamedLoaded));
    const MemoDynamic = dynamic<{ label: string }>(() => Promise.resolve(MemoLoaded));
    const ForwardDynamic = dynamic<{ label: string }>(() => Promise.resolve(ForwardRefLoaded));

    await env.mountAsync(
      createElement(
        "div",
        null,
        createElement(DefaultDynamic),
        createElement(NamedDynamic),
        createElement(MemoDynamic, { label: "diff" }),
        createElement(ForwardDynamic, { label: "editor" }),
      ),
    );

    expect(env.findByTestId("default")?.textContent).toBe("default-loaded");
    expect(env.findByTestId("named")?.textContent).toBe("named-loaded");
    expect(env.findByTestId("memo")?.textContent).toBe("memo-diff");
    expect(env.findByTestId("forward")?.textContent).toBe("forward-editor");
  });
});
