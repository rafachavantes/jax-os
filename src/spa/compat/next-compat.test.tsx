import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import dynamic from "./next-dynamic";
import Link, { hrefToPath, type NextLinkProps } from "./next-link";
import { usePathname, useRouter, useSearchParams } from "./next-navigation";

type Click = {
  button: number;
  metaKey: boolean;
  altKey: boolean;
  ctrlKey: boolean;
  shiftKey: boolean;
  defaultPrevented: boolean;
  preventDefault(): void;
};

function click(over: Partial<Click> = {}): Click {
  return {
    button: 0,
    metaKey: false,
    altKey: false,
    ctrlKey: false,
    shiftKey: false,
    defaultPrevented: false,
    preventDefault() {
      this.defaultPrevented = true;
    },
    ...over,
  };
}

type RenderedLink = {
  props: {
    to: string;
    replace?: boolean;
    onClick: (event: Click) => void;
    [key: string]: unknown;
  };
};

function renderLink(props: Parameters<typeof Link>[0]): RenderedLink {
  return Link(props) as unknown as RenderedLink;
}

describe("next/link adapter", () => {
  it("translates string and object hrefs to a React Router path", () => {
    expect(hrefToPath("/kanban")).toBe("/kanban");
    expect(hrefToPath({ pathname: "/files", query: { root: "repos", rel: "a.ts", skip: undefined } })).toBe(
      "/files?root=repos&rel=a.ts",
    );
  });

  it("passes the translated path and replace down to React Router", () => {
    const el = renderLink({ href: { pathname: "/files", query: { rel: "a.ts" } }, replace: true });
    expect(el.props.to).toBe("/files?rel=a.ts");
    expect(el.props.replace).toBe(true);
  });

  it("runs onClick BEFORE onNavigate", () => {
    const order: string[] = [];
    const el = renderLink({
      href: "/kanban",
      onClick: () => order.push("onClick"),
      onNavigate: () => order.push("onNavigate"),
    });
    el.props.onClick(click());
    expect(order).toEqual(["onClick", "onNavigate"]);
  });

  it("does not call onNavigate when onClick cancels the click", () => {
    const onNavigate = vi.fn();
    const el = renderLink({
      href: "/kanban",
      onClick: (event: Click) => event.preventDefault(),
      onNavigate,
    });
    el.props.onClick(click());
    expect(onNavigate).not.toHaveBeenCalled();
  });

  it("never calls onNavigate for target=_blank, modified clicks, download links or external URLs", () => {
    const cases: { name: string; props: Record<string, unknown>; event?: Partial<Click> }[] = [
      { name: "target=_blank", props: { href: "/kanban", target: "_blank" } },
      { name: "target=_parent", props: { href: "/kanban", target: "_parent" } },
      { name: "meta click", props: { href: "/kanban" }, event: { metaKey: true } },
      { name: "ctrl click", props: { href: "/kanban" }, event: { ctrlKey: true } },
      { name: "shift click", props: { href: "/kanban" }, event: { shiftKey: true } },
      { name: "alt click", props: { href: "/kanban" }, event: { altKey: true } },
      { name: "middle click", props: { href: "/kanban" }, event: { button: 1 } },
      { name: "download", props: { href: "/kanban", download: "" } },
      { name: "https", props: { href: "https://example.com" } },
      { name: "http", props: { href: "http://example.com" } },
      { name: "mailto", props: { href: "mailto:rafa@example.com" } },
      { name: "tel", props: { href: "tel:+5511999999999" } },
      { name: "protocol-relative", props: { href: "//example.com/path" } },
    ];
    for (const testCase of cases) {
      const onNavigate = vi.fn();
      const el = renderLink({ ...testCase.props, onNavigate } as unknown as NextLinkProps);
      el.props.onClick(click(testCase.event));
      expect(onNavigate, testCase.name).not.toHaveBeenCalled();
    }
  });

  it("invokes onNavigate for an unmodified primary same-tab click on an internal path", () => {
    const onNavigate = vi.fn();
    const el = renderLink({ href: "/kanban", onNavigate });
    el.props.onClick(click());
    expect(onNavigate).toHaveBeenCalledTimes(1);
  });

  it("cancels navigation when onNavigate calls preventDefault", () => {
    const el = renderLink({
      href: "/kanban",
      onNavigate: (event) => event.preventDefault(),
    });
    const event = click();
    el.props.onClick(event);
    expect(event.defaultPrevented).toBe(true);
  });
});

describe("next/navigation adapter", () => {
  type Router = ReturnType<typeof useRouter>;
  const captured: { router: Router | null } = { router: null };

  function Probe() {
    captured.router = useRouter();
    const params = useSearchParams();
    return createElement("span", null, `${usePathname()}|${params.toString()}`);
  }

  it("delegates pathname, search params and router actions to React Router", () => {
    const html = renderToStaticMarkup(
      createElement(MemoryRouter, { initialEntries: ["/files?q=x"] }, createElement(Probe)),
    );
    expect(html).toContain("/files|q=x");
    expect(captured.router).not.toBeNull();
    expect(() => captured.router!.push("/kanban")).not.toThrow();
    expect(() => captured.router!.replace("/health", { scroll: false })).not.toThrow();
    expect(() => captured.router!.back()).not.toThrow();
    expect(() => captured.router!.forward()).not.toThrow();
    expect(() => captured.router!.prefetch("/kanban")).not.toThrow();
    expect(() => captured.router!.refresh()).not.toThrow();
  });
});

describe("next/dynamic adapter", () => {
  const DefaultLoaded = () => createElement("div", null, "default-loaded");
  const NamedLoaded = () => createElement("div", null, "named-loaded");

  it("renders default-export and named-export lazy components inside Suspense", async () => {
    const DefaultDynamic = dynamic(() => Promise.resolve({ default: DefaultLoaded }));
    const NamedDynamic = dynamic(() => Promise.resolve(NamedLoaded));

    const tree = createElement(
      "div",
      null,
      createElement(DefaultDynamic),
      createElement(NamedDynamic),
    );
    expect(renderToStaticMarkup(tree)).toBe("<div></div>");
    let html = "";
    for (let attempt = 0; attempt < 10 && !html.includes("named-loaded"); attempt++) {
      await new Promise((resolve) => setTimeout(resolve, 1));
      html = renderToStaticMarkup(tree);
    }
    expect(html).toContain("default-loaded");
    expect(html).toContain("named-loaded");
  });
});
