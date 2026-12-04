import { Link as RouterLink } from "react-router";
import type { AnchorHTMLAttributes, MouseEvent, ReactNode } from "react";

export type NextHref =
  | string
  | { pathname?: string; query?: Record<string, string | number | boolean | undefined> };

export type NextLinkProps = Omit<AnchorHTMLAttributes<HTMLAnchorElement>, "href"> & {
  href: NextHref;
  replace?: boolean;
  prefetch?: boolean;
  scroll?: boolean;
  shallow?: boolean;
  passHref?: boolean;
  onNavigate?: (event: { preventDefault: () => void }) => void;
  children?: ReactNode;
};

export function hrefToPath(href: NextHref): string {
  if (typeof href === "string") return href;
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(href.query ?? {})) {
    if (value !== undefined) params.set(key, String(value));
  }
  const search = params.toString();
  const pathname = href.pathname ?? "";
  return search === "" ? pathname : `${pathname}?${search}`;
}

type LinkTarget =
  | { kind: "router"; to: string }
  | { kind: "same-origin-anchor"; href: string }
  | { kind: "external"; href: string };

// Same-origin http(s) URLs are normalized to internal SPA paths so React Router intercepts
// them and onNavigate fires — except when the pathname starts with "//", where stripping the
// origin would produce a protocol-relative cross-host URL; those stay a same-origin anchor
// with the full origin preserved and our onNavigate guard attached. Cross-origin URLs,
// non-http(s) schemes (mailto:, tel:, ...) and protocol-relative "//host" paths stay external.
function resolveLinkTarget(raw: string): LinkTarget {
  if (/^https?:\/\//i.test(raw)) {
    const currentOrigin = typeof window !== "undefined" ? window.location?.origin : undefined;
    if (currentOrigin !== undefined && currentOrigin !== "" && currentOrigin !== "null") {
      try {
        const parsed = new URL(raw);
        if (parsed.origin === currentOrigin) {
          if (parsed.pathname.startsWith("//")) {
            return { kind: "same-origin-anchor", href: raw };
          }
          return { kind: "router", to: `${parsed.pathname}${parsed.search}${parsed.hash}` };
        }
      } catch {
        return { kind: "external", href: raw };
      }
    }
    return { kind: "external", href: raw };
  }
  if (/^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(raw)) {
    return { kind: "external", href: raw };
  }
  return { kind: "router", to: raw };
}

function isPrimarySameTabClick(
  event: MouseEvent<HTMLAnchorElement>,
  target: string | undefined,
  download: string | boolean | undefined,
): boolean {
  if (download !== undefined && download !== false) return false;
  if (target !== undefined && target !== "" && target !== "_self") return false;
  return event.button === 0 && !event.metaKey && !event.altKey && !event.ctrlKey && !event.shiftKey;
}

// Next-compatible Link adapter for the Vite SPA: onClick runs first, onNavigate only for
// unmodified primary same-tab clicks on internal paths (including same-origin absolute
// URLs), and a canceling onNavigate stops the React Router navigation (react-router's own
// handler respects defaultPrevented).
export default function Link({
  href,
  replace,
  prefetch: _prefetch,
  scroll: _scroll,
  shallow: _shallow,
  passHref: _passHref,
  onNavigate,
  onClick,
  target,
  download,
  children,
  ...rest
}: NextLinkProps) {
  const resolved = resolveLinkTarget(hrefToPath(href));

  if (resolved.kind === "external") {
    return (
      <a href={resolved.href} onClick={onClick} target={target} download={download} {...rest}>
        {children}
      </a>
    );
  }

  function handleClick(event: MouseEvent<HTMLAnchorElement>) {
    onClick?.(event);
    if (event.defaultPrevented) return;
    if (onNavigate === undefined) return;
    if (!isPrimarySameTabClick(event, target, download)) return;
    onNavigate(event);
  }

  if (resolved.kind === "same-origin-anchor") {
    return (
      <a href={resolved.href} onClick={handleClick} target={target} download={download} {...rest}>
        {children}
      </a>
    );
  }

  return (
    <RouterLink to={resolved.to} replace={replace} onClick={handleClick} target={target} download={download} {...rest}>
      {children}
    </RouterLink>
  );
}
