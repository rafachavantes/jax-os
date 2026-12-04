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

// Same-origin http(s) URLs are normalized to internal SPA paths so React Router intercepts
// them and onNavigate fires; cross-origin URLs, non-http(s) schemes (mailto:, tel:, ...)
// and protocol-relative "//host" paths stay external.
function resolveLinkTarget(raw: string): { to: string; external: boolean } {
  if (/^https?:\/\//i.test(raw)) {
    const currentOrigin = typeof window !== "undefined" ? window.location?.origin : undefined;
    if (currentOrigin !== undefined && currentOrigin !== "" && currentOrigin !== "null") {
      try {
        const parsed = new URL(raw);
        if (parsed.origin === currentOrigin) {
          return { to: `${parsed.pathname}${parsed.search}${parsed.hash}`, external: false };
        }
      } catch {
        return { to: raw, external: true };
      }
    }
    return { to: raw, external: true };
  }
  if (/^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(raw)) {
    return { to: raw, external: true };
  }
  return { to: raw, external: false };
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
  const { to, external } = resolveLinkTarget(hrefToPath(href));

  if (external) {
    return (
      <a href={to} onClick={onClick} target={target} download={download} {...rest}>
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

  return (
    <RouterLink to={to} replace={replace} onClick={handleClick} target={target} download={download} {...rest}>
      {children}
    </RouterLink>
  );
}
