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

// Any URL with a scheme (https:, http:, mailto:, tel:, ...) or a protocol-relative
// "//host" path is external: React Router must not intercept it and onNavigate must not run.
function isExternalPath(path: string): boolean {
  return /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(path);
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
// unmodified primary same-tab clicks on internal paths, and a canceling onNavigate stops the
// React Router navigation (react-router's own handler respects defaultPrevented).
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
  const to = hrefToPath(href);

  function handleClick(event: MouseEvent<HTMLAnchorElement>) {
    onClick?.(event);
    if (event.defaultPrevented) return;
    if (onNavigate === undefined) return;
    if (!isPrimarySameTabClick(event, target, download)) return;
    if (isExternalPath(to)) return;
    onNavigate(event);
  }

  return (
    <RouterLink to={to} replace={replace} onClick={handleClick} target={target} download={download} {...rest}>
      {children}
    </RouterLink>
  );
}
