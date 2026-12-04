import { useLocation, useNavigate, useSearchParams as useRouterSearchParams } from "react-router";

export type RouterOptions = { scroll?: boolean };

export function usePathname(): string {
  return useLocation().pathname;
}

export function useSearchParams(): URLSearchParams {
  return useRouterSearchParams()[0];
}

export function useRouter() {
  const navigate = useNavigate();
  return {
    push(href: string, _opts?: RouterOptions) {
      void navigate(href);
    },
    replace(href: string, _opts?: RouterOptions) {
      void navigate(href, { replace: true });
    },
    back() {
      void navigate(-1);
    },
    forward() {
      void navigate(1);
    },
    prefetch(_href?: string) {},
    refresh() {},
  };
}
