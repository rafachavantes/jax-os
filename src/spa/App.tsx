import { Component, lazy, Suspense, useEffect, useMemo, useState, type ReactNode } from "react";
import { BrowserRouter, Link, Route, Routes, useLocation } from "react-router";
import { IntlProvider, useTranslations } from "use-intl";
import { Providers } from "@/app/Providers";
import { Shell } from "@/components/Shell";
import { AgentsBanner } from "@/components/AgentsBanner";
import { SourceWarning } from "@/components/mission/SourceWarning";
import HomePage from "@/app/page";
import { readLocalePref, readSidebarPref, readThemePref, resolveEffectiveLocale } from "@/lib/preferences";
import { bannerLabelKey } from "@/lib/settingsBanner";
import { useGeneralSettings, type GeneralSettingsResult } from "@/lib/settingsQuery";
import type { Locale } from "@/types/settings";
import en from "../../messages/en-US.json";
import pt from "../../messages/pt-BR.json";
import { SpaLocaleContext } from "./SpaLocaleContext";

const KanbanPage = lazy(() => import("@/app/kanban/page"));
const TmuxPage = lazy(() => import("@/app/tmux/page"));
const ExecutionsPage = lazy(() => import("@/app/executions/page"));
const ExecutionDiffPage = lazy(() => import("@/features/diff/ExecutionDiffPage"));
const FilesPage = lazy(() => import("@/app/files/page"));
const TokensPage = lazy(() => import("@/app/tokens/page"));
const HealthPage = lazy(() => import("@/app/health/page"));
const AuditPage = lazy(() => import("@/app/audit/page"));
const SettingsPage = lazy(() => import("@/app/settings/page"));

const MESSAGES = { "en-US": en, "pt-BR": pt } as const;

// Pure derivation for SettingsLocaleSync: an explicit client choice always wins, so the
// settings locale is only adopted while it is unset.
export function settingsLocaleFor(
  explicitLocale: Locale | undefined,
  result: GeneralSettingsResult | undefined,
): Locale | undefined {
  if (explicitLocale !== undefined) return undefined;
  if (result?.ok !== true) return undefined;
  return result.data.locale;
}

// Applying a locale switch is a pure side-effect bundle so the switch path is testable
// without a DOM: persist the explicit choice, update state, and mirror documentElement.lang.
export function applyLocaleSwitch(
  next: Locale,
  hooks: { setExplicitLocale: (locale: Locale) => void; documentElement?: { lang: string } },
): void {
  hooks.setExplicitLocale(next);
  if (hooks.documentElement !== undefined) hooks.documentElement.lang = next;
}

function SettingsLocaleSync({
  explicitLocale,
  onSettingsLocale,
}: {
  explicitLocale: Locale | undefined;
  onSettingsLocale: (locale: Locale | undefined) => void;
}) {
  const result = useGeneralSettings().data;
  const adopted = settingsLocaleFor(explicitLocale, result);
  useEffect(() => {
    onSettingsLocale(adopted);
  }, [adopted, onSettingsLocale]);
  return null;
}

function SettingsErrorBanner() {
  const t = useTranslations();
  const result = useGeneralSettings().data;
  const bannerKey = result ? bannerLabelKey(result) : null;
  if (!bannerKey) return null;
  return (
    <div className="px-4 pt-3 pb-[22px]">
      <SourceWarning label={t(bannerKey)} />
    </div>
  );
}

export function NotFoundPage() {
  const t = useTranslations("shell");
  return (
    <div className="flex min-h-[50vh] flex-col items-center justify-center gap-4">
      <h1 className="font-display text-[28px] font-black text-ink">{t("notFoundTitle")}</h1>
      <Link to="/" className="text-[13px] font-semibold text-brand">
        {t("notFoundBack")}
      </Link>
    </div>
  );
}

function RouteErrorFallback({ onReload }: { onReload?: () => void }) {
  const t = useTranslations("routeError");
  const handleReload = onReload ?? (() => window.location.reload());
  return (
    <div
      data-testid="route-error-fallback"
      role="alert"
      className="flex min-h-[50vh] flex-col items-center justify-center gap-4 px-6 text-center"
    >
      <div className="max-w-md rounded-lg border border-line bg-surface px-6 py-5">
        <h1 className="font-display text-[20px] font-bold text-ink">{t("title")}</h1>
        <p className="mt-2 text-[13px] text-muted">{t("body")}</p>
        <button
          type="button"
          onClick={handleReload}
          className="mt-4 rounded-md border border-line bg-surface-2 px-3.5 py-1.5 text-[12px] font-semibold text-ink hover:bg-surface-3"
        >
          {t("reload")}
        </button>
      </div>
    </div>
  );
}

export class RouteErrorBoundary extends Component<
  { children: ReactNode; onReload?: () => void },
  { hasError: boolean }
> {
  state = { hasError: false };

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError) {
      return <RouteErrorFallback onReload={this.props.onReload} />;
    }
    return this.props.children;
  }
}

export function AppContent({ onRouteErrorReload }: { onRouteErrorReload?: () => void }) {
  const { pathname } = useLocation();
  const [initialTheme] = useState(() => readThemePref());
  const [initialSidebar] = useState(() => readSidebarPref());
  const [explicitLocale, setExplicitLocale] = useState<Locale | undefined>(() => readLocalePref());
  const [settingsLocale, setSettingsLocale] = useState<Locale | undefined>(undefined);
  const locale = resolveEffectiveLocale(explicitLocale, settingsLocale);

  useEffect(() => {
    document.documentElement.lang = locale;
  }, [locale]);

  const spaContext = useMemo(
    () => ({
      setLocale: (next: Locale) =>
        applyLocaleSwitch(next, {
          setExplicitLocale,
          documentElement: typeof document === "undefined" ? undefined : document.documentElement,
        }),
    }),
    [],
  );

  return (
    <SpaLocaleContext.Provider value={spaContext}>
      <IntlProvider locale={locale} messages={MESSAGES[locale]}>
        <Providers>
          <SettingsLocaleSync explicitLocale={explicitLocale} onSettingsLocale={setSettingsLocale} />
          <Shell initialSidebar={initialSidebar} initialTheme={initialTheme}>
            <SettingsErrorBanner />
            <AgentsBanner />
            <RouteErrorBoundary key={pathname} onReload={onRouteErrorReload}>
              <Suspense fallback={null}>
                <Routes>
                  <Route path="/" element={<HomePage />} />
                  <Route path="/kanban" element={<KanbanPage />} />
                  <Route path="/tmux" element={<TmuxPage />} />
                  <Route path="/executions" element={<ExecutionsPage />} />
                  <Route path="/executions/diff" element={<ExecutionDiffPage />} />
                  <Route path="/files" element={<FilesPage />} />
                  <Route path="/tokens" element={<TokensPage />} />
                  <Route path="/health" element={<HealthPage />} />
                  <Route path="/audit" element={<AuditPage />} />
                  <Route path="/settings" element={<SettingsPage />} />
                  <Route path="*" element={<NotFoundPage />} />
                </Routes>
              </Suspense>
            </RouteErrorBoundary>
          </Shell>
        </Providers>
      </IntlProvider>
    </SpaLocaleContext.Provider>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppContent />
    </BrowserRouter>
  );
}
