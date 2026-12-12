import { useEffect, useMemo, useState } from "react";
import { BrowserRouter, Link, Route, Routes } from "react-router";
import { IntlProvider, useTranslations } from "use-intl";
import { Providers } from "@/app/Providers";
import { Shell } from "@/components/Shell";
import { AgentsBanner } from "@/components/AgentsBanner";
import { SourceWarning } from "@/components/mission/SourceWarning";
import HomePage from "@/app/page";
import KanbanPage from "@/app/kanban/page";
import TmuxPage from "@/app/tmux/page";
import ExecutionsPage from "@/app/executions/page";
import ExecutionDiffPage from "@/features/diff/ExecutionDiffPage";
import ExecutionOutputPage from "@/features/output/ExecutionOutputPage";
import FilesPage from "@/app/files/page";
import TokensPage from "@/app/tokens/page";
import HealthPage from "@/app/health/page";
import AuditPage from "@/app/audit/page";
import SettingsPage from "@/app/settings/page";
import { readLocalePref, readSidebarPref, readThemePref, resolveEffectiveLocale } from "@/lib/preferences";
import { bannerLabelKey } from "@/lib/settingsBanner";
import { useGeneralSettings, type GeneralSettingsResult } from "@/lib/settingsQuery";
import type { Locale } from "@/types/settings";
import en from "../../messages/en-US.json";
import pt from "../../messages/pt-BR.json";
import { SpaLocaleContext } from "./SpaLocaleContext";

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

export function AppContent() {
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
            <Routes>
              <Route path="/" element={<HomePage />} />
              <Route path="/kanban" element={<KanbanPage />} />
              <Route path="/tmux" element={<TmuxPage />} />
              <Route path="/executions" element={<ExecutionsPage />} />
              <Route path="/executions/diff" element={<ExecutionDiffPage />} />
              <Route path="/executions/output" element={<ExecutionOutputPage />} />
              <Route path="/files" element={<FilesPage />} />
              <Route path="/tokens" element={<TokensPage />} />
              <Route path="/health" element={<HealthPage />} />
              <Route path="/audit" element={<AuditPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="*" element={<NotFoundPage />} />
            </Routes>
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
