import type { SidebarMode } from "@/lib/nav";
import type { Locale } from "@/server/settings";

export type Theme = "dark" | "light";

export const THEME_STORAGE_KEY = "jax-os.theme";
export const SIDEBAR_STORAGE_KEY = "jax-os.sidebar";
export const LOCALE_STORAGE_KEY = "jax-os.locale";

const THEMES: readonly Theme[] = ["dark", "light"];
const SIDEBAR_MODES: readonly SidebarMode[] = ["expanded", "collapsed", "hidden"];
const LOCALES: readonly Locale[] = ["pt-BR", "en-US"];
const COOKIE_SUFFIX = ";path=/;max-age=31536000;SameSite=Lax";

function isTheme(value: string): value is Theme {
  return (THEMES as readonly string[]).includes(value);
}

function isSidebarMode(value: string): value is SidebarMode {
  return (SIDEBAR_MODES as readonly string[]).includes(value);
}

function isLocale(value: string): value is Locale {
  return (LOCALES as readonly string[]).includes(value);
}

function readCookie(name: string): string | undefined {
  if (typeof document === "undefined") return undefined;
  for (const part of document.cookie.split(";")) {
    const trimmed = part.trim();
    const eq = trimmed.indexOf("=");
    if (eq < 0) continue;
    if (trimmed.slice(0, eq) === name) {
      try {
        return decodeURIComponent(trimmed.slice(eq + 1));
      } catch {
        return undefined;
      }
    }
  }
  return undefined;
}

function writeCookie(name: string, value: string): void {
  if (typeof document === "undefined") return;
  document.cookie = `${name}=${value}${COOKIE_SUFFIX}`;
}

function readStorage(key: string): string | undefined {
  try {
    return window.localStorage.getItem(key) ?? undefined;
  } catch {
    return undefined;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // restricted storage: the dual-write cookie still carries the preference
  }
}

function readPref<T extends string>(key: string, cookieName: string, valid: (value: string) => value is T): T | undefined {
  if (typeof window === "undefined") return undefined;
  const stored = readStorage(key);
  if (stored !== undefined && valid(stored)) return stored;
  const fromCookie = readCookie(cookieName);
  if (fromCookie !== undefined && valid(fromCookie)) {
    writeStorage(key, fromCookie);
    return fromCookie;
  }
  return undefined;
}

export function readThemePref(): Theme {
  return readPref(THEME_STORAGE_KEY, "theme", isTheme) ?? "dark";
}

export function readSidebarPref(): SidebarMode {
  return readPref(SIDEBAR_STORAGE_KEY, "sidebar", isSidebarMode) ?? "expanded";
}

export function readLocalePref(): Locale | undefined {
  return readPref(LOCALE_STORAGE_KEY, "locale", isLocale);
}

export function writeThemePref(value: Theme): void {
  writeStorage(THEME_STORAGE_KEY, value);
  writeCookie("theme", value);
}

export function writeSidebarPref(value: SidebarMode): void {
  writeStorage(SIDEBAR_STORAGE_KEY, value);
  writeCookie("sidebar", value);
}

export function writeLocalePref(value: Locale): void {
  writeStorage(LOCALE_STORAGE_KEY, value);
  writeCookie("locale", value);
}

// Same precedence as src/i18n/request.ts: valid explicit pref > valid settings locale > en-US.
export function resolveEffectiveLocale(explicit: Locale | undefined, settingsLocale: string | undefined): Locale {
  if (explicit !== undefined && isLocale(explicit)) return explicit;
  if (settingsLocale !== undefined && isLocale(settingsLocale)) return settingsLocale;
  return "en-US";
}
