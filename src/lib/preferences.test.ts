import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  LOCALE_STORAGE_KEY,
  SIDEBAR_STORAGE_KEY,
  THEME_STORAGE_KEY,
  readLocalePref,
  readSidebarPref,
  readThemePref,
  resolveEffectiveLocale,
  writeLocalePref,
  writeSidebarPref,
  writeThemePref,
} from "./preferences";

const INDEX_HTML = fileURLToPath(new URL("../../index.html", import.meta.url));
const COOKIE_SUFFIX = ";path=/;max-age=31536000;SameSite=Lax";

type FakeStorage = {
  data: Map<string, string>;
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
};

function memoryStorage(initial: Record<string, string> = {}): FakeStorage {
  const data = new Map(Object.entries(initial));
  return {
    data,
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => {
      data.set(key, value);
    },
  };
}

function deniedStorage(): FakeStorage {
  return {
    data: new Map(),
    getItem: () => {
      throw new Error("SecurityError");
    },
    setItem: () => {
      throw new Error("SecurityError");
    },
  };
}

function install(storage: FakeStorage | undefined, cookie = "") {
  vi.stubGlobal("window", storage === undefined ? {} : { localStorage: storage });
  let jar = cookie;
  const doc = {
    get cookie() {
      return jar;
    },
    set cookie(value: string) {
      jar = jar === "" ? value : `${jar}; ${value}`;
    },
  };
  vi.stubGlobal("document", doc);
  return doc;
}

function bootScriptHarness(storage: FakeStorage | null, cookie: string) {
  const html = readFileSync(INDEX_HTML, "utf8");
  const inline = [...html.matchAll(/<script(?![^>]*type="module")[^>]*>([\s\S]*?)<\/script>/g)]
    .map((match) => match[1])
    .find((src) => src.includes("jax-os.theme"));
  if (inline === undefined) throw new Error("index.html boot script not found");
  const documentElement = { dataset: {} as Record<string, string>, lang: "" };
  const document = { cookie, documentElement };
  // The boot script receives its globals as parameters so it can run in the Node test env.
  new Function("document", "localStorage", inline)(document, storage);
  return documentElement;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("preferences read precedence", () => {
  it("returns defaults with no storage and no cookies", () => {
    install(memoryStorage());
    expect(readThemePref()).toBe("dark");
    expect(readSidebarPref()).toBe("expanded");
    expect(readLocalePref()).toBeUndefined();
  });

  it("a valid localStorage value wins over a valid cookie", () => {
    const storage = memoryStorage({ [THEME_STORAGE_KEY]: "dark" });
    install(storage, "theme=light");
    expect(readThemePref()).toBe("dark");
    expect(storage.data.get(THEME_STORAGE_KEY)).toBe("dark");
  });

  it("falls back to a valid cookie and migrates it into localStorage one-way", () => {
    const storage = memoryStorage();
    install(storage, "theme=light; sidebar=collapsed; locale=pt-BR");
    expect(readThemePref()).toBe("light");
    expect(readSidebarPref()).toBe("collapsed");
    expect(readLocalePref()).toBe("pt-BR");
    expect(storage.data.get(THEME_STORAGE_KEY)).toBe("light");
    expect(storage.data.get(SIDEBAR_STORAGE_KEY)).toBe("collapsed");
    expect(storage.data.get(LOCALE_STORAGE_KEY)).toBe("pt-BR");
  });

  it("ignores invalid localStorage values and falls back to the cookie", () => {
    const storage = memoryStorage({ [THEME_STORAGE_KEY]: "neon", [LOCALE_STORAGE_KEY]: "fr-FR" });
    install(storage, "theme=light; locale=pt-BR");
    expect(readThemePref()).toBe("light");
    expect(readLocalePref()).toBe("pt-BR");
    expect(storage.data.get(THEME_STORAGE_KEY)).toBe("light");
    expect(storage.data.get(LOCALE_STORAGE_KEY)).toBe("pt-BR");
  });

  it("ignores invalid cookie values and falls back to defaults", () => {
    install(memoryStorage(), "theme=neon; sidebar=wide; locale=fr-FR");
    expect(readThemePref()).toBe("dark");
    expect(readSidebarPref()).toBe("expanded");
    expect(readLocalePref()).toBeUndefined();
  });

  it("handles malformed percent-encoded cookies without throwing and preserves valid siblings", () => {
    install(memoryStorage(), "theme=%E0%A4%A; locale=pt-BR; sidebar=collapsed");
    expect(() => readThemePref()).not.toThrow();
    expect(readThemePref()).toBe("dark");
    expect(readLocalePref()).toBe("pt-BR");
    expect(readSidebarPref()).toBe("collapsed");

    install(memoryStorage(), "locale=%ZZ; theme=light; sidebar=%E0%A4%A");
    expect(() => readLocalePref()).not.toThrow();
    expect(readLocalePref()).toBeUndefined();
    expect(readThemePref()).toBe("light");
    expect(readSidebarPref()).toBe("expanded");
  });

  it("storage denied: reads the cookie without throwing and keeps the defaults otherwise", () => {
    install(deniedStorage(), "theme=light; sidebar=hidden; locale=en-US");
    expect(readThemePref()).toBe("light");
    expect(readSidebarPref()).toBe("hidden");
    expect(readLocalePref()).toBe("en-US");
    install(deniedStorage());
    expect(readThemePref()).toBe("dark");
    expect(readSidebarPref()).toBe("expanded");
    expect(readLocalePref()).toBeUndefined();
  });

  it("is SSR-safe: no window means defaults, never a crash", () => {
    expect(readThemePref()).toBe("dark");
    expect(readSidebarPref()).toBe("expanded");
    expect(readLocalePref()).toBeUndefined();
  });
});

describe("preferences writes", () => {
  it("dual-writes localStorage and the coexistence cookie", () => {
    const storage = memoryStorage();
    const doc = install(storage);
    writeThemePref("light");
    writeSidebarPref("hidden");
    writeLocalePref("pt-BR");
    expect(storage.data.get(THEME_STORAGE_KEY)).toBe("light");
    expect(storage.data.get(SIDEBAR_STORAGE_KEY)).toBe("hidden");
    expect(storage.data.get(LOCALE_STORAGE_KEY)).toBe("pt-BR");
    expect(doc.cookie).toContain(`theme=light${COOKIE_SUFFIX}`);
    expect(doc.cookie).toContain(`sidebar=hidden${COOKIE_SUFFIX}`);
    expect(doc.cookie).toContain(`locale=pt-BR${COOKIE_SUFFIX}`);
  });

  it("storage denied: still writes the cookie without throwing", () => {
    const doc = install(deniedStorage());
    expect(() => writeThemePref("light")).not.toThrow();
    expect(doc.cookie).toContain(`theme=light${COOKIE_SUFFIX}`);
  });
});

describe("resolveEffectiveLocale", () => {
  it("prefers a valid explicit locale", () => {
    expect(resolveEffectiveLocale("pt-BR", "en-US")).toBe("pt-BR");
  });
  it("adopts a valid settings locale when no explicit locale is set", () => {
    expect(resolveEffectiveLocale(undefined, "pt-BR")).toBe("pt-BR");
  });
  it("falls back to en-US for unknown settings locales or no input", () => {
    expect(resolveEffectiveLocale(undefined, "fr-FR")).toBe("en-US");
    expect(resolveEffectiveLocale(undefined, undefined)).toBe("en-US");
  });
});

describe("index.html zero-flash boot script", () => {
  it("with storage denied, resolves theme and locale from valid cookies", () => {
    const el = bootScriptHarness(deniedStorage(), "theme=light; locale=pt-BR");
    expect(el.dataset.theme).toBe("light");
    expect(el.lang).toBe("pt-BR");
  });

  it("ignores invalid localStorage values and uses the valid cookies", () => {
    const storage = memoryStorage({ [THEME_STORAGE_KEY]: "neon", [LOCALE_STORAGE_KEY]: "fr-FR" });
    const el = bootScriptHarness(storage, "theme=light; locale=pt-BR");
    expect(el.dataset.theme).toBe("light");
    expect(el.lang).toBe("pt-BR");
  });

  it("falls back to dark and en-US with no storage and no cookies", () => {
    const el = bootScriptHarness(memoryStorage(), "");
    expect(el.dataset.theme).toBe("dark");
    expect(el.lang).toBe("en-US");
  });

  it("handles malformed percent-encoded cookies without throwing and preserves valid siblings", () => {
    const first = bootScriptHarness(memoryStorage(), "theme=%E0%A4%A; locale=pt-BR");
    expect(first.dataset.theme).toBe("dark");
    expect(first.lang).toBe("pt-BR");

    const second = bootScriptHarness(memoryStorage(), "locale=%ZZ; theme=light");
    expect(second.dataset.theme).toBe("light");
    expect(second.lang).toBe("en-US");
  });
});
