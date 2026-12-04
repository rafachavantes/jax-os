"use client";

import { createContext, useContext } from "react";
import type { Locale } from "@/server/settings";

export type SpaLocaleContextValue = {
  setLocale: (next: Locale) => void;
};

export const SpaLocaleContext = createContext<SpaLocaleContextValue | null>(null);

export function useSpaLocale(): SpaLocaleContextValue | null {
  return useContext(SpaLocaleContext);
}
