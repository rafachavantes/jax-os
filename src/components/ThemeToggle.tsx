"use client";

import { Moon, Sun } from "lucide-react";
import { useTranslations } from "use-intl";
import { useState } from "react";
import { writeThemePref } from "@/lib/preferences";
import type { Theme } from "@/lib/preferences";

export type { Theme };

export function ThemeToggle({ initial }: { initial: Theme }) {
  const [theme, setTheme] = useState<Theme>(initial);
  const t = useTranslations("shell");

  function toggle() {
    const next: Theme = theme === "dark" ? "light" : "dark";
    setTheme(next);
    document.documentElement.dataset.theme = next;
    writeThemePref(next);
  }

  return (
    <button
      onClick={toggle}
      aria-label={t("toggleTheme")}
      className="flex h-9 w-9 items-center justify-center rounded-full border border-line bg-surface-2 text-body-ink transition-transform active:scale-95"
    >
      {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
    </button>
  );
}
