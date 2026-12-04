import type { BeforeMount, Monaco } from "@monaco-editor/react";

// Resolve a DS custom property (var-chain / rgba / oklch) to an opaque #rrggbb.
// A throwaway probe lets the browser normalize any color form to rgb()/rgba(),
// which we hex-encode — Monaco's defineTheme rejects raw var()/rgba strings.
function resolveHex(varName: string): string {
  if (typeof document === "undefined") return "#000000";
  const probe = document.createElement("span");
  probe.style.color = getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  document.body.appendChild(probe);
  const rgb = getComputedStyle(probe).color.match(/\d+/g);
  probe.remove();
  if (!rgb) return "#000000";
  return "#" + rgb.slice(0, 3).map((n) => (+n).toString(16).padStart(2, "0")).join("");
}

// One Monaco theme, "jax", recomputed from the live DS values. `base` gives sane
// syntax colors, so we override only chrome (bg/fg/gutter) from resolved tokens —
// the single sanctioned place Monaco reads concrete colors. Re-defining in place
// on a theme flip is enough; the observer re-runs this on data-theme change.
// ponytail: 3 overrides, not the full Monaco palette — `base` carries the rest.
export function applyMonacoTheme(monaco: Monaco) {
  const light = document.documentElement.dataset.theme === "light";
  monaco.editor.defineTheme("jax", {
    base: light ? "vs" : "vs-dark",
    inherit: true,
    rules: [],
    colors: {
      "editor.background": resolveHex("--surface"),
      "editor.foreground": resolveHex("--body-ink"),
      "editorLineNumber.foreground": resolveHex("--text-muted"),
    },
  });
  monaco.editor.setTheme("jax");
}

export const beforeMonacoMount: BeforeMount = (monaco) => applyMonacoTheme(monaco);
