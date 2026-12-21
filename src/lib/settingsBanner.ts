import type { GeneralSettings } from "@/types/settings";

// The ONE app-wide banner's label derivation (spec: "ONE app-wide warning banner"):
// settings-malformed|settings-unreadable -> a translation key; valid/absent/unrecognized -> no
// banner (never mislabel unrelated/network failures as unreadable settings).
export function bannerLabelKey(result: { ok: true; data?: unknown } | { ok: false; error: string }): "settings.malformed" | "settings.unreadable" | null {
  if (result.ok) return null;
  if (result.error === "settings-malformed") return "settings.malformed";
  if (result.error === "settings-unreadable") return "settings.unreadable";
  return null;
}

// "none" = no agent on; "no-reviewer" = only OpenCode on (jaxflow review needs claude,
// codex, or agy; builds still work). Unknown / not ok / no agents -> null (the existing banner covers errors).
export function agentsBannerKind(
  result: { ok: boolean; data?: { integrations?: { agents?: GeneralSettings["integrations"]["agents"] } } } | undefined,
): "none" | "no-reviewer" | null {
  const a = result?.ok ? result.data?.integrations?.agents : undefined;
  if (!a) return null;
  if (!a.claude && !a.codex && !a.opencode && !a.agy) return "none";
  if (!a.claude && !a.codex && !a.agy) return "no-reviewer";
  return null;
}
