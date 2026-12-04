// Shared settings DTOs. Deliberately pure: no Node or server imports.

export type Locale = "en-US" | "pt-BR";

export type GeneralSettings = {
  ownerName: string;
  locale: Locale;
  reposRoot: string;
  vaultPath: string | null;
  monitoredUnits: { user: string[]; system: string[] };
  integrations: {
    linear: boolean; ttyd: boolean; webhook: boolean;
    agents: { claude: boolean; codex: boolean; opencode: boolean; agy: boolean };
    classifier: boolean; github: boolean; vault: boolean;
  };
};

export type SettingsResult =
  | { ok: true; data: GeneralSettings }
  | { ok: false; error: "settings-malformed" | "settings-unreadable" };

export type EnvFileState = "ok" | "missing" | "not-regular" | "wrong-owner" | "bad-mode";
