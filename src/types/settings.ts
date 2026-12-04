// Shared settings DTOs. Deliberately pure: no Node or server imports.

export type Locale = "en-US" | "pt-BR";

export type SubscriptionIntegrations = { claude: boolean; codex: boolean; opencodeGo: boolean; agy: boolean };

export type GeneralSettings = {
  ownerName: string;
  locale: Locale;
  reposRoot: string;
  vaultPath: string | null;
  monitoredUnits: { user: string[]; system: string[] };
  integrations: {
    linear: boolean; ttyd: boolean; webhook: boolean;
    agents: { claude: boolean; codex: boolean; opencode: boolean; agy: boolean };
    // Independent experimental quota-meter switches; absent means "derive from agents"
    // (Go's Integrations.Subscriptions is the 1:1 twin).
    subscriptions?: SubscriptionIntegrations;
    classifier: boolean; github: boolean; vault: boolean;
  };
};

export type SettingsResult =
  | { ok: true; data: GeneralSettings }
  | { ok: false; error: "settings-malformed" | "settings-unreadable" };

export type EnvFileState = "ok" | "missing" | "not-regular" | "wrong-owner" | "bad-mode";

// Exact mirror of Go's Integrations.EffectiveSubscriptions().
export function effectiveSubscriptions(integrations: GeneralSettings["integrations"]): SubscriptionIntegrations {
  return integrations.subscriptions ?? {
    claude: integrations.agents.claude,
    codex: integrations.agents.codex,
    opencodeGo: integrations.agents.opencode,
    agy: integrations.agents.agy,
  };
}
