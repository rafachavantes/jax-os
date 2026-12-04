"use client";

import { useState } from "react";
import { useTranslations } from "use-intl";
import { useGeneralSettings, useUpdateGeneralSettingsMutation, type GeneralSettings, type GeneralSettingsPatch } from "../../lib/settingsQuery";
import { effectiveSubscriptions, type SubscriptionIntegrations } from "../../types/settings";
import { Switch } from "../Switch";
import { SourceWarning } from "../mission/SourceWarning";
import { toolStyles as css } from "./toolStyles";

// Same shape as server/settings.ts's defaultSettings() — kept local (not imported) so this
// client component never pulls in the node:fs-touching server module (F1: settings-malformed
// renders the form backed by these, so saving with no further edits still repairs the file via
// PUT's merge-onto-defaults).
const DEFAULT_SETTINGS: GeneralSettings = {
  ownerName: "", locale: "en-US", reposRoot: "", vaultPath: null,
  monitoredUnits: { user: [], system: [] },
  integrations: {
    linear: false, ttyd: false, webhook: false,
    agents: { claude: false, codex: false, opencode: false, agy: false },
    classifier: false, github: false, vault: false,
  },
};

type Integrations = GeneralSettings["integrations"];
type SubscriptionKey = keyof SubscriptionIntegrations;
const BOOL_INTEGRATION_KEYS = ["linear", "ttyd", "webhook", "classifier", "github", "vault"] as const;
const AGENT_KEYS = ["claude", "codex", "opencode", "agy"] as const;
const SUBSCRIPTION_KEYS = ["claude", "codex", "opencodeGo", "agy"] as const;

// First toggle on an inherited profile seeds ALL 4 meters from the effective switches and
// flips only the clicked one, preserving the other 3 inherited values.
export function toggleSubscription(
  integrations: Integrations,
  provider: SubscriptionKey,
): Integrations {
  const effective = effectiveSubscriptions(integrations);
  return { ...integrations, subscriptions: { ...effective, [provider]: !effective[provider] } };
}

const sameList = (a: string[], b: string[]): boolean => a.length === b.length && a.every((value, index) => value === b[index]);

// A normal save sends ONLY the dirty field(s) relative to the draft's opening baseline, so
// concurrent saves to other keys survive the server's per-key merge even if the query cache
// refreshed while the draft was open. For subscriptions, emit ONLY providers explicitly
// toggled by the user (`dirtySubs`). A malformed-file repair sends the full 6-key object.
export function buildGeneralSettingsPatch(
  current: GeneralSettings,
  baseline: GeneralSettings | null,
  malformed: boolean,
  dirtySubs?: ReadonlySet<SubscriptionKey>,
): GeneralSettingsPatch {
  if (malformed || !baseline) return current;
  const patch: GeneralSettingsPatch = {};
  if (current.ownerName !== baseline.ownerName) patch.ownerName = current.ownerName;
  if (current.locale !== baseline.locale) patch.locale = current.locale;
  if (current.reposRoot !== baseline.reposRoot) patch.reposRoot = current.reposRoot;
  if (current.vaultPath !== baseline.vaultPath) patch.vaultPath = current.vaultPath;
  const units: Partial<GeneralSettings["monitoredUnits"]> = {};
  if (!sameList(current.monitoredUnits.user, baseline.monitoredUnits.user)) units.user = current.monitoredUnits.user;
  if (!sameList(current.monitoredUnits.system, baseline.monitoredUnits.system)) units.system = current.monitoredUnits.system;
  if (Object.keys(units).length > 0) patch.monitoredUnits = units;
  const integrations: NonNullable<GeneralSettingsPatch["integrations"]> = {};
  for (const key of BOOL_INTEGRATION_KEYS) {
    if (current.integrations[key] !== baseline.integrations[key]) integrations[key] = current.integrations[key];
  }
  const agents: Partial<GeneralSettings["integrations"]["agents"]> = {};
  for (const key of AGENT_KEYS) {
    if (current.integrations.agents[key] !== baseline.integrations.agents[key]) agents[key] = current.integrations.agents[key];
  }
  if (Object.keys(agents).length > 0) integrations.agents = agents;
  const currentSubs = effectiveSubscriptions(current.integrations);
  const subscriptions: Partial<SubscriptionIntegrations> = {};
  if (dirtySubs) {
    for (const key of SUBSCRIPTION_KEYS) {
      if (dirtySubs.has(key)) subscriptions[key] = currentSubs[key];
    }
  } else if (current.integrations.subscriptions !== undefined || baseline.integrations.subscriptions !== undefined) {
    const baselineSubs = effectiveSubscriptions(baseline.integrations);
    for (const key of SUBSCRIPTION_KEYS) {
      if (currentSubs[key] !== baselineSubs[key]) subscriptions[key] = currentSubs[key];
    }
  }
  if (Object.keys(subscriptions).length > 0) integrations.subscriptions = subscriptions;
  if (Object.keys(integrations).length > 0) patch.integrations = integrations;
  return patch;
}

// one switch per agent. `credentialKey` is the read-only meter status field of the
// settings route (its API field names did not change: the OpenCode GO field is still `opencodeGo`).
// The agy row's badge reflects the Gemini quota meter credential (Antigravity OAuth token).
const AGENT_ROWS: { flag: string; labelKey: string; agent: keyof Integrations["agents"]; credentialKey?: "claude" | "codex" | "opencodeGo" | "agy" }[] = [
  { flag: "agentClaude", labelKey: "general.agentClaudeLabel", agent: "claude", credentialKey: "claude" },
  { flag: "agentCodex", labelKey: "general.agentCodexLabel", agent: "codex", credentialKey: "codex" },
  { flag: "agentOpenCode", labelKey: "general.agentOpenCodeLabel", agent: "opencode", credentialKey: "opencodeGo" },
  { flag: "agentAgy", labelKey: "general.agentAgyLabel", agent: "agy", credentialKey: "agy" },
];

const INTEGRATION_ROWS: {
  flag: string;
  labelKey: string;
  get: (i: Integrations) => boolean;
  set: (i: Integrations, v: boolean) => Integrations;
}[] = [
  { flag: "linear", labelKey: "general.linearLabel", get: (i) => i.linear, set: (i, v) => ({ ...i, linear: v }) },
  { flag: "ttyd", labelKey: "general.ttydLabel", get: (i) => i.ttyd, set: (i, v) => ({ ...i, ttyd: v }) },
  { flag: "classifier", labelKey: "general.classifierLabel", get: (i) => i.classifier, set: (i, v) => ({ ...i, classifier: v }) },
  { flag: "github", labelKey: "general.githubLabel", get: (i) => i.github, set: (i, v) => ({ ...i, github: v }) },
  { flag: "vault", labelKey: "general.vaultLabel", get: (i) => i.vault, set: (i, v) => ({ ...i, vault: v }) },
];

// Experimental quota meters, independent from the agent switches (Go's
// Integrations.Subscriptions). Toggling one seeds all 4 from effectiveSubscriptions so the
// other 3 inherited values are preserved.
const SUBSCRIPTION_ROWS: { flag: string; labelKey: string; provider: keyof NonNullable<GeneralSettings["integrations"]["subscriptions"]> }[] = [
  { flag: "subsClaude", labelKey: "general.subsClaudeLabel", provider: "claude" },
  { flag: "subsCodex", labelKey: "general.subsCodexLabel", provider: "codex" },
  { flag: "subsOpenCode", labelKey: "general.subsOpenCodeLabel", provider: "opencodeGo" },
  { flag: "subsAgy", labelKey: "general.subsAgyLabel", provider: "agy" },
];

export function GeneralSettingsSection() {
  const t = useTranslations("tools");
  const query = useGeneralSettings();
  const update = useUpdateGeneralSettingsMutation();
  const [draft, setDraft] = useState<GeneralSettings | null>(null);
  const [draftBase, setDraftBase] = useState<GeneralSettings | null>(null);
  const [dirtySubs, setDirtySubs] = useState<ReadonlySet<SubscriptionKey>>(() => new Set());
  const [pending, setPending] = useState(false);
  const [failed, setFailed] = useState(false);
  const server = query.data?.ok ? query.data.data : null;
  // Review 776d86ce35fa F1: settings-unreadable is an OS-level read failure (no bytes to trust,
  // the PUT route refuses it too) — a plain refusal, no form. settings-malformed IS a file the
  // owner can repair from here: the form renders backed by defaults, and saving with no further
  // edits is enough (PUT merges the (empty) patch onto its own schema defaults).
  const malformed = query.data !== undefined && !query.data.ok && query.data.error === "settings-malformed";
  const unreadable = query.data !== undefined && !query.data.ok && query.data.error === "settings-unreadable";
  const current = draft ?? server ?? (malformed ? DEFAULT_SETTINGS : null);
  // Read-only, never draftable: comes from the route's env-var check, not from settings.json.
  const webhookConfigured = query.data?.ok ? query.data.webhookConfigured : false;
  const envFileState = query.data?.ok ? query.data.envFileState : "missing";
  const credentialsConfigured = query.data?.ok ? query.data.credentialsConfigured : undefined;

  function editDraft(next: GeneralSettings, toggledSub?: SubscriptionKey) {
    // Capture the exact opening baseline (live server snapshot, or DEFAULT_SETTINGS when opened
    // in malformed-file repair mode). If another session repairs the file before Save, `malformed`
    // flips to false and Save diffs only explicit edits against this baseline instead of sending
    // all 6 defaults and clobbering the repaired file.
    if (draft === null) setDraftBase(server ?? (malformed ? DEFAULT_SETTINGS : null));
    setDraft(next);
    if (toggledSub !== undefined) {
      setDirtySubs((prev) => {
        if (prev.has(toggledSub)) return prev;
        const copy = new Set(prev);
        copy.add(toggledSub);
        return copy;
      });
    }
  }

  function save() {
    if (!current || pending) return;
    setPending(true);
    setFailed(false);
    const patch = buildGeneralSettingsPatch(current, draft ? draftBase : server, malformed, dirtySubs);
    update.mutate(patch, {
      onSuccess: (res) => {
        if (res.ok) {
          setDraft(null);
          setDraftBase(null);
          setDirtySubs(new Set());
        } else {
          setFailed(true);
        }
      },
      onError: () => setFailed(true),
      onSettled: () => setPending(false),
    });
  }

  if (unreadable) return <SourceWarning label={t("general.settingsUnreadable")} />;
  if (!current) return null; // loading — same quiet-until-loaded convention as other sections
  return (
    <div className={`${css.card} p-5`}>
      {malformed ? (
        <SourceWarning label={t("general.settingsMalformed")} aside={t("general.settingsMalformedRepair")} />
      ) : null}
      <div className={`${css.sectionHeading} ${css.sectionHeadingGap}`}><h2>{t("general.ownerHeading")}</h2></div>
      <div className={css.formGrid}>
        <label className={css.field}>
          {t("general.ownerLabel")}
          <input name="ownerName" value={current.ownerName} onChange={(e) => editDraft({ ...current, ownerName: e.target.value })} />
        </label>
        <label className={css.field}>
          {t("general.localeLabel")}
          <select name="locale" value={current.locale} onChange={(e) => editDraft({ ...current, locale: e.target.value as GeneralSettings["locale"] })}>
            <option value="en-US">English</option>
            <option value="pt-BR">Português</option>
          </select>
        </label>
      </div>
      <div className={`${css.sectionHeading} ${css.sectionHeadingGap}`}><h2>{t("general.pathsHeading")}</h2></div>
      <div className={css.formGrid}>
        <label className={`${css.field} ${css.full}`}>
          {t("general.reposRootLabel")}
          <input name="reposRoot" value={current.reposRoot} onChange={(e) => editDraft({ ...current, reposRoot: e.target.value })} />
        </label>
        <label className={`${css.field} ${css.full}`}>
          {t("general.vaultPathLabel")} <span className={css.optional}>{t("optional")}</span>
          <input name="vaultPath" value={current.vaultPath ?? ""} onChange={(e) => editDraft({ ...current, vaultPath: e.target.value || null })} />
        </label>
      </div>
      <div className={`${css.sectionHeading} ${css.sectionHeadingGap}`}><h2>{t("general.monitoringHeading")}</h2></div>
      {/* monitoredUnits.user/.system: one textarea each, newline-delimited — simplest working
          input for a small string list (ponytail: no drag/drop chip widget for two short lists). */}
      <div className={css.formGrid}>
        <label className={`${css.field} ${css.full}`}>
          {t("general.monitoredUserLabel")}
          <textarea name="monitoredUnitsUser" value={current.monitoredUnits.user.join("\n")}
            onChange={(e) => editDraft({ ...current, monitoredUnits: { ...current.monitoredUnits, user: e.target.value.split("\n").map((s) => s.trim()).filter(Boolean) } })} />
        </label>
        <label className={`${css.field} ${css.full}`}>
          {t("general.monitoredSystemLabel")}
          <textarea name="monitoredUnitsSystem" value={current.monitoredUnits.system.join("\n")}
            onChange={(e) => editDraft({ ...current, monitoredUnits: { ...current.monitoredUnits, system: e.target.value.split("\n").map((s) => s.trim()).filter(Boolean) } })} />
        </label>
      </div>
      <div className={`${css.sectionHeading} ${css.sectionHeadingGap}`}><h2>{t("general.notificationsHeading")}</h2></div>
      {/* Spec's Notifications row: the editable integrations.webhook toggle (same as every other
          integration flag below) PLUS a read-only configured/missing status for the two env vars
          the webhook actually needs. No URL/secret field — those live in .env, owned by the integrations settings. */}
      <div className={css.integrationRow} data-integration="webhook">
        <span>
          {t("general.webhookLabel")}{" "}
          <span data-webhook-status={webhookConfigured ? "configured" : "missing"} className={css.optional}>
            {webhookConfigured ? t("general.webhookConfiguredStatus") : t("general.webhookMissingStatus")}
          </span>{" "}
          <span data-env-file-status={envFileState} className={css.optional}>
            {t(`general.envFileStatus.${envFileState}`)}
          </span>
        </span>
        <Switch checked={current.integrations.webhook} aria-label={t("general.webhookLabel")}
          onChange={() => editDraft({ ...current, integrations: { ...current.integrations, webhook: !current.integrations.webhook } })} />
      </div>
      <div className={`${css.sectionHeading} ${css.sectionHeadingGap}`}><h2>{t("general.agentsHeading")}</h2></div>
      <p className={css.hint}>{t("general.agentsHint")}</p>
      {AGENT_ROWS.map((row) => {
        const on = current.integrations.agents[row.agent];
        const metered = row.credentialKey ? credentialsConfigured?.[row.credentialKey] : undefined;
        return (
          <div key={row.flag} className={css.integrationRow} data-integration={row.flag}>
            <span>
              {t(row.labelKey)}{" "}
              {row.credentialKey ? (
                <span data-credential-status={metered ? "configured" : "missing"} className={css.optional}>
                  {metered ? t("general.meterConfiguredStatus") : t("general.meterMissingStatus")}
                </span>
              ) : null}
            </span>
            <Switch checked={on} aria-label={t(row.labelKey)}
              onChange={() => editDraft({ ...current, integrations: { ...current.integrations, agents: { ...current.integrations.agents, [row.agent]: !on } } })} />
          </div>
        );
      })}
      <div className={`${css.sectionHeading} ${css.sectionHeadingGap}`}><h2>{t("general.subsHeading")}</h2></div>
      <p className={css.hint}>{t("general.subsHint")}</p>
      {SUBSCRIPTION_ROWS.map((row) => {
        const effective = effectiveSubscriptions(current.integrations);
        return (
          <div key={row.flag} className={css.integrationRow} data-integration={row.flag}>
            <span>{t(row.labelKey)}</span>
            <Switch checked={effective[row.provider]} aria-label={t(row.labelKey)}
              onChange={() => editDraft({ ...current, integrations: toggleSubscription(current.integrations, row.provider) }, row.provider)} />
          </div>
        );
      })}
      <div className={`${css.sectionHeading} ${css.sectionHeadingGap}`}><h2>{t("general.integrationsHeading")}</h2></div>
      {INTEGRATION_ROWS.map((row) => (
        <div key={row.flag} className={css.integrationRow} data-integration={row.flag}>
          <span>{t(row.labelKey)}</span>
          <Switch checked={row.get(current.integrations)} aria-label={t(row.labelKey)}
            onChange={() => editDraft({ ...current, integrations: row.set(current.integrations, !row.get(current.integrations)) })} />
        </div>
      ))}
      <div className={css.savebar}>
        <span className={`${css.saveState} ${draft ? css.dirty : ""}`}>{draft ? t("dirtyState") : t("cleanState")}</span>
        <div className={css.actionRow}>
          <button type="button" disabled={(!draft && !malformed) || pending} onClick={() => void save()}
            className="rounded-md bg-brand px-3 py-1.5 text-[12.5px] font-medium text-on-brand disabled:opacity-60">
            {pending ? t("saving") : t("save")}
          </button>
        </div>
      </div>
      {failed ? <p className="text-[11.5px] text-danger">{t("general.saveFailed")}</p> : null}
    </div>
  );
}
