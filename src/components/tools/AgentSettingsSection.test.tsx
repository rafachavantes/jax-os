import { createElement } from "react";
import { IntlProvider } from "use-intl";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { BOOTSTRAP_DRAFT, type ConnectionChoice, type EditorRevision, type SettingsDraft } from "@/lib/agent-settings";
import type { ToolsDraftApi, ToolsDraftState } from "./ToolsDraftProvider";
import pt from "../../../messages/pt-BR.json";
import en from "../../../messages/en-US.json";

const harness = vi.hoisted(() => ({
  api: {} as unknown,
  query: { data: undefined as unknown, isError: false, dataUpdatedAt: 0, error: undefined as unknown },
  settings: { data: undefined as unknown },
}));

vi.mock("@tanstack/react-query", () => ({
  useMutation: () => ({ mutate: vi.fn(), mutateAsync: vi.fn(), isPending: false, isError: false, error: null }),
  useQuery: (opts?: { queryKey?: unknown[] }) => (opts?.queryKey?.[0] === "settings" ? harness.settings : harness.query),
  useQueryClient: () => ({ invalidateQueries: vi.fn() }),
}));
vi.mock("./ToolsDraftProvider", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./ToolsDraftProvider")>();
  return { ...actual, useToolsDraft: () => harness.api as never };
});

import { AgentSettingsSection } from "./AgentSettingsSection";
import { classifyWrite, applyToolsServerState, markToolsSavedState } from "./ToolsDraftProvider";

const REV: EditorRevision = {
  settings: "a".repeat(32),
  sources: { "opencode.json": "absent", "opencode.jsonc": "absent" },
};

type AgentsFixture = { claude: boolean; codex: boolean; opencode: boolean; agy: boolean };
const A = (claude: boolean, codex: boolean, opencode: boolean, agy = false): AgentsFixture => ({
  claude, codex, opencode, agy,
});

function connection(id: string, adapter: string, modelId: string, efforts: string[]): ConnectionChoice {
  return {
    id,
    label: id,
    adapter,
    base_url: null,
    auth: "api-key",
    health: "registered",
    credential: { kind: "native" },
    editable: true,
    reason: null,
    used_by: [],
    models: [
      { id: modelId, label: modelId, origin: "catalog", efforts, no_effort: false, compatible: true, reason: null, context: null, effort_template: null },
    ],
  };
}

// BOOTSTRAP_DRAFT ships no builder model; this is a draft where the user has picked both.
function chosenDraft(): typeof BOOTSTRAP_DRAFT {
  const d = JSON.parse(JSON.stringify(BOOTSTRAP_DRAFT)) as typeof BOOTSTRAP_DRAFT;
  d.builders.default = { ...d.builders.default, connection: "xai", model: "grok-4.6", effort: "xhigh" };
  d.builders.fallback = {
    ...d.builders.fallback, connection: "openrouter", model: "deepseek/deepseek-v4-flash-0731", effort: "high",
    routing: { sort: "price", allow_fallbacks: true },
  };
  return d;
}

function withRouting(routing: Partial<SettingsDraft["reviewer_routing"]>): SettingsDraft {
  const d = chosenDraft();
  d.reviewer_routing = { ...d.reviewer_routing, ...routing };
  return d;
}

function api(over: Partial<ToolsDraftApi> = {}): ToolsDraftApi {
  return {
    dirty: true,
    conflict: false,
    draft: chosenDraft(),
    baseline: JSON.parse(JSON.stringify(BOOTSTRAP_DRAFT)),
    revision: REV,
    connections: [
      connection("xai", "xai", "grok-4.6", ["high", "xhigh"]),
      connection("openrouter", "openrouter", "deepseek/deepseek-v4-flash-0731", ["high"]),
    ],
    settingsPresent: true,
    buildersPresent: true,
    busy: false,
    resetEpoch: 0,
    setBusy: vi.fn(),
    setDraft: vi.fn(),
    discard: vi.fn(),
    applyServer: vi.fn(),
    markSaved: vi.fn(),
    credential: null,
    openCredential: vi.fn(),
    closeCredential: vi.fn(),
    ...over,
  };
}

function render(current: ToolsDraftApi, locale: "pt-BR" | "en-US" = "pt-BR", agents?: AgentsFixture) {
  harness.api = current;
  harness.settings = agents ? { data: { ok: true, data: { integrations: { agents } } } } : { data: undefined };
  harness.query = {
    data: {
      ok: true,
      data: {
        editor_revision: REV,
        settings: current.settingsPresent
          ? { revision: REV.settings, builders: current.buildersPresent ? current.draft.builders : null }
          : null,
        draft: current.draft,
        connections: current.connections,
      },
    },
    isError: false,
    dataUpdatedAt: 0,
    error: undefined,
  };
  return renderToStaticMarkup(createElement(IntlProvider, {
    locale,
    messages: locale === "pt-BR" ? pt : en,
    timeZone: "UTC",
    children: createElement(AgentSettingsSection, { active: true }),
  }));
}

function buttonDisabled(html: string, testid: string): boolean {
  const match = html.match(new RegExp(`data-testid="${testid}"[^>]*`));
  return !!match && / disabled(=""|>)/.test(match[0]);
}

function draftWith(over: { connection?: string; model?: string } = {}) {
  const d = chosenDraft();
  if (over.connection) d.builders.default.connection = over.connection;
  if (over.model !== undefined) d.builders.default.model = over.model;
  return d;
}

function tag(html: string, testid: string): string {
  return html.match(new RegExp(`<[^>]*data-testid="${testid}"[^>]*>`))?.[0] ?? "";
}

function group(html: string, label: string): string {
  return html.match(new RegExp(`<div role="group" aria-label="${label}"[^>]*>(.*?)</div>`))?.[1] ?? "";
}

function decodeHtml(html: string): string {
  return html
    .replaceAll("&amp;", "&")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&#x27;", "'");
}

function message(template: string, params: Record<string, string>): string {
  return Object.entries(params).reduce(
    (text, [key, value]) => text.replaceAll(`{${key}}`, value),
    template,
  );
}

describe("AgentSettingsSection empty builder profiles", () => {
  it("asks the user to choose a model and keeps Save disabled", () => {
    const empty = JSON.parse(JSON.stringify(BOOTSTRAP_DRAFT));
    const html = render(api({ draft: empty }), "en-US");
    expect(html).toContain('data-testid="choose-model-default"');
    expect(html).toContain(en.tools.modelChoose);
    expect(buttonDisabled(html, "agent-save")).toBe(true);
  });
});

describe("AgentSettingsSection direct save", () => {
  it("offers Save and Discard and no preview UI", () => {
    const html = render(api());
    expect(html).toContain('data-testid="agent-save"');
    expect(html).toContain('data-testid="agent-discard"');
    expect(html).not.toContain(pt.tools.previewStale);
    expect(html).not.toContain('data-testid="agent-preview"');
  });

  it("enables a dirty valid save without any preview", () => {
    const html = render(api({ dirty: true }));
    expect(buttonDisabled(html, "agent-save")).toBe(false);
  });

  it("keeps an unchanged save disabled", () => {
    const html = render(api({ dirty: false }));
    expect(buttonDisabled(html, "agent-save")).toBe(true);
  });

  it("blocks save while busy or invalid", () => {
    expect(buttonDisabled(render(api({ busy: true })), "agent-save")).toBe(true);
    expect(buttonDisabled(render(api({ connections: [] })), "agent-save")).toBe(true);
  });

  it("initial activation shows the inline acknowledgement and stays disabled until acknowledged", () => {
    const html = render(api({ settingsPresent: false, buildersPresent: false, dirty: false }));
    expect(html).toContain(pt.tools.activationAcknowledge);
    expect(html).toContain('type="checkbox"');
    expect(buttonDisabled(html, "agent-save")).toBe(true);
  });

  it("does not show the acknowledgement for normal saves", () => {
    expect(render(api({ settingsPresent: true, buildersPresent: true }))).not.toContain(pt.tools.activationAcknowledge);
  });

  it("offers reconcile only under conflict with OpenCode on", () => {
    expect(render(api({ conflict: true }), "pt-BR", A(true, true, true, true))).toContain('data-testid="agent-reconcile"');
    expect(render(api({ conflict: true }), "pt-BR", A(true, true, false, true))).not.toContain('data-testid="agent-reconcile"');
    expect(render(api())).not.toContain('data-testid="agent-reconcile"');
  });
});

describe("Agent model inputs and builder controls", () => {
  it("renders OpenRouter as a plain text field with no list or datalist", () => {
    const html = render(api({
      draft: draftWith({ connection: "openrouter", model: "deepseek/deepseek-v4-flash-0731" }),
    }));
    expect(html).toContain('type="text"');
    expect(html).not.toContain("models-default");
    expect(html).not.toContain("<datalist");
  });

  it("renders configured-model search for non-OpenRouter connections", () => {
    const html = render(api());
    expect(html).toContain('type="search"');
    expect(html).toContain('list="models-default"');
    expect(html).toContain('<datalist id="models-default"');
  });

  it("always offers the blank provider-default effort option", () => {
    const html = render(api());
    expect(html).toContain(`>${pt.tools.effortDefault}<`);
  });

  it("keeps an unavailable saved connection and model visible", () => {
    const html = render(api({ draft: draftWith({ connection: "ghost", model: "ghost-model" }) }));
    expect(html).toContain('value="ghost"');
    expect(html).toContain(pt.tools.unavailableShort);
    expect(html).toContain(pt.tools.modelUnavailable);
    expect(html).toContain(pt.tools.manageConnection);
  });

  it("renders both manage-connection actions as outlined buttons", () => {
    const buttons = render(api()).match(new RegExp(`<button\\b[^>]*>${pt.tools.manageConnection} →<\\/button>`, "g")) ?? [];
    expect(buttons).toHaveLength(2);
    for (const button of buttons) expect(button).toContain("border border-line");
  });

  it("renders the Builder and Reviewers headings with the runtime badge only on the builder", () => {
    const html = render(api());
    expect(html).toContain(pt.tools.builderHeading);
    expect(html).toContain(pt.tools.builderSubtitle);
    expect(html).toContain("opencode-builder");
    expect(html).toContain(pt.tools.reviewersHeading);
    expect(html).not.toContain("Papéis fixos");
    expect(html).toContain(pt.tools.builderFlowNote);
  });
});

describe("Agents tab follows the agent switches", () => {
  it("OpenCode off: the builder section is replaced by one muted line", () => {
    const html = render(api(), "pt-BR", A(true, true, false));
    expect(html).toContain(pt.tools.builderOff);
    expect(html).not.toContain("opencode-builder");
    expect(html).not.toContain(pt.tools.builderFlowNote);
    expect(html).toContain(pt.tools.reviewersHeading);
  });

  it("OpenCode on keeps the builder cards and has no builderOff line", () => {
    const html = render(api(), "pt-BR", A(true, true, true));
    expect(html).toContain("opencode-builder");
    expect(html).not.toContain(pt.tools.builderOff);
  });

  it("OpenCode off: an invalid hidden builder does not block a valid reviewer save", () => {
    const reviewerDirty = api({ draft: withRouting({ claude: "claude" }), connections: [] });
    expect(buttonDisabled(render(reviewerDirty, "pt-BR", A(true, true, false)), "agent-save")).toBe(false);
    // Builder-only pending edits stay hidden and do not enable a reviewers-only save.
    const builderOnlyDirty = api({ connections: [] });
    expect(buttonDisabled(render(builderOnlyDirty, "pt-BR", A(true, true, false)), "agent-save")).toBe(true);
  });

  it("OpenCode on: an invalid builder still blocks save", () => {
    const bad = api({ connections: [] });
    expect(buttonDisabled(render(bad, "pt-BR", A(true, true, true)), "agent-save")).toBe(true);
  });

  it("renders the default builder brand badge and top-only card border without conflicting color utilities", () => {
    const html = render(api(), "pt-BR", A(true, true, true));
    const primaryBadge = html.match(new RegExp(`<span class="([^"]+)">${pt.tools.profilePrimary}</span>`));
    const fallbackBadge = html.match(new RegExp(`<span class="([^"]+)">${pt.tools.profileAlternative}</span>`));
    expect(primaryBadge).not.toBeNull();
    expect(fallbackBadge).not.toBeNull();
    const primaryTokens = primaryBadge![1].split(/\s+/);
    const fallbackTokens = fallbackBadge![1].split(/\s+/);
    expect(primaryTokens).toContain("bg-brand-soft");
    expect(primaryTokens).toContain("border-brand-soft-border");
    expect(primaryTokens).toContain("text-brand");
    expect(primaryTokens).not.toContain("border-line");
    expect(primaryTokens).not.toContain("text-muted");
    expect(fallbackTokens).toContain("border-line");
    expect(fallbackTokens).toContain("text-muted");
    expect(fallbackTokens).not.toContain("bg-brand-soft");
    expect(fallbackTokens).not.toContain("text-brand");
    const builderCard = html.match(/<article class="([^"]*builderCard[^"]*)"/);
    expect(builderCard).not.toBeNull();
    const cardTokens = builderCard![1].split(/\s+/);
    expect(cardTokens).toContain("border-t-line-strong");
    expect(cardTokens).not.toContain("border-line-strong");
  });
});

describe("Option A Reviewers card", () => {
  it("lists only enabled reviewer agents per enabled tech lead", () => {
    const all = render(
      api({ draft: withRouting({ claude: "agy", codex: "claude", agy: "agy" }) }),
      "pt-BR",
      A(true, true, true, true),
    );
    for (const lead of ["Claude", "Codex", "Antigravity"]) {
      const buttons = group(all, `Roteamento para ${lead}`);
      expect(buttons).toContain(">Claude</button>");
      expect(buttons).toContain(">Codex</button>");
      expect(buttons).toContain(">Antigravity</button>");
    }
    const partial = render(
      api({ draft: withRouting({ claude: "claude", codex: "claude", agy: "claude" }) }),
      "pt-BR",
      A(true, false, true, false),
    );
    expect(tag(partial, "routing-row-claude")).not.toBe("");
    expect(tag(partial, "routing-row-codex")).toBe("");
    expect(tag(partial, "routing-row-agy")).toBe("");
    const claudeGroup = group(partial, "Roteamento para Claude");
    expect(claudeGroup).toContain(">Claude</button>");
    expect(claudeGroup).not.toContain(">Codex</button>");
    expect(claudeGroup).not.toContain(">Antigravity</button>");
  });

  it("shows cross-model, same-runtime, and disabled-reviewer legends", () => {
    const cross = render(api({ draft: withRouting({ claude: "codex" }) }), "pt-BR", A(true, true, true, false));
    expect(cross).toContain(pt.tools.reviewerCrossModel);
    const same = render(api({ draft: withRouting({ claude: "claude" }) }), "en-US", A(true, true, true, false));
    expect(same).toContain(en.tools.reviewerSameRuntime);
    const sameTag = tag(same, "routing-legend-claude");
    expect(sameTag).toContain("text-muted");
    expect(sameTag).not.toContain("text-warning");
    expect(sameTag).not.toContain("danger");
    expect(same).not.toContain('data-testid="reviewer-fallback"');

    const disabled = render(
      api({ draft: withRouting({ claude: "codex", agy: "agy" }) }),
      "en-US",
      A(true, false, true, true),
    );
    const warningTag = tag(disabled, "routing-warning-claude");
    expect(warningTag).toContain("text-warning");
    expect(disabled).toContain(message(en.tools.reviewerDisabledWarning, { reviewer: "Codex" }));
    expect(group(disabled, "Routing for Claude")).not.toContain('aria-pressed="true"');
  });

  it("progressive disclosure renders only active enabled reviewers with lead summaries and zero duplicates", () => {
    const shared = render(
      api({ draft: withRouting({ claude: "codex", codex: "claude", agy: "codex" }) }),
      "en-US",
      A(true, true, true, true),
    );
    expect(shared).toContain(message(en.tools.reviewerReviews, { reviewer: "Codex", leads: "Claude, Antigravity" }));
    expect(tag(shared, "reviewer-model-codex")).not.toBe("");
    expect(tag(shared, "reviewer-model-claude")).not.toBe("");
    expect(tag(shared, "reviewer-model-agy")).toBe("");
    expect(decodeHtml(shared)).toContain(en.tools.reviewersModelsTitle);

    const oneRow = render(
      api({ draft: withRouting({ claude: "codex", codex: "codex", agy: "codex" }) }),
      "pt-BR",
      A(true, true, true, true),
    );
    expect(oneRow.match(/data-testid="reviewer-model-(claude|codex|agy)"/g)).toHaveLength(1);
    expect(oneRow.match(/aria-label="Modelo do revisor /g)).toHaveLength(1);
    expect(oneRow).toContain(message(pt.tools.reviewerReviews, { reviewer: "Codex", leads: "Claude, Codex, Antigravity" }));

    const agy = render(
      api({ draft: withRouting({ claude: "agy", codex: "agy", agy: "agy" }) }),
      "pt-BR",
      A(true, true, true, true),
    );
    const agySelect = agy.match(/<select[^>]*aria-label="agy Esforço"[^>]*>(.*?)<\/select>/)?.[1] ?? "";
    for (const effort of ["low", "medium", "high", "xhigh"]) {
      expect(agySelect).toContain(`>${effort}</option>`);
    }
    expect(agySelect).not.toContain(">max</option>");
    expect(agySelect).not.toContain(">minimal</option>");
  });

  it("agy-only enabled routes Antigravity to itself with agy model and effort controls", () => {
    const html = render(
      api({ draft: withRouting({ claude: "agy", codex: "agy", agy: "agy" }) }),
      "en-US",
      A(false, false, true, true),
    );
    expect(html).not.toContain(en.tools.reviewersNone);
    expect(tag(html, "routing-row-agy")).not.toBe("");
    expect(tag(html, "routing-row-claude")).toBe("");
    expect(html).toContain(en.tools.reviewerSameRuntime);
    expect(tag(html, "reviewer-model-agy")).not.toBe("");
    expect(html).toContain('aria-label="Reviewer model Antigravity"');
    expect(html).toContain("gemini-4-neon");
  });

  it("no reviewer enabled renders reviewersNone naming all three, and keeps an invalid reviewer row visible", () => {
    const off = A(false, false, true, false);
    const empty = render(api(), "en-US", off);
    expect(empty).toContain(en.tools.reviewersNone);
    expect(en.tools.reviewersNone).toContain("Claude Code");
    expect(en.tools.reviewersNone).toContain("Codex");
    expect(en.tools.reviewersNone).toContain("Antigravity");
    expect(empty).not.toContain('aria-label="Reviewer model');
    expect(tag(empty, "reviewers-routing")).toBe("");

    const invalidDraft = chosenDraft();
    invalidDraft.reviewers.claude.model = "";
    const invalid = render(api({ draft: invalidDraft }), "en-US", off);
    expect(invalid).toContain(en.tools.reviewersNone);
    expect(tag(invalid, "reviewer-model-claude")).not.toBe("");
    expect(invalid).toContain('aria-label="Reviewer model Claude"');
    expect(invalid).toContain(en.tools.reviewerNotRouted);
    expect(buttonDisabled(invalid, "agent-save")).toBe(true);
  });

  it("keeps an invalid unrouted reviewer row visible with the not-routed subtitle until corrected", () => {
    const invalidDraft = chosenDraft();
    invalidDraft.reviewers.claude.model = "";
    invalidDraft.reviewer_routing = { ...invalidDraft.reviewer_routing, claude: "agy", agy: "agy" };
    const invalid = render(api({ draft: invalidDraft }), "en-US", A(true, false, true, true));
    expect(tag(invalid, "reviewer-model-claude")).not.toBe("");
    expect(invalid).toContain(en.tools.reviewerNotRouted);
    expect(invalid).toContain('aria-label="Reviewer model Claude"');
    expect(buttonDisabled(invalid, "agent-save")).toBe(true);

    const corrected = chosenDraft();
    corrected.reviewer_routing = { ...corrected.reviewer_routing, claude: "agy", agy: "agy" };
    const fixed = render(api({ draft: corrected }), "en-US", A(true, false, true, true));
    expect(tag(fixed, "reviewer-model-claude")).toBe("");
    expect(tag(fixed, "reviewer-model-agy")).not.toBe("");
    expect(buttonDisabled(fixed, "agent-save")).toBe(false);
  });

  it("OpenCode off first save shows reviewers-only activation copy and hides reconcile", () => {
    const html = render(
      api({ settingsPresent: false, buildersPresent: false, dirty: false, conflict: true }),
      "pt-BR",
      A(true, true, false, true),
    );
    expect(html).toContain(pt.tools.activationNoteReviewersOnly);
    expect(html).toContain(pt.tools.activationAcknowledgeReviewersOnly);
    expect(html).not.toContain(pt.tools.activationNote);
    expect(html).not.toContain(pt.tools.activationAcknowledge);
    expect(html).not.toContain('data-testid="agent-reconcile"');
    expect(html).toContain('type="checkbox"');
    expect(buttonDisabled(html, "agent-save")).toBe(true);
  });

  it("re-enabling OpenCode after a reviewers-only save still requires the OpenCode first-activation acknowledgment", () => {
    const html = render(
      api({ settingsPresent: true, buildersPresent: false, dirty: false }),
      "pt-BR",
      A(true, true, true, true),
    );
    expect(html).toContain(pt.tools.activationNote);
    expect(html).toContain(pt.tools.activationAcknowledge);
    expect(html).not.toContain(pt.tools.activationNoteReviewersOnly);
    expect(html).not.toContain(pt.tools.activationAcknowledgeReviewersOnly);
    expect(html).toContain('type="checkbox"');
    expect(buttonDisabled(html, "agent-save")).toBe(true);
  });

  it.each([
    ["en-US", en],
    ["pt-BR", pt],
  ] as const)("renders localized Option A copy in %s", (locale, m) => {
    const html = render(
      api({ draft: withRouting({ claude: "codex", codex: "codex", agy: "codex" }) }),
      locale,
      A(true, true, true, true),
    );
    const text = decodeHtml(html);
    expect(text).toContain(m.tools.reviewersRoutingTitle);
    expect(text).toContain(m.tools.reviewersModelsTitle);
    expect(text).toContain(m.tools.reviewerCrossModel);
    expect(text).toContain(m.tools.reviewerSameRuntime);
    expect(text).toContain(m.tools.reviewersModelHint);
  });

  it("keeps the Model & effort header full-width below 1101px so the effort select stays in the compact 96px track", () => {
    const html = render(
      api({ draft: withRouting({ claude: "codex", codex: "claude", agy: "codex" }) }),
      "pt-BR",
      A(true, true, true, true),
    );
    expect(html).toContain("grid-cols-[minmax(0,1fr)_96px]");
    expect(html).toContain("min-[1101px]:grid-cols-[minmax(180px,0.75fr)_minmax(0,1.6fr)_96px]");
    expect(html).toContain("col-span-full min-[1101px]:col-span-1");
  });
});

describe("ToolsDraftProvider pure state helpers", () => {
  function state(): ToolsDraftState {
    return {
      draft: chosenDraft(),
      baseline: JSON.parse(JSON.stringify(BOOTSTRAP_DRAFT)),
      revision: REV,
      connections: [],
      settingsPresent: true,
      buildersPresent: true,
      conflict: false,
      resetEpoch: 3,
    };
  }

  it("applyToolsServerState ignores polled source drift when includeSources is false, and flags conflict when true", () => {
    const current = state();
    const nextRev: EditorRevision = {
      settings: REV.settings,
      sources: { ...REV.sources, "opencode.json": "e".repeat(64) },
    };
    const ignored = applyToolsServerState(current, { revision: nextRev, includeSources: false });
    expect(ignored.conflict).toBe(false);
    expect(ignored.resetEpoch).toBe(current.resetEpoch);
    expect(ignored.revision).toEqual(nextRev);

    const conflicted = applyToolsServerState(current, { revision: nextRev, includeSources: true });
    expect(conflicted.conflict).toBe(true);
    expect(conflicted.revision).toEqual(REV);
    expect(conflicted.resetEpoch).toBe(current.resetEpoch);

    // Turning OpenCode off clears an OpenCode-only conflict without losing the dirty draft.
    const cleared = applyToolsServerState(conflicted, { revision: nextRev, includeSources: false });
    expect(cleared.conflict).toBe(false);
    expect(cleared.revision).toEqual(nextRev);
    expect(cleared.draft).toEqual(conflicted.draft);
  });

  it("markToolsSavedState preserves pending builder edits on a reviewers-only save", () => {
    const current = state();
    const next = chosenDraft();
    next.reviewer_routing.claude = "agy";
    const saved = markToolsSavedState(current, next, REV, false, false);
    expect(saved.settingsPresent).toBe(true);
    expect(saved.buildersPresent).toBe(false);
    expect(saved.draft).toEqual(next);
    expect(saved.baseline.reviewers).toEqual(next.reviewers);
    expect(saved.baseline.reviewer_routing).toEqual(next.reviewer_routing);
    expect(saved.baseline.builders).toEqual(current.baseline.builders);
    expect(saved.conflict).toBe(false);
    expect(saved.resetEpoch).toBe(current.resetEpoch + 1);

    // Subsequent poll must not clobber pending builder edits in draft.builders.
    const serverDraft: SettingsDraft = JSON.parse(JSON.stringify(BOOTSTRAP_DRAFT));
    serverDraft.reviewer_routing.claude = "agy";
    const afterPoll = applyToolsServerState(saved, { draft: serverDraft, revision: REV, includeSources: false });
    expect(afterPoll.draft.builders).toEqual(next.builders);

    const preserved = markToolsSavedState({ ...current, buildersPresent: false }, next, REV);
    expect(preserved.buildersPresent).toBe(false);
    const withBuilders = markToolsSavedState({ ...current, buildersPresent: false }, next, REV, true, true);
    expect(withBuilders.buildersPresent).toBe(true);
    expect(withBuilders.baseline.builders).toEqual(next.builders);
  });
});

describe("classifyWrite outcome classification", () => {
  it("treats a confirmed save with a revision as ok and carries the revision", () => {
    const out = classifyWrite({ ok: true, data: { editor_revision: REV } });
    expect(out.kind).toBe("ok");
    expect(out.revision).toEqual(REV);
  });

  it("treats an ok-shaped response without a revision as unconfirmed-eligible", () => {
    const out = classifyWrite({ ok: true, data: {} });
    expect(out.kind).toBe("ok");
    expect(out.revision).toBeUndefined();
  });

  it("classifies pending, error and refused outcomes", () => {
    expect(classifyWrite({ ok: false, effect: "activation-pending", error: "x" }).kind).toBe("activation-pending");
    expect(classifyWrite({ ok: false, effect: "unconfirmed", error: "x" }).kind).toBe("unconfirmed");
    expect(classifyWrite({ ok: false, error: "invalid payload" }).kind).toBe("refused");
    expect(classifyWrite(null).kind).toBe("unconfirmed");
  });
});
