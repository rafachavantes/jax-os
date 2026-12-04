import { describe, expect, it } from "vitest";
import { ruleStyles } from "../rules/ruleStyles";
import { toolStyles } from "./toolStyles";

const tokensOf = (cls: string) => cls.trim().split(/\s+/);

describe("toolStyles utilities", () => {
  it("keeps the responsive grids the CSS modules used to define", () => {
    expect(toolStyles.builderCards).toContain("min-[761px]:grid-cols-2");
    expect(toolStyles.formGrid).toContain("min-[1101px]:grid-cols-[1fr_120px]");
    expect(toolStyles.providersLayout).toContain("min-[761px]:grid-cols-[195px_minmax(0,1fr)]");
    expect(toolStyles.providersLayout).toContain("min-[1101px]:grid-cols-[235px_minmax(0,1fr)]");
    expect(toolStyles.invWorkspace).toContain("min-[761px]:grid-cols-[minmax(0,1fr)_320px]");
  });

  it("keeps disabled, focus and hover states on Tailwind variants with DS tokens only", () => {
    expect(toolStyles.primaryButton).toContain("disabled:opacity-60");
    expect(toolStyles.tab).toContain("aria-selected:text-ink");
    expect(toolStyles.field).toContain("[&_input:focus]:border-brand");
    expect(toolStyles.providerConn).toContain("hover:bg-surface-2");
    expect(Object.values(toolStyles).join(" ")).not.toMatch(/#[0-9a-fA-F]{3,8}/);
  });

  it("keeps selected rows and branded/status badges free of conflicting color utilities", () => {
    for (const [idle, selected] of [
      [toolStyles.providerConn, toolStyles.providerConnSelected],
      [toolStyles.invRow, toolStyles.invRowSelected],
    ]) {
      const idleTokens = tokensOf(idle);
      const selectedTokens = tokensOf(selected);
      expect(idleTokens).toContain("bg-transparent");
      expect(idleTokens).toContain("border-transparent");
      expect(idleTokens).not.toContain("bg-surface-2");
      expect(idleTokens).not.toContain("border-line");
      expect(selectedTokens).toContain("bg-surface-2");
      expect(selectedTokens).toContain("border-line");
      expect(selectedTokens).not.toContain("bg-transparent");
      expect(selectedTokens).not.toContain("border-transparent");
    }

    const brandTokens = tokensOf(toolStyles.tagBrand);
    expect(brandTokens).toContain("bg-brand-soft");
    expect(brandTokens).toContain("border-brand-soft-border");
    expect(brandTokens).toContain("text-brand");
    expect(brandTokens).not.toContain("border-line");
    expect(brandTokens).not.toContain("text-muted");

    for (const [statusStyle, bg, text] of [
      [ruleStyles.tagSuccess, "bg-success-soft", "text-success"],
      [ruleStyles.tagWarning, "bg-warning-soft", "text-warning"],
    ] as const) {
      const statusTokens = tokensOf(statusStyle);
      expect(statusTokens).toContain(bg);
      expect(statusTokens).toContain("border-transparent");
      expect(statusTokens).toContain(text);
      expect(statusTokens).not.toContain("bg-surface-3");
      expect(statusTokens).not.toContain("border-line");
      expect(statusTokens).not.toContain("text-muted");
    }

    const builderCardTokens = tokensOf(toolStyles.builderCard);
    expect(builderCardTokens).toContain("border-t-line-strong");
    expect(builderCardTokens).not.toContain("border-line-strong");
  });

  it("uses inclusive max-width media queries instead of Tailwind v4 strict-less-than max-[Npx]", () => {
    const allTool = Object.values(toolStyles).join(" ");
    const allRule = Object.values(ruleStyles).join(" ");
    expect(allTool).not.toMatch(/max-\[\d+px\]:/);
    expect(allRule).not.toMatch(/max-\[\d+px\]:/);
    expect(toolStyles.savebar).toContain("[@media(max-width:600px)]:flex-wrap");
    expect(toolStyles.providersHead).toContain("[@media(max-width:760px)]:flex-wrap");
    expect(toolStyles.providerModelButtons).toContain("[@media(max-width:440px)]:self-end");
    expect(ruleStyles.ruleChoice).toContain("[@media(max-width:760px)]:w-auto");
    expect(ruleStyles.destBody).toContain("[@media(max-width:760px)]:min-h-0");
  });
});
