import { describe, expect, it } from "vitest";
import { toolStyles } from "./toolStyles";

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
});
