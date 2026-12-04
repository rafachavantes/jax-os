import { describe, expect, it } from "vitest";
import { mkdirSync, mkdtempSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SRC_ROOT = fileURLToPath(new URL(".", import.meta.url));

export function findCssModules(root: string): string[] {
  return (readdirSync(root, { recursive: true }) as string[])
    .map((p) => p.replace(/\\/g, "/"))
    .filter((p) => p.endsWith(".module.css"))
    .filter((p) => statSync(`${root}/${p}`).isFile())
    .sort();
}

describe("zero CSS modules under src/", () => {
  it("the live tree has no *.module.css files", () => {
    expect(findCssModules(SRC_ROOT)).toEqual([]);
  });

  it("the scanner catches a synthetic module stylesheet", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-css-modules-fixture-"));
    try {
      mkdirSync(join(dir, "components", "sample"), { recursive: true });
      writeFileSync(join(dir, "components", "sample", "Sample.module.css"), ".x { color: red; }\n");
      writeFileSync(join(dir, "components", "sample", "plain.css"), ".x { color: red; }\n");
      expect(findCssModules(dir)).toEqual(["components/sample/Sample.module.css"]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
