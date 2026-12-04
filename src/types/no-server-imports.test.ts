import { describe, expect, it } from "vitest";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SRC_ROOT = fileURLToPath(new URL("..", import.meta.url));

const SCANNED_DIRS = ["components", "lib", "api", "spa", "app"];

function isExcludedPath(relPath: string): boolean {
  return /\.test\.tsx?$/.test(relPath) || relPath.startsWith("app/api/") || relPath === "app/layout.tsx";
}

function listSourceFiles(root: string): string[] {
  return (readdirSync(root, { recursive: true }) as string[])
    .filter((p) => /\.(ts|tsx)$/.test(p))
    .filter((p) => !isExcludedPath(p))
    .filter((p) => SCANNED_DIRS.some((dir) => p.startsWith(`${dir}/`)))
    .filter((p) => statSync(`${root}/${p}`).isFile());
}

// Matches `from "@/server/..."`, `from "../server/..."` and any deeper relative
// `.../server/...` import. Type-only imports are covered too: the boundary is the same.
const SERVER_IMPORT_RE = /from\s+["'][^"']*server\//;

export function findServerImports(root: string): string[] {
  const violations: string[] = [];
  for (const rel of listSourceFiles(root)) {
    const content = readFileSync(`${root}/${rel}`, "utf-8");
    content.split("\n").forEach((line, i) => {
      if (SERVER_IMPORT_RE.test(line)) violations.push(`${rel}:${i + 1}`);
    });
  }
  return violations;
}

describe("frontend has zero @/server type imports", () => {
  it("the live tree imports DTOs only from src/types", () => {
    expect(findServerImports(SRC_ROOT)).toEqual([]);
  });

  it("the scanner catches an @/server import in a synthetic fixture", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-server-imports-fixture-"));
    try {
      mkdirSync(join(dir, "lib"), { recursive: true });
      writeFileSync(join(dir, "lib", "leaky.ts"), 'import type { Project } from "@/server/collectors/projects";\n');
      writeFileSync(join(dir, "lib", "clean.ts"), 'import type { Project } from "@/types/mission";\n');
      expect(findServerImports(dir)).toEqual(["lib/leaky.ts:1"]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("excludes tests and the Next.js SSR-only files", () => {
    expect(isExcludedPath("app/layout.tsx")).toBe(true);
    expect(isExcludedPath("app/api/files/raw/route.ts")).toBe(true);
    expect(isExcludedPath("lib/boardView.test.ts")).toBe(true);
    expect(isExcludedPath("lib/boardView.ts")).toBe(false);
  });
});
