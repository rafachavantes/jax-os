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
// `.../server/...` import across single or multiple lines. Type-only imports are
// covered too: the boundary is the same.
const SERVER_IMPORT_RE = /from\s+["'](?:@|\.{1,2}(?:\/\.\.)*)\/server\//g;

export function findServerImports(root: string): string[] {
  const violations: string[] = [];
  for (const rel of listSourceFiles(root)) {
    const content = readFileSync(`${root}/${rel}`, "utf-8");
    for (const match of content.matchAll(SERVER_IMPORT_RE)) {
      const line = content.slice(0, match.index).split("\n").length;
      violations.push(`${rel}:${line}`);
    }
  }
  return violations.sort();
}

describe("frontend has zero @/server type imports", () => {
  it("the live tree imports DTOs only from src/types", () => {
    expect(findServerImports(SRC_ROOT)).toEqual([]);
  });

  it("the scanner catches single-line and multiline @/server and relative server imports in synthetic fixtures (F10)", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-server-imports-fixture-"));
    try {
      mkdirSync(join(dir, "lib"), { recursive: true });
      writeFileSync(join(dir, "lib", "leaky.ts"), 'import type { Project } from "@/server/collectors/projects";\n');
      writeFileSync(
        join(dir, "lib", "multiline.ts"),
        'import type {\n  Project,\n}\nfrom\n  "@/server/collectors/projects";\nimport type { Hub }\nfrom\n  "../../server/db/workflows";\n',
      );
      writeFileSync(join(dir, "lib", "clean.ts"), 'import type { Project } from "@/types/mission";\n');
      expect(findServerImports(dir)).toEqual(["lib/leaky.ts:1", "lib/multiline.ts:4", "lib/multiline.ts:7"]);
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
