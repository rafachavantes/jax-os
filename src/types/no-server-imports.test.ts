import { describe, expect, it } from "vitest";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const SRC_ROOT = fileURLToPath(new URL("..", import.meta.url));

const SCANNED_DIRS = ["components", "lib", "api", "spa", "app", "features"];

function isExcludedPath(relPath: string): boolean {
  return /\.test\.tsx?$/.test(relPath) || relPath.startsWith("app/api/") || relPath === "app/layout.tsx";
}

function listSourceFiles(root: string): string[] {
  return (readdirSync(root, { recursive: true }) as string[])
    .map((p) => p.replace(/\\/g, "/"))
    .filter((p) => /\.(ts|tsx)$/.test(p))
    .filter((p) => !isExcludedPath(p))
    .filter((p) => SCANNED_DIRS.some((dir) => p.startsWith(`${dir}/`)))
    .filter((p) => statSync(`${root}/${p}`).isFile());
}

function stripCommentsPreserveLines(source: string): string {
  return source.replace(
    /("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(\/\/[^\n]*|\/\*[\s\S]*?\*\/)/g,
    (match, literal, comment) => (literal ? literal : comment.replace(/[^\n]/g, " ")),
  );
}

// Extracts every `from "..."` / `from '...'` specifier (single or multiline,
// value or type-only) so relative traversals like `../lib/../server/...` are
// normalized against the importing file's directory.
const FROM_SPECIFIER_RE = /\bfrom\s+["']([^"']+)["']/g;

function resolveImportPath(root: string, relFile: string, specifier: string): string | null {
  if (specifier.startsWith("@/")) {
    return resolve(root, specifier.slice(2));
  }
  if (specifier.startsWith("./") || specifier.startsWith("../")) {
    const absFile = resolve(root, relFile);
    return resolve(dirname(absFile), specifier);
  }
  return null;
}

export function findServerImports(root: string): string[] {
  const serverRoot = resolve(root, "server");
  const serverPrefix = `${serverRoot}${sep}`;
  const violations: string[] = [];
  for (const rel of listSourceFiles(root)) {
    const content = stripCommentsPreserveLines(readFileSync(join(root, rel), "utf-8"));
    for (const match of content.matchAll(FROM_SPECIFIER_RE)) {
      const resolved = resolveImportPath(root, rel, match[1]);
      if (resolved && (resolved === serverRoot || resolved.startsWith(serverPrefix))) {
        const line = content.slice(0, match.index).split("\n").length;
        violations.push(`${rel}:${line}`);
      }
    }
  }
  return violations.sort();
}

describe("frontend has zero @/server type imports", () => {
  it("the live tree imports DTOs only from src/types", () => {
    expect(findServerImports(SRC_ROOT)).toEqual([]);
  });

  it("the scanner catches single-line, multiline, nested relative and normalized traversal server imports in synthetic fixtures (F10/F6)", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-server-imports-fixture-"));
    try {
      mkdirSync(join(dir, "lib", "sub"), { recursive: true });
      writeFileSync(join(dir, "lib", "leaky.ts"), 'import type { Project } from "@/server/collectors/projects";\n');
      writeFileSync(
        join(dir, "lib", "multiline.ts"),
        'import type {\n  Project,\n}\nfrom\n  "@/server/collectors/projects";\nimport type { Hub }\nfrom\n  "../server/db/workflows";\n',
      );
      writeFileSync(
        join(dir, "lib", "sub", "deep.ts"),
        'import type { Hub }\nfrom\n  "../../server/db/workflows";\n',
      );
      writeFileSync(
        join(dir, "lib", "foo.ts"),
        'import type { Project } from "../lib/../server/collectors/projects";\n',
      );
      writeFileSync(join(dir, "lib", "clean.ts"), 'import type { Project } from "@/types/mission";\n');
      expect(findServerImports(dir)).toEqual([
        "lib/foo.ts:1",
        "lib/leaky.ts:1",
        "lib/multiline.ts:4",
        "lib/multiline.ts:7",
        "lib/sub/deep.ts:2",
      ]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("catches relative specifiers that exit and re-enter src/ to reach src/server (F3)", () => {
    const tmp = mkdtempSync(join(tmpdir(), "no-server-imports-reenter-"));
    try {
      const srcDir = join(tmp, "src");
      mkdirSync(join(srcDir, "lib"), { recursive: true });
      writeFileSync(
        join(srcDir, "lib", "foo.ts"),
        'import type { Project } from "../../src/server/collectors/projects";\n',
      );
      expect(findServerImports(srcDir)).toEqual(["lib/foo.ts:1"]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("excludes tests and the Next.js SSR-only files", () => {
    expect(isExcludedPath("app/layout.tsx")).toBe(true);
    expect(isExcludedPath("app/api/files/raw/route.ts")).toBe(true);
    expect(isExcludedPath("lib/boardView.test.ts")).toBe(true);
    expect(isExcludedPath("lib/boardView.ts")).toBe(false);
  });
});
