import { describe, expect, it } from "vitest";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const SRC_ROOT = fileURLToPath(new URL("..", import.meta.url));

const SOURCE_EXT_RE = /\.(ts|tsx|mts|cts|mjs|cjs|js|jsx)$/;

function isExcludedPath(relPath: string): boolean {
  return /\.(test|spec)\./.test(basename(relPath));
}

function listSourceFiles(root: string): string[] {
  return (readdirSync(root, { recursive: true }) as string[])
    .map((p) => p.replace(/\\/g, "/"))
    .filter((p) => SOURCE_EXT_RE.test(p))
    .filter((p) => !isExcludedPath(p))
    .filter((p) => statSync(`${root}/${p}`).isFile());
}

function scriptKindFor(relPath: string): ts.ScriptKind {
  if (relPath.endsWith(".tsx")) return ts.ScriptKind.TSX;
  if (relPath.endsWith(".jsx")) return ts.ScriptKind.JSX;
  if (/\.(js|mjs|cjs)$/.test(relPath)) return ts.ScriptKind.JS;
  return ts.ScriptKind.TS;
}

const BANNED_PACKAGES = ["next", "next-intl"];

function isBannedPackage(specifier: string): boolean {
  return BANNED_PACKAGES.some((name) => specifier === name || specifier.startsWith(`${name}/`));
}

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
  const violations = new Set<string>();
  for (const rel of listSourceFiles(root)) {
    const content = readFileSync(join(root, rel), "utf-8");
    const sourceFile = ts.createSourceFile(rel, content, ts.ScriptTarget.Latest, true, scriptKindFor(rel));
    const checkSpecifier = (specNode: ts.StringLiteralLike) => {
      const specifier = specNode.text;
      const resolved = resolveImportPath(root, rel, specifier);
      const banned = isBannedPackage(specifier)
        || (resolved !== null && (resolved === serverRoot || resolved.startsWith(serverPrefix)));
      if (banned) {
        const { line } = sourceFile.getLineAndCharacterOfPosition(specNode.getStart(sourceFile));
        violations.add(`${rel}:${line + 1}`);
      }
    };
    const visit = (node: ts.Node) => {
      if (ts.isImportDeclaration(node) && ts.isStringLiteralLike(node.moduleSpecifier)) {
        checkSpecifier(node.moduleSpecifier);
      } else if (ts.isExportDeclaration(node) && node.moduleSpecifier && ts.isStringLiteralLike(node.moduleSpecifier)) {
        checkSpecifier(node.moduleSpecifier);
      } else if (
        ts.isImportEqualsDeclaration(node)
        && ts.isExternalModuleReference(node.moduleReference)
        && ts.isStringLiteralLike(node.moduleReference.expression)
      ) {
        checkSpecifier(node.moduleReference.expression);
      } else if (
        ts.isImportTypeNode(node)
        && ts.isLiteralTypeNode(node.argument)
        && ts.isStringLiteralLike(node.argument.literal)
      ) {
        checkSpecifier(node.argument.literal);
      } else if (ts.isCallExpression(node) && node.arguments.length >= 1) {
        const isDynamicImport = node.expression.kind === ts.SyntaxKind.ImportKeyword;
        const isRequire = ts.isIdentifier(node.expression) && node.expression.text === "require";
        if ((isDynamicImport || isRequire) && ts.isStringLiteralLike(node.arguments[0])) {
          checkSpecifier(node.arguments[0]);
        }
      }
      ts.forEachChild(node, visit);
    };
    visit(sourceFile);
  }
  return [...violations].sort();
}

describe("frontend has zero @/server or Next.js imports", () => {
  it("the live tree imports DTOs only from src/types and no Next.js packages", () => {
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
        "lib/multiline.ts:5",
        "lib/multiline.ts:8",
        "lib/sub/deep.ts:3",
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

  it("walks every production extension outside the old six directories and catches .cts/.cjs (Spec §2.2)", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-server-imports-ext-"));
    try {
      mkdirSync(join(dir, "other"), { recursive: true });
      writeFileSync(join(dir, "root.ts"), 'export * from "@/server/db/workflows";\n');
      writeFileSync(join(dir, "other", "alias.ts"), 'export * from "@/lib/../server/foo";\n');
      writeFileSync(join(dir, "other", "tool.cts"), 'import type { X } from "../server/foo";\n');
      writeFileSync(join(dir, "other", "tool.cjs"), 'const x = require("@/server/foo");\n');
      writeFileSync(join(dir, "other", "clean.mts"), 'import type { X } from "@/types/workflow";\n');
      expect(findServerImports(dir)).toEqual([
        "other/alias.ts:1",
        "other/tool.cjs:1",
        "other/tool.cts:1",
        "root.ts:1",
      ]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("rejects bare/subpath next and next-intl across static, side-effect, dynamic (with options), require, and ignores string literals (F4)", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-server-imports-next-"));
    try {
      mkdirSync(join(dir, "foo.test.dir"), { recursive: true });
      writeFileSync(join(dir, "a.ts"), 'import Link from "next/link";\nimport { useRouter } from "next/navigation";\n');
      writeFileSync(join(dir, "b.ts"), 'import "next-intl";\nexport * from "next-intl/server";\n');
      writeFileSync(join(dir, "c.ts"), 'const cm = await import("next/dynamic");\nconst opts = await import("next", {});\n');
      writeFileSync(join(dir, "d.ts"), 'const t = require("next-intl");\nimport "next";\nimport nextApp from "next";\n');
      writeFileSync(join(dir, "foo.test.dir", "prod.ts"), 'import next from "next";\n');
      writeFileSync(
        join(dir, "clean.ts"),
        'import { Link } from "react-router";\nconst doc = "import \'next/link\'";\nconst note = \'from "@/server/db"\';\n',
      );
      expect(findServerImports(dir)).toEqual([
        "a.ts:1",
        "a.ts:2",
        "b.ts:1",
        "b.ts:2",
        "c.ts:1",
        "c.ts:2",
        "d.ts:1",
        "d.ts:2",
        "d.ts:3",
        "foo.test.dir/prod.ts:1",
      ]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("excludes test and spec files by basename only (F4)", () => {
    expect(isExcludedPath("lib/boardView.test.ts")).toBe(true);
    expect(isExcludedPath("lib/boardView.spec.tsx")).toBe(true);
    expect(isExcludedPath("lib/boardView.ts")).toBe(false);
    expect(isExcludedPath("foo.test.dir/prod.ts")).toBe(false);
    expect(isExcludedPath("foo.spec.dir/prod.ts")).toBe(false);
  });
});
