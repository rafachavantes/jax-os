import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";
import { describe, expect, it } from "vitest";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const SRC_ROOT = fileURLToPath(new URL(".", import.meta.url));
const SCRIPT_PATH = join(REPO_ROOT, "scripts", "ci-scope.sh");
const WORKFLOW_PATH = join(REPO_ROOT, ".github", "workflows", "ci.yml");
const WEBASSETS_DIR = join(REPO_ROOT, "internal", "webassets");

type ScopeFlags = {
  docs: boolean;
  frontend: boolean;
  go: boolean;
};

const FULL_CI: ScopeFlags = { docs: true, frontend: true, go: true };
const DOCS_ONLY: ScopeFlags = { docs: true, frontend: false, go: false };
const FRONTEND_ONLY: ScopeFlags = { docs: false, frontend: true, go: false };
const GO_ONLY: ScopeFlags = { docs: false, frontend: false, go: true };

function runScopeRaw(input: string, args: string[] = []) {
  return spawnSync(SCRIPT_PATH, args, { input, encoding: "utf8" });
}

function runScope(input: string, args: string[] = []): ScopeFlags {
  const res = runScopeRaw(input, args);
  expect(res.error).toBeUndefined();
  expect(res.status).toBe(0);
  expect(res.stdout.endsWith("\n")).toBe(true);
  const lines = res.stdout.slice(0, -1).split("\n");
  expect(lines).toHaveLength(3);
  expect(lines[0]).toMatch(/^docs=(true|false)$/);
  expect(lines[1]).toMatch(/^frontend=(true|false)$/);
  expect(lines[2]).toMatch(/^go=(true|false)$/);
  return {
    docs: lines[0] === "docs=true",
    frontend: lines[1] === "frontend=true",
    go: lines[2] === "go=true",
  };
}

const ALLOWED_GO_ROOTS = new Set(["cmd", "internal", "workflow"]);
const IGNORED_TOP_DIRS = new Set([".git", "node_modules", ".local", ".jax-os"]);

export function findStrayGoFiles(root: string): string[] {
  const stray: string[] = [];

  const walk = (absDir: string, relDir: string) => {
    for (const entry of readdirSync(absDir, { withFileTypes: true })) {
      const relPath = relDir === "" ? entry.name : `${relDir}/${entry.name}`;
      if (relDir === "" && IGNORED_TOP_DIRS.has(entry.name)) continue;
      if (relPath === "web/dist") continue;

      if (entry.isSymbolicLink()) {
        if (entry.name.endsWith(".go")) {
          const top = relPath.split("/", 1)[0];
          if (relDir === "" || !ALLOWED_GO_ROOTS.has(top)) {
            stray.push(relPath);
          }
        }
        continue;
      }

      if (entry.isDirectory()) {
        walk(join(absDir, entry.name), relPath);
        continue;
      }

      if (entry.name.endsWith(".go")) {
        const top = relPath.split("/", 1)[0];
        if (relDir === "" || !ALLOWED_GO_ROOTS.has(top)) {
          stray.push(relPath);
        }
      }
    }
  };

  walk(root, "");
  return stray.sort();
}

const SOURCE_EXT_RE = /\.(ts|tsx|mts|cts|mjs|cjs|js|jsx)$/;
const DOCS_ROOT_FILES = new Set([
  "README.md",
  "INSTALL.md",
  "CONTRIBUTING.md",
  "SECURITY.md",
  "CODE_OF_CONDUCT.md",
  "CHANGELOG.md",
  "LICENSE",
  ".env.example",
  ".github/PULL_REQUEST_TEMPLATE.md",
]);

function isExcludedSourcePath(relPath: string): boolean {
  return /\.(test|spec)\./.test(basename(relPath));
}

function scriptKindFor(relPath: string): ts.ScriptKind {
  if (relPath.endsWith(".tsx")) return ts.ScriptKind.TSX;
  if (relPath.endsWith(".jsx")) return ts.ScriptKind.JSX;
  if (/\.(js|mjs|cjs)$/.test(relPath)) return ts.ScriptKind.JS;
  return ts.ScriptKind.TS;
}

function isDocsAllowlistedPath(relToRepo: string): boolean {
  if (DOCS_ROOT_FILES.has(relToRepo)) return true;
  if (relToRepo.startsWith("docs/") && relToRepo.endsWith(".md")) return true;
  if (relToRepo.startsWith("docs/screenshots/") && /\.(png|jpg|jpeg|webp)$/.test(relToRepo)) return true;
  if (relToRepo.startsWith(".github/ISSUE_TEMPLATE/") && relToRepo.endsWith(".md")) return true;
  return false;
}

function listProductionSources(srcRoot: string): string[] {
  const results: string[] = [];
  const walk = (absDir: string, relDir: string) => {
    for (const entry of readdirSync(absDir, { withFileTypes: true })) {
      if (entry.isSymbolicLink()) continue;
      const relPath = relDir === "" ? entry.name : `${relDir}/${entry.name}`;
      if (entry.isDirectory()) {
        walk(join(absDir, entry.name), relPath);
      } else if (entry.isFile() && SOURCE_EXT_RE.test(relPath) && !isExcludedSourcePath(relPath)) {
        results.push(relPath);
      }
    }
  };
  walk(srcRoot, "");
  return results.sort();
}

function isStrictlyInsideRoot(realTarget: string, realRoot: string): boolean {
  const rel = relative(realRoot, realTarget);
  return rel !== "" && rel !== ".." && !rel.startsWith(`..${sep}`) && !isAbsolute(rel);
}

function lineAtOffset(text: string, offset: number): number {
  return text.slice(0, offset).split("\n").length;
}

function resolveSpecifier(
  srcRoot: string,
  repoRoot: string,
  fromFileAbs: string,
  rawSpecifier: string,
): string | null {
  const specifier = rawSpecifier.split(/[?#]/, 1)[0];
  if (specifier.startsWith("@/")) {
    return resolve(srcRoot, specifier.slice(2));
  }
  if (specifier.startsWith("./") || specifier.startsWith("../")) {
    return resolve(dirname(fromFileAbs), specifier);
  }
  if (specifier.startsWith("/") && !specifier.startsWith("//")) {
    return resolve(repoRoot, specifier.slice(1));
  }
  return null;
}

function resolveHtmlAssetRef(srcRoot: string, repoRoot: string, rawRef: string): string | null {
  const ref = rawRef.trim().split(/[?#]/, 1)[0];
  if (ref === "" || ref.startsWith("//") || /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(ref)) {
    return null;
  }
  if (ref.startsWith("@/")) {
    return resolve(srcRoot, ref.slice(2));
  }
  if (ref.startsWith("/")) {
    return resolve(repoRoot, ref.slice(1));
  }
  return resolve(repoRoot, ref);
}

function visitModuleSpecifiers(
  sourceFile: ts.SourceFile,
  onSpecifier: (specNode: ts.StringLiteralLike) => void,
): void {
  const visit = (node: ts.Node) => {
    if (ts.isImportDeclaration(node) && ts.isStringLiteralLike(node.moduleSpecifier)) {
      onSpecifier(node.moduleSpecifier);
    } else if (ts.isExportDeclaration(node) && node.moduleSpecifier && ts.isStringLiteralLike(node.moduleSpecifier)) {
      onSpecifier(node.moduleSpecifier);
    } else if (
      ts.isImportEqualsDeclaration(node)
      && ts.isExternalModuleReference(node.moduleReference)
      && ts.isStringLiteralLike(node.moduleReference.expression)
    ) {
      onSpecifier(node.moduleReference.expression);
    } else if (
      ts.isImportTypeNode(node)
      && ts.isLiteralTypeNode(node.argument)
      && ts.isStringLiteralLike(node.argument.literal)
    ) {
      onSpecifier(node.argument.literal);
    } else if (ts.isCallExpression(node) && node.arguments.length >= 1) {
      const isDynamicImport = node.expression.kind === ts.SyntaxKind.ImportKeyword;
      const isRequire = ts.isIdentifier(node.expression) && node.expression.text === "require";
      if ((isDynamicImport || isRequire) && ts.isStringLiteralLike(node.arguments[0])) {
        onSpecifier(node.arguments[0]);
      }
    }
    ts.forEachChild(node, visit);
  };
  visit(sourceFile);
}

const HTML_ASSET_TAG_RE = /<(script|link|img)\b((?:"[^"]*"|'[^']*'|[^>"'])*)>/gi;
const INLINE_SCRIPT_RE = /<script\b((?:"[^"]*"|'[^']*'|[^>"'])*)>([\s\S]*?)<\/script>/gi;

export function findDocsImportsInSrc(srcRoot: string, repoRoot: string): string[] {
  const violations = new Set<string>();
  const resolvedRepoRoot = resolve(repoRoot);
  const recordIfDocs = (resolvedTarget: string | null, label: string) => {
    if (resolvedTarget === null) return;
    const relToRepo = relative(resolvedRepoRoot, resolvedTarget).replace(/\\/g, "/");
    if (
      relToRepo !== ""
      && relToRepo !== ".."
      && !relToRepo.startsWith("../")
      && !isAbsolute(relToRepo)
      && isDocsAllowlistedPath(relToRepo)
    ) {
      violations.add(label);
    }
  };

  for (const rel of listProductionSources(srcRoot)) {
    const absFile = resolve(srcRoot, rel);
    const content = readFileSync(absFile, "utf8");
    const sourceFile = ts.createSourceFile(rel, content, ts.ScriptTarget.Latest, true, scriptKindFor(rel));
    visitModuleSpecifiers(sourceFile, (specNode) => {
      const resolved = resolveSpecifier(srcRoot, resolvedRepoRoot, absFile, specNode.text);
      const { line } = sourceFile.getLineAndCharacterOfPosition(specNode.getStart(sourceFile));
      recordIfDocs(resolved, `${rel}:${line + 1}`);
    });
  }

  const indexPath = join(repoRoot, "index.html");
  if (existsSync(indexPath)) {
    const realRepoRoot = realpathSync.native(repoRoot);
    let realIndexPath: string | null = null;
    try {
      realIndexPath = realpathSync.native(indexPath);
    } catch {
      realIndexPath = null;
    }
    if (realIndexPath !== null && isStrictlyInsideRoot(realIndexPath, realRepoRoot) && statSync(realIndexPath).isFile()) {
      const html = readFileSync(realIndexPath, "utf8");

      for (const tagMatch of html.matchAll(HTML_ASSET_TAG_RE)) {
        const tag = tagMatch[1].toLowerCase();
        const attrs = tagMatch[2];
        const attrsOffset = (tagMatch.index ?? 0) + 1 + tagMatch[1].length;
        const attrRe = tag === "link"
          ? /\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))/gi
          : /\bsrc\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))/gi;
        for (const attrMatch of attrs.matchAll(attrRe)) {
          const rawRef = attrMatch[1] ?? attrMatch[2] ?? attrMatch[3] ?? "";
          const resolved = resolveHtmlAssetRef(srcRoot, resolvedRepoRoot, rawRef);
          const line = lineAtOffset(html, attrsOffset + (attrMatch.index ?? 0));
          recordIfDocs(resolved, `index.html:${line}`);
        }
      }

      for (const scriptMatch of html.matchAll(INLINE_SCRIPT_RE)) {
        const body = scriptMatch[2];
        if (body.trim() === "") continue;
        const bodyStart = (scriptMatch.index ?? 0) + "<script".length + scriptMatch[1].length + 1;
        const sourceFile = ts.createSourceFile("index.html", body, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
        visitModuleSpecifiers(sourceFile, (specNode) => {
          const resolved = resolveSpecifier(srcRoot, resolvedRepoRoot, resolve(resolvedRepoRoot, "index.html"), specNode.text);
          const line = lineAtOffset(html, bodyStart + specNode.getStart(sourceFile));
          recordIfDocs(resolved, `index.html:${line}`);
        });
      }
    }
  }

  return [...violations].sort();
}

export function checkWebassetsEmbedWholeDir(webassetsDir: string, repoRoot: string): string[] {
  const realRepoRoot = realpathSync.native(repoRoot);
  let realWebassetsDir: string;
  try {
    realWebassetsDir = realpathSync.native(webassetsDir);
  } catch {
    return ["webassets directory is missing or a dangling symlink"];
  }
  if (!isStrictlyInsideRoot(realWebassetsDir, realRepoRoot) || !statSync(realWebassetsDir).isDirectory()) {
    return ["webassets directory resolves outside repo root or is not a directory"];
  }

  const violations: string[] = [];
  let directiveCount = 0;

  const scanGoFile = (realFile: string, relPath: string) => {
    const content = readFileSync(realFile, "utf8");
    content.split("\n").forEach((line, idx) => {
      const trimmed = line.trim();
      if (/^\/\/go:embed\b/.test(trimmed)) {
        directiveCount += 1;
        if (trimmed !== "//go:embed all:dist") {
          violations.push(
            `${relPath}:${idx + 1}: disallowed embed directive '${trimmed}' (only '//go:embed all:dist' is permitted)`,
          );
        }
      }
    });
  };

  const walk = (absDir: string, relDir: string) => {
    for (const entry of readdirSync(absDir, { withFileTypes: true })) {
      const entryPath = join(absDir, entry.name);
      const relPath = relDir === "" ? entry.name : `${relDir}/${entry.name}`;

      if (entry.isSymbolicLink()) {
        let realTarget: string;
        try {
          realTarget = realpathSync.native(entryPath);
        } catch {
          violations.push(`${relPath}: dangling symlink inside webassets`);
          continue;
        }
        if (!isStrictlyInsideRoot(realTarget, realRepoRoot)) {
          violations.push(`${relPath}: symlink resolves outside repo root`);
          continue;
        }
        if (entry.name.endsWith(".go") && !entry.name.endsWith("_test.go")) {
          if (!statSync(realTarget).isFile()) {
            violations.push(`${relPath}: non-regular .go symlink target`);
          } else {
            scanGoFile(realTarget, relPath);
          }
        }
        // Do not follow directory symlinks.
        continue;
      }

      if (entry.isDirectory()) {
        walk(entryPath, relPath);
        continue;
      }

      if (entry.name.endsWith(".go") && !entry.name.endsWith("_test.go")) {
        let realFile: string;
        try {
          realFile = realpathSync.native(entryPath);
        } catch {
          violations.push(`${relPath}: unreadable .go file`);
          continue;
        }
        if (!isStrictlyInsideRoot(realFile, realRepoRoot) || !statSync(realFile).isFile()) {
          violations.push(`${relPath}: .go file resolves outside repo root or is not a regular file`);
          continue;
        }
        scanGoFile(realFile, relPath);
      }
    }
  };

  walk(realWebassetsDir, "");

  if (directiveCount === 0) {
    violations.push("missing //go:embed all:dist directive across internal/webassets");
  }

  return violations.sort();
}

function writeFixture(root: string, rel: string, text: string): void {
  const abs = join(root, rel);
  mkdirSync(dirname(abs), { recursive: true });
  writeFileSync(abs, text);
}

describe("scripts/ci-scope.sh classifier", () => {
  it.each([
    "README.md",
    "INSTALL.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "CHANGELOG.md",
    "LICENSE",
    ".env.example",
    "docs/ARCHITECTURE.md",
    "docs/nested/guide.md",
    "docs/screenshots/a.png",
    "docs/screenshots/a.jpg",
    "docs/screenshots/a.jpeg",
    "docs/screenshots/a.webp",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
  ])("classifies docs-only path %s as docs only", (filePath) => {
    expect(runScope(`${filePath}\n`)).toEqual(DOCS_ONLY);
    expect(runScope(`${filePath}\0`, ["--null"])).toEqual(DOCS_ONLY);
  });

  it.each([
    "src/App.tsx",
    "src/data.json",
    "messages/en-US.json",
    "public/favicon.ico",
  ])("classifies frontend-only path %s as frontend only", (filePath) => {
    expect(runScope(`${filePath}\n`)).toEqual(FRONTEND_ONLY);
    expect(runScope(`${filePath}\0`, ["--null"])).toEqual(FRONTEND_ONLY);
  });

  it.each([
    "cmd/jaxos/serve.go",
    "internal/update/checker.go",
    "scripts/install.sh",
  ])("classifies Go-only path %s as go only", (filePath) => {
    expect(runScope(`${filePath}\n`)).toEqual(GO_ONLY);
    expect(runScope(`${filePath}\0`, ["--null"])).toEqual(GO_ONLY);
  });

  it.each([
    "workflow/contracts/builder-contract.md",
    "workflow/skills/jaxflow/SKILL.md",
    "workflow/hooks/embed.go",
  ])("classifies workflow path %s as go + docs", (filePath) => {
    expect(runScope(`${filePath}\n`)).toEqual({ docs: true, frontend: false, go: true });
    expect(runScope(`${filePath}\0`, ["--null"])).toEqual({ docs: true, frontend: false, go: true });
  });

  it("combines multiple paths additively", () => {
    expect(runScope("README.md\ninternal/update/checker.go\n")).toEqual({
      docs: true,
      frontend: false,
      go: true,
    });
    expect(runScope("src/App.tsx\ncmd/jaxos/serve.go\n")).toEqual({
      docs: false,
      frontend: true,
      go: true,
    });
  });

  it.each([
    "docs/examples/example.go",
    "docs/examples/example.ts",
    "docs/examples/config.json",
    "src/foo.go",
    "public/foo.go",
    "public/data.json",
    "internal/foo.ts",
    "internal/foo/data.json",
    "workflow/foo.ts",
    "workflow/fixtures/agent-settings-v1.json",
    "workflow/hooks/claude-hooks.example.json",
    "docs/go.mod",
    "workflow/example/go.mod",
    "workflow/example/go.sum",
  ])("fails closed to full CI for compiler-discovered extension precedence path %s", (filePath) => {
    expect(runScope(`${filePath}\n`)).toEqual(FULL_CI);
    expect(runScope(`${filePath}\0`, ["--null"])).toEqual(FULL_CI);
  });

  it.each([
    "docs/examples/fixture.txt",
    ".github/workflows/ci.yml",
    "scripts/ci-scope.sh",
    "src/ci-scope.test.ts",
    "internal/webassets/embed_dist.go",
    "go.mod",
    "go.sum",
    "package.json",
    "pnpm-lock.yaml",
    "vite.config.ts",
    "index.html",
    "unknown-top-level.txt",
  ])("fails closed to full CI for fallback path %s", (filePath) => {
    expect(runScope(`${filePath}\n`)).toEqual(FULL_CI);
    expect(runScope(`${filePath}\0`, ["--null"])).toEqual(FULL_CI);
  });

  it("fails closed when a docs path is mixed with a fallback path", () => {
    expect(runScope("README.md\ngo.mod\n")).toEqual(FULL_CI);
    expect(runScope("README.md\0go.mod\0", ["--null"])).toEqual(FULL_CI);
  });

  it("handles empty input, blank/whitespace lines, and unterminated final records", () => {
    // Empty input
    expect(runScope("")).toEqual(FULL_CI);
    expect(runScope("", ["--null"])).toEqual(FULL_CI);

    // Blank / whitespace-only lines in newline mode
    expect(runScope("\n")).toEqual(FULL_CI);
    expect(runScope("   \n")).toEqual(FULL_CI);
    expect(runScope("README.md\n\n")).toEqual(FULL_CI);
    expect(runScope("README.md\n\ndocs/ARCHITECTURE.md\n")).toEqual(FULL_CI);

    // Unterminated final record in newline mode
    expect(runScope("README.md\ngo.mod")).toEqual(FULL_CI);
    expect(runScope("README.md\ndocs/ARCHITECTURE.md")).toEqual(DOCS_ONLY);

    // Unterminated final record in --null mode -> fail-closed
    expect(runScope("README.md\0docs/ARCHITECTURE.md", ["--null"])).toEqual(FULL_CI);
    expect(runScope("README.md\0go.mod", ["--null"])).toEqual(FULL_CI);

    // Empty record inside --null stream -> fail-closed
    expect(runScope("README.md\0\0", ["--null"])).toEqual(FULL_CI);
  });

  it.each([
    "docs/../go.mod",
    "/etc/passwd",
    "./README.md",
    "docs\\a.md",
    "docs/./ARCHITECTURE.md",
  ])("fails closed on unsafe path %s", (badPath) => {
    expect(runScope(`${badPath}\n`)).toEqual(FULL_CI);
    expect(runScope(`${badPath}\0`, ["--null"])).toEqual(FULL_CI);
  });

  it("handles filenames with spaces in --null mode", () => {
    expect(runScope("docs/Setup Guide.md\0", ["--null"])).toEqual(DOCS_ONLY);
  });

  it("exits with status 2 on invalid CLI arguments", () => {
    const res = runScopeRaw("README.md\n", ["--bogus"]);
    expect(res.status).toBe(2);
    expect(res.stdout).toBe("");
  });
});

describe("live CI workflow guard (.github/workflows/ci.yml)", () => {
  it("preserves job id ci, immutable BASE_SHA diff/log, self-change guard, output validation, and ci-scope.test.ts", () => {
    const yml = readFileSync(WORKFLOW_PATH, "utf8");
    expect(yml).toMatch(/^\s{2}ci:\s*$/m);
    expect(yml).toContain("BASE_SHA: ${{ github.event.pull_request.base.sha }}");
    expect(yml).not.toMatch(/git (diff|log)[^\n]*origin\//);
    expect(yml).toMatch(/git diff -z --no-renames --name-only "\$\{BASE_SHA\}\.\.HEAD"/);
    expect(yml).toContain("./scripts/ci-scope.sh --null");
    expect(yml).toContain("-e '.github/workflows/ci.yml'");
    expect(yml).toContain("-e 'scripts/ci-scope.sh'");
    expect(yml).toContain("-e 'src/ci-scope.test.ts'");
    expect(yml).toContain("^docs=(true|false)$");
    expect(yml).toContain("^frontend=(true|false)$");
    expect(yml).toContain("^go=(true|false)$");
    expect(yml).toContain('docs=false');
    expect(yml).toContain('frontend=false');
    expect(yml).toContain('go=false');
    expect(yml).toContain('cmp -s "$out_tmp"');
    expect(yml).toMatch(
      /- name: Static checks\n\s+if: steps\.scope\.outputs\.frontend == 'true'\n\s+run: pnpm exec vitest run[^\n]*\bsrc\/ci-scope\.test\.ts\b/,
    );
  });
});

describe("repo invariants for path-scoped CI", () => {
  it("findStrayGoFiles finds zero stray .go files in the live repo", () => {
    expect(findStrayGoFiles(REPO_ROOT)).toEqual([]);
  });

  it("findStrayGoFiles catches stray .go files while ignoring allowed roots and ignored dirs", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ci-scope-go-"));
    const outside = mkdtempSync(join(tmpdir(), "ci-scope-outside-"));
    try {
      writeFixture(tmp, "cmd/jaxos/main.go", "package main\n");
      writeFixture(tmp, "internal/core/a.go", "package core\n");
      writeFixture(tmp, "workflow/hooks/embed.go", "package hooks\n");
      writeFixture(tmp, ".git/ignored.go", "package x\n");
      writeFixture(tmp, "node_modules/pkg/ignored.go", "package x\n");
      writeFixture(tmp, ".local/scratch.go", "package x\n");
      writeFixture(tmp, ".jax-os/scratch.go", "package x\n");
      writeFixture(tmp, "web/dist/ignored.go", "package x\n");
      writeFixture(outside, "ext.go", "package ext\n");
      symlinkSync(outside, join(tmp, "docs-link"));

      writeFixture(tmp, "docs/examples/example.go", "package examples\n");
      writeFixture(tmp, "docs/cmd/nested.go", "package cmd\n");
      writeFixture(tmp, "stray.go", "package root\n");

      expect(findStrayGoFiles(tmp)).toEqual([
        "docs/cmd/nested.go",
        "docs/examples/example.go",
        "stray.go",
      ]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });

  it("findDocsImportsInSrc finds zero docs-only allowlisted imports in the live src/ tree and index.html", () => {
    expect(findDocsImportsInSrc(SRC_ROOT, REPO_ROOT)).toEqual([]);
  });

  it("findDocsImportsInSrc catches relative and @/ docs imports (with ?query/#hash) and ignores test files", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ci-scope-docs-imp-"));
    try {
      const srcDir = join(tmp, "src");
      writeFixture(
        tmp,
        "src/features/Help.tsx",
        [
          'import guide from "../../docs/guide.md?raw";',
          'import aliasGuide from "@/../docs/guide.md?raw";',
          'import shot from "../../docs/screenshots/a.png#hash";',
          'import { Link } from "react-router";',
          'import { x } from "@/types/mission";',
          "export const used = [guide, aliasGuide, shot, Link, x];",
        ].join("\n"),
      );
      writeFixture(
        tmp,
        "src/features/Help.test.tsx",
        'import fixture from "../../docs/guide.md?raw";\nexport const f = fixture;\n',
      );
      expect(findDocsImportsInSrc(srcDir, tmp)).toEqual([
        "features/Help.tsx:1",
        "features/Help.tsx:2",
        "features/Help.tsx:3",
      ]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("findDocsImportsInSrc catches docs-only inline script imports and asset refs in index.html", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ci-scope-html-imp-"));
    try {
      const srcDir = join(tmp, "src");
      mkdirSync(srcDir, { recursive: true });
      writeFixture(
        tmp,
        "index.html",
        [
          "<!doctype html>",
          "<html>",
          "  <head>",
          '    <link rel="icon" href="/src/app/icon.svg" />',
          '    <script type="module" src="/docs/guide.md?raw"></script>',
          '    <img src="/docs/screenshots/a.png" />',
          "  </head>",
          "  <body>",
          '    <script type="module">import g from "/docs/guide.md?raw";</script>',
          '    <script type="module" src="/src/spa/main.tsx"></script>',
          "  </body>",
          "</html>",
        ].join("\n"),
      );
      expect(findDocsImportsInSrc(srcDir, tmp)).toEqual([
        "index.html:5",
        "index.html:6",
        "index.html:9",
      ]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("checkWebassetsEmbedWholeDir passes on live internal/webassets", () => {
    expect(checkWebassetsEmbedWholeDir(WEBASSETS_DIR, REPO_ROOT)).toEqual([]);
  });

  it("checkWebassetsEmbedWholeDir rejects per-file embeds in additional .go files, zero directives, and out-of-tree symlinks", () => {
    const tmpMulti = mkdtempSync(join(tmpdir(), "ci-scope-embed-multi-"));
    const tmpEmpty = mkdtempSync(join(tmpdir(), "ci-scope-embed-empty-"));
    const tmpSym = mkdtempSync(join(tmpdir(), "ci-scope-embed-sym-"));
    const outside = mkdtempSync(join(tmpdir(), "ci-scope-embed-outside-"));
    try {
      // Multi-file: valid embed_dist.go + disallowed extra.go
      writeFixture(
        tmpMulti,
        "internal/webassets/embed_dist.go",
        "//go:build embedweb\npackage webassets\n//go:embed all:dist\nvar distFS embed.FS\n",
      );
      writeFixture(
        tmpMulti,
        "internal/webassets/extra.go",
        "//go:build embedweb\npackage webassets\n//go:embed dist/favicon.ico\nvar iconFS embed.FS\n",
      );
      expect(checkWebassetsEmbedWholeDir(join(tmpMulti, "internal", "webassets"), tmpMulti)).toEqual([
        "extra.go:3: disallowed embed directive '//go:embed dist/favicon.ico' (only '//go:embed all:dist' is permitted)",
      ]);

      // Zero //go:embed directives
      writeFixture(
        tmpEmpty,
        "internal/webassets/embed_stub.go",
        "//go:build !embedweb\npackage webassets\nvar x int\n",
      );
      expect(checkWebassetsEmbedWholeDir(join(tmpEmpty, "internal", "webassets"), tmpEmpty)).toEqual([
        "missing //go:embed all:dist directive across internal/webassets",
      ]);

      // Out-of-tree symlink rejected before read
      writeFixture(
        outside,
        "embed_dist.go",
        "//go:build embedweb\npackage webassets\n//go:embed all:dist\nvar distFS embed.FS\n",
      );
      mkdirSync(join(tmpSym, "internal", "webassets"), { recursive: true });
      symlinkSync(
        join(outside, "embed_dist.go"),
        join(tmpSym, "internal", "webassets", "embed_dist.go"),
      );
      const symViolations = checkWebassetsEmbedWholeDir(join(tmpSym, "internal", "webassets"), tmpSym);
      expect(symViolations).toContain("embed_dist.go: symlink resolves outside repo root");
    } finally {
      rmSync(tmpMulti, { recursive: true, force: true });
      rmSync(tmpEmpty, { recursive: true, force: true });
      rmSync(tmpSym, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });
});
