import { spawnSync } from "node:child_process";
import { chmodSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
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

function tryRealpath(target: string): { ok: true; real: string } | { ok: false } {
  try {
    return { ok: true, real: realpathSync.native(target) };
  } catch {
    return { ok: false };
  }
}

function isContained(realRoot: string, realTarget: string, allowEqual = false): boolean {
  const rel = relative(realRoot, realTarget);
  if (rel === "") return allowEqual;
  return rel !== ".." && !rel.startsWith(`..${sep}`) && !isAbsolute(rel);
}

function isRepoRelative(relToRepo: string): boolean {
  return relToRepo !== "" && relToRepo !== ".." && !relToRepo.startsWith("../") && !isAbsolute(relToRepo);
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

function resolveGlobPattern(
  srcRoot: string,
  repoRoot: string,
  fromFileAbs: string,
  rawPattern: string,
): string | null {
  const withoutNegation = rawPattern.startsWith("!") ? rawPattern.slice(1) : rawPattern;
  const stripped = withoutNegation.replace(/#.*$/, "").replace(/\?[a-zA-Z0-9_=&%-]*$/, "");
  if (stripped.startsWith("@/")) {
    return resolve(srcRoot, stripped.slice(2));
  }
  if (stripped.startsWith("./") || stripped.startsWith("../")) {
    return resolve(dirname(fromFileAbs), stripped);
  }
  if (stripped.startsWith("/") && !stripped.startsWith("//")) {
    return resolve(repoRoot, stripped.slice(1));
  }
  return null;
}

const GLOB_META_RE = /[*?[{]/;
const DOCS_GLOB_ALLOWED_EXT_RE = /\.(md|png|jpg|jpeg|webp)$/;

function literalTrailingExt(pattern: string): string | null {
  const lastMeta = Math.max(
    pattern.lastIndexOf("*"),
    pattern.lastIndexOf("?"),
    pattern.lastIndexOf("["),
    pattern.lastIndexOf("]"),
    pattern.lastIndexOf("{"),
    pattern.lastIndexOf("}"),
  );
  const tail = lastMeta === -1 ? pattern : pattern.slice(lastMeta + 1);
  const lastSlash = tail.lastIndexOf("/");
  const baseTail = lastSlash === -1 ? tail : tail.slice(lastSlash + 1);
  const match = /\.[A-Za-z0-9_-]+$/.exec(baseTail);
  return match ? match[0] : null;
}

function canGlobMatchDocsAllowlist(repoRelPattern: string): boolean {
  if (!isRepoRelative(repoRelPattern)) return false;
  if (isDocsAllowlistedPath(repoRelPattern)) return true;
  if (!GLOB_META_RE.test(repoRelPattern)) return false;
  const ext = literalTrailingExt(repoRelPattern);
  if (repoRelPattern === "docs" || repoRelPattern.startsWith("docs/")) {
    return ext === null || DOCS_GLOB_ALLOWED_EXT_RE.test(ext);
  }
  if (repoRelPattern === ".github" || repoRelPattern.startsWith(".github/")) {
    return ext === null || ext === ".md";
  }
  const firstSegment = repoRelPattern.split("/", 1)[0];
  if (!GLOB_META_RE.test(firstSegment)) return false;
  return ext === null || DOCS_GLOB_ALLOWED_EXT_RE.test(ext) || ext === ".example";
}

const NAMED_HTML_ENTITIES: Record<string, string> = {
  amp: "&",
  quot: '"',
  apos: "'",
  lt: "<",
  gt: ">",
  sol: "/",
  num: "#",
  quest: "?",
};

function decodeHtmlEntities(value: string): string {
  return value.replace(
    /&(?:#(\d+);?|#[xX]([0-9a-fA-F]+);?|([a-zA-Z]+);)/g,
    (match, dec, hex, named) => {
      if (dec !== undefined) {
        const cp = Number.parseInt(dec, 10);
        return Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : match;
      }
      if (hex !== undefined) {
        const cp = Number.parseInt(hex, 16);
        return Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : match;
      }
      if (named !== undefined) {
        return NAMED_HTML_ENTITIES[named.toLowerCase()] ?? match;
      }
      return match;
    },
  );
}

function resolveHtmlAssetRef(srcRoot: string, repoRoot: string, rawRef: string): string | null {
  const ref = decodeHtmlEntities(rawRef).trim().split(/[?#]/, 1)[0];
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
  onGlobPattern?: (patternNode: ts.StringLiteralLike) => void,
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
      } else if (
        onGlobPattern
        && ts.isPropertyAccessExpression(node.expression)
        && (node.expression.name.text === "glob" || node.expression.name.text === "globEager")
        && ts.isMetaProperty(node.expression.expression)
        && node.expression.expression.keywordToken === ts.SyntaxKind.ImportKeyword
      ) {
        const firstArg = node.arguments[0];
        if (ts.isStringLiteralLike(firstArg)) {
          onGlobPattern(firstArg);
        } else if (ts.isArrayLiteralExpression(firstArg)) {
          for (const elem of firstArg.elements) {
            if (ts.isStringLiteralLike(elem)) {
              onGlobPattern(elem);
            }
          }
        }
      }
    }
    ts.forEachChild(node, visit);
  };
  visit(sourceFile);
}

const HTML_ASSET_TAG_RE = /<(script|link|img)(?=[\s/>])((?:"[^"]*"|'[^']*'|[^>"'])*)>/gi;
const HTML_ATTR_RE = /([^\s"'=<>`/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
const INLINE_SCRIPT_RE = /<script(?=[\s/>])((?:"[^"]*"|'[^']*'|[^>"'])*)>([\s\S]*?)<\/script\s*>/gi;

export function findDocsImportsInSrc(srcRoot: string, repoRoot: string): string[] {
  const realRepoRoot = realpathSync.native(repoRoot);
  const resolvedSrc = tryRealpath(srcRoot);
  if (!resolvedSrc.ok || !statSync(resolvedSrc.real).isDirectory() || !isContained(realRepoRoot, resolvedSrc.real, true)) {
    return ["srcRoot: unsafe source directory"];
  }
  const realSrcRoot = resolvedSrc.real;

  const violations = new Set<string>();
  const recordIfDocs = (resolvedTarget: string | null, label: string) => {
    if (resolvedTarget === null) return;
    const relToRepo = relative(realRepoRoot, resolvedTarget).replace(/\\/g, "/");
    if (isRepoRelative(relToRepo) && isDocsAllowlistedPath(relToRepo)) {
      violations.add(label);
      return;
    }
    const resolvedReal = tryRealpath(resolvedTarget);
    if (resolvedReal.ok) {
      const canonicalRel = relative(realRepoRoot, resolvedReal.real).replace(/\\/g, "/");
      if (!isContained(realRepoRoot, resolvedReal.real, false) || isDocsAllowlistedPath(canonicalRel)) {
        violations.add(label);
      }
    }
  };

  const recordIfDocsGlob = (resolvedPattern: string | null, label: string) => {
    if (resolvedPattern === null) return;
    const relToRepo = relative(realRepoRoot, resolvedPattern).replace(/\\/g, "/");
    if (canGlobMatchDocsAllowlist(relToRepo)) {
      violations.add(label);
      return;
    }
    const firstGlob = resolvedPattern.search(GLOB_META_RE);
    if (firstGlob === -1) {
      recordIfDocs(resolvedPattern, label);
      return;
    }
    const prefixBeforeGlob = resolvedPattern.slice(0, firstGlob);
    const lastSep = prefixBeforeGlob.lastIndexOf(sep);
    if (lastSep > 0) {
      const staticDir = prefixBeforeGlob.slice(0, lastSep);
      const remainder = resolvedPattern.slice(lastSep + 1);
      const resolvedDir = tryRealpath(staticDir);
      if (resolvedDir.ok) {
        if (!isContained(realRepoRoot, resolvedDir.real, true)) {
          violations.add(label);
          return;
        }
        const canonicalRel = relative(realRepoRoot, join(resolvedDir.real, remainder)).replace(/\\/g, "/");
        if (canGlobMatchDocsAllowlist(canonicalRel)) {
          violations.add(label);
        }
      }
    }
  };

  for (const rel of listProductionSources(realSrcRoot)) {
    const absFile = resolve(realSrcRoot, rel);
    const resolvedFile = tryRealpath(absFile);
    if (!resolvedFile.ok || !isContained(realRepoRoot, resolvedFile.real, false) || !statSync(resolvedFile.real).isFile()) {
      violations.add(`${rel}: unsafe source file`);
      continue;
    }
    const content = readFileSync(resolvedFile.real, "utf8");
    const sourceFile = ts.createSourceFile(rel, content, ts.ScriptTarget.Latest, true, scriptKindFor(rel));
    visitModuleSpecifiers(
      sourceFile,
      (specNode) => {
        const resolved = resolveSpecifier(realSrcRoot, realRepoRoot, resolvedFile.real, specNode.text);
        const { line } = sourceFile.getLineAndCharacterOfPosition(specNode.getStart(sourceFile));
        recordIfDocs(resolved, `${rel}:${line + 1}`);
      },
      (patternNode) => {
        const resolved = resolveGlobPattern(realSrcRoot, realRepoRoot, resolvedFile.real, patternNode.text);
        const { line } = sourceFile.getLineAndCharacterOfPosition(patternNode.getStart(sourceFile));
        recordIfDocsGlob(resolved, `${rel}:${line + 1}`);
      },
    );
  }

  const indexPath = join(realRepoRoot, "index.html");
  if (existsSync(indexPath)) {
    const resolvedIndex = tryRealpath(indexPath);
    if (resolvedIndex.ok && isContained(realRepoRoot, resolvedIndex.real, false) && statSync(resolvedIndex.real).isFile()) {
      const html = readFileSync(resolvedIndex.real, "utf8");
      const htmlWithoutComments = html.replace(/<!--[\s\S]*?-->/g, (m) => m.replace(/[^\n]/g, " "));

      for (const tagMatch of htmlWithoutComments.matchAll(HTML_ASSET_TAG_RE)) {
        const tag = tagMatch[1].toLowerCase();
        const targetAttr = tag === "link" ? "href" : "src";
        const attrs = tagMatch[2];
        const attrsOffset = (tagMatch.index ?? 0) + 1 + tagMatch[1].length;
        for (const attrMatch of attrs.matchAll(HTML_ATTR_RE)) {
          const attrName = attrMatch[1].toLowerCase();
          if (attrName !== targetAttr) continue;
          const rawRef = attrMatch[2] ?? attrMatch[3] ?? attrMatch[4];
          if (rawRef === undefined) continue;
          const resolved = resolveHtmlAssetRef(realSrcRoot, realRepoRoot, rawRef);
          const line = lineAtOffset(html, attrsOffset + (attrMatch.index ?? 0));
          recordIfDocs(resolved, `index.html:${line}`);
        }
      }

      for (const scriptMatch of htmlWithoutComments.matchAll(INLINE_SCRIPT_RE)) {
        const body = scriptMatch[2];
        if (body.trim() === "") continue;
        const bodyStart = (scriptMatch.index ?? 0) + "<script".length + scriptMatch[1].length + 1;
        const sourceFile = ts.createSourceFile("index.html", body, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
        visitModuleSpecifiers(
          sourceFile,
          (specNode) => {
            const resolved = resolveSpecifier(realSrcRoot, realRepoRoot, resolvedIndex.real, specNode.text);
            const line = lineAtOffset(html, bodyStart + specNode.getStart(sourceFile));
            recordIfDocs(resolved, `index.html:${line}`);
          },
          (patternNode) => {
            const resolved = resolveGlobPattern(realSrcRoot, realRepoRoot, resolvedIndex.real, patternNode.text);
            const line = lineAtOffset(html, bodyStart + patternNode.getStart(sourceFile));
            recordIfDocsGlob(resolved, `index.html:${line}`);
          },
        );
      }
    }
  }

  return [...violations].sort();
}

function extractGoEmbedDirectives(content: string): Array<{ line: number; text: string }> {
  const directives: Array<{ line: number; text: string }> = [];
  type State = "code" | "blockComment" | "rawString" | "doubleQuotedString" | "runeLiteral";
  let state: State = "code";
  let line = 1;

  for (let i = 0; i < content.length; i++) {
    const ch = content[i];
    const next = content[i + 1];

    if (state === "code") {
      if (ch === "/" && next === "/") {
        let j = i - 1;
        while (j >= 0 && (content[j] === " " || content[j] === "\t")) {
          j -= 1;
        }
        const onlyHorizontalWsBefore = j < 0 || content[j] === "\n";
        const start = i;
        const directiveLine = line;
        while (i < content.length && content[i] !== "\n") {
          i += 1;
        }
        const rawComment = content.slice(start, i).replace(/\r$/, "");
        if (onlyHorizontalWsBefore && /^\/\/go:embed\b/.test(rawComment)) {
          directives.push({ line: directiveLine, text: rawComment.trim() });
        }
        if (i < content.length && content[i] === "\n") {
          line += 1;
        }
        continue;
      }
      if (ch === "/" && next === "*") {
        state = "blockComment";
        i += 1;
        continue;
      }
      if (ch === "`") {
        state = "rawString";
        continue;
      }
      if (ch === '"') {
        state = "doubleQuotedString";
        continue;
      }
      if (ch === "'") {
        state = "runeLiteral";
        continue;
      }
      if (ch === "\n") {
        line += 1;
      }
    } else if (state === "blockComment") {
      if (ch === "*" && next === "/") {
        state = "code";
        i += 1;
        continue;
      }
      if (ch === "\n") {
        line += 1;
      }
    } else if (state === "rawString") {
      if (ch === "`") {
        state = "code";
        continue;
      }
      if (ch === "\n") {
        line += 1;
      }
    } else if (state === "doubleQuotedString") {
      if (ch === "\\") {
        if (next === "\n") line += 1;
        i += 1;
        continue;
      }
      if (ch === '"') {
        state = "code";
        continue;
      }
      if (ch === "\n") {
        state = "code";
        line += 1;
      }
    } else if (state === "runeLiteral") {
      if (ch === "\\") {
        if (next === "\n") line += 1;
        i += 1;
        continue;
      }
      if (ch === "'") {
        state = "code";
        continue;
      }
      if (ch === "\n") {
        state = "code";
        line += 1;
      }
    }
  }

  return directives;
}

export function checkWebassetsEmbedWholeDir(webassetsDir: string, repoRoot: string): string[] {
  const realRepoRoot = realpathSync.native(repoRoot);
  const resolvedWebassets = tryRealpath(webassetsDir);
  if (!resolvedWebassets.ok) {
    return ["webassets directory is missing or a dangling symlink"];
  }
  const realWebassetsDir = resolvedWebassets.real;
  if (!isContained(realRepoRoot, realWebassetsDir, false) || !statSync(realWebassetsDir).isDirectory()) {
    return ["webassets directory resolves outside repo root or is not a directory"];
  }

  const violations: string[] = [];
  let directiveCount = 0;

  const scanGoFile = (realFile: string, relPath: string) => {
    const content = readFileSync(realFile, "utf8");
    for (const directive of extractGoEmbedDirectives(content)) {
      directiveCount += 1;
      if (directive.text !== "//go:embed all:dist") {
        violations.push(
          `${relPath}:${directive.line}: disallowed embed directive '${directive.text}' (only '//go:embed all:dist' is permitted)`,
        );
      }
    }
  };

  const walk = (absDir: string, relDir: string) => {
    for (const entry of readdirSync(absDir, { withFileTypes: true })) {
      const entryPath = join(absDir, entry.name);
      const relPath = relDir === "" ? entry.name : `${relDir}/${entry.name}`;

      if (entry.isSymbolicLink()) {
        const resolvedTarget = tryRealpath(entryPath);
        if (!resolvedTarget.ok) {
          violations.push(`${relPath}: dangling symlink inside webassets`);
          continue;
        }
        if (!isContained(realRepoRoot, resolvedTarget.real, false)) {
          violations.push(`${relPath}: symlink resolves outside repo root`);
          continue;
        }
        if (entry.name.endsWith(".go") && !entry.name.endsWith("_test.go")) {
          if (!statSync(resolvedTarget.real).isFile()) {
            violations.push(`${relPath}: non-regular .go symlink target`);
          } else {
            scanGoFile(resolvedTarget.real, relPath);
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
        const resolvedFile = tryRealpath(entryPath);
        if (!resolvedFile.ok) {
          violations.push(`${relPath}: unreadable .go file`);
          continue;
        }
        if (!isContained(realRepoRoot, resolvedFile.real, false) || !statSync(resolvedFile.real).isFile()) {
          violations.push(`${relPath}: .go file resolves outside repo root or is not a regular file`);
          continue;
        }
        scanGoFile(resolvedFile.real, relPath);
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

function extractWorkflowStepRun(yml: string, stepName: string): string {
  const lines = yml.split(/\r?\n/);
  const escaped = stepName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const stepHeaderRe = new RegExp(`^(\\s*)-\\s+name:\\s+${escaped}\\s*$`);
  let stepIndent = -1;
  let i = 0;

  for (; i < lines.length; i++) {
    const match = lines[i].match(stepHeaderRe);
    if (match) {
      stepIndent = match[1].length;
      i += 1;
      break;
    }
  }
  if (stepIndent === -1) {
    throw new Error(`Workflow step not found: ${stepName}`);
  }

  let runIndent = -1;
  for (; i < lines.length; i++) {
    const line = lines[i];
    if (line.trim() === "") continue;
    const indent = line.length - line.trimStart().length;
    if (indent <= stepIndent) break;
    const runMatch = line.match(/^(\s*)run:\s*\|-?\s*$/);
    if (runMatch) {
      runIndent = runMatch[1].length;
      i += 1;
      break;
    }
  }
  if (runIndent === -1) {
    throw new Error(`Multiline run block not found for step: ${stepName}`);
  }

  const body: string[] = [];
  let blockIndent = -1;
  for (; i < lines.length; i++) {
    const line = lines[i];
    if (line.trim() === "") {
      body.push("");
      continue;
    }
    const indent = line.length - line.trimStart().length;
    if (blockIndent === -1) {
      if (indent <= runIndent) break;
      blockIndent = indent;
    } else if (indent < blockIndent) {
      break;
    }
    body.push(line.slice(blockIndent));
  }

  while (body.length > 0 && body[body.length - 1] === "") {
    body.pop();
  }
  return `${body.join("\n")}\n`;
}

export function isolatedGitEnv(
  baseEnv: NodeJS.ProcessEnv,
  extra: Record<string, string> = {},
): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {};
  for (const [key, value] of Object.entries(baseEnv)) {
    if (!key.startsWith("GIT_")) {
      env[key] = value;
    }
  }
  env.GIT_CONFIG_NOSYSTEM = "1";
  env.GIT_CONFIG_GLOBAL = "/dev/null";
  return { ...env, ...extra };
}

function runGit(
  cwd: string,
  args: string[],
  baseEnv: NodeJS.ProcessEnv = process.env,
): string {
  const res = spawnSync("git", ["-c", "core.hooksPath=/dev/null", ...args], {
    cwd,
    env: isolatedGitEnv(baseEnv),
    encoding: "utf8",
  });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    throw new Error(`git ${args.join(" ")} failed (${res.status}): ${res.stderr}`);
  }
  return res.stdout.trim();
}

function initWorkflowFixtureRepo(
  classifierScript?: string,
  baseEnv: NodeJS.ProcessEnv = process.env,
): {
  repoDir: string;
  outDir: string;
  baseSha: string;
  cleanup: () => void;
} {
  const repoDir = mkdtempSync(join(tmpdir(), "ci-scope-wf-repo-"));
  const outDir = mkdtempSync(join(tmpdir(), "ci-scope-wf-out-"));
  try {
    runGit(repoDir, ["init"], baseEnv);
    runGit(repoDir, ["config", "user.email", "test@example.com"], baseEnv);
    runGit(repoDir, ["config", "user.name", "Test"], baseEnv);
    runGit(repoDir, ["config", "commit.gpgsign", "false"], baseEnv);

    writeFixture(repoDir, "README.md", "# Base\n");
    const destScript = join(repoDir, "scripts", "ci-scope.sh");
    mkdirSync(dirname(destScript), { recursive: true });
    if (classifierScript !== undefined) {
      writeFileSync(destScript, classifierScript);
    } else {
      copyFileSync(SCRIPT_PATH, destScript);
    }
    chmodSync(destScript, 0o755);

    runGit(repoDir, ["add", "."], baseEnv);
    runGit(repoDir, ["commit", "-m", "base"], baseEnv);
    const baseSha = runGit(repoDir, ["rev-parse", "HEAD"], baseEnv);
    return {
      repoDir,
      outDir,
      baseSha,
      cleanup: () => {
        rmSync(repoDir, { recursive: true, force: true });
        rmSync(outDir, { recursive: true, force: true });
      },
    };
  } catch (err) {
    rmSync(repoDir, { recursive: true, force: true });
    rmSync(outDir, { recursive: true, force: true });
    throw err;
  }
}

function runWorkflowScopeStep(
  scopeScript: string,
  repoDir: string,
  outDir: string,
  baseSha: string,
  options: {
    eventName?: string;
    baseEnv?: NodeJS.ProcessEnv;
    extraEnv?: Record<string, string>;
  } = {},
): { status: number | null; stdout: string; stderr: string; githubOutput: string } {
  const { eventName = "pull_request", baseEnv = process.env, extraEnv = {} } = options;
  const githubOutputPath = join(outDir, `github-output-${Math.random().toString(36).slice(2)}`);
  writeFileSync(githubOutputPath, "");
  const res = spawnSync("bash", ["-c", scopeScript], {
    cwd: repoDir,
    env: isolatedGitEnv(baseEnv, {
      EVENT_NAME: eventName,
      BASE_SHA: baseSha,
      GITHUB_OUTPUT: githubOutputPath,
      ...extraEnv,
    }),
    encoding: "utf8",
  });
  expect(res.error).toBeUndefined();
  return {
    status: res.status,
    stdout: res.stdout,
    stderr: res.stderr,
    githubOutput: readFileSync(githubOutputPath, "utf8"),
  };
}

describe("live CI workflow guard (.github/workflows/ci.yml)", () => {
  const workflowYml = readFileSync(WORKFLOW_PATH, "utf8");
  const scopeScript = extractWorkflowStepRun(workflowYml, "Detect changed scope");

  it("preserves job id ci, immutable BASE_SHA diff/log, self-change guard, output validation, and ci-scope.test.ts", () => {
    expect(workflowYml).toMatch(/^\s{2}ci:\s*$/m);
    expect(workflowYml).toContain("BASE_SHA: ${{ github.event.pull_request.base.sha }}");
    expect(workflowYml).not.toMatch(/git (diff|log)[^\n]*origin\//);
    expect(workflowYml).toMatch(/git diff -z --no-renames --name-only "\$\{BASE_SHA\}\.\.HEAD"/);
    expect(workflowYml).toContain("./scripts/ci-scope.sh --null");
    expect(workflowYml).toContain("-e '.github/workflows/ci.yml'");
    expect(workflowYml).toContain("-e 'scripts/ci-scope.sh'");
    expect(workflowYml).toContain("-e 'src/ci-scope.test.ts'");
    expect(workflowYml).toContain("^docs=(true|false)$");
    expect(workflowYml).toContain("^frontend=(true|false)$");
    expect(workflowYml).toContain("^go=(true|false)$");
    expect(workflowYml).toContain("docs=false");
    expect(workflowYml).toContain("frontend=false");
    expect(workflowYml).toContain("go=false");
    expect(workflowYml).toContain('cmp -s "$out_tmp"');
    expect(workflowYml).toMatch(
      /- name: Static checks\n\s+if: steps\.scope\.outputs\.frontend == 'true'\n\s+run: pnpm exec vitest run[^\n]*\bsrc\/ci-scope\.test\.ts\b/,
    );
  });

  it("executes Detect changed scope on a docs-only commit and emits narrow docs-only flags", () => {
    const fixture = initWorkflowFixtureRepo();
    try {
      writeFixture(fixture.repoDir, "README.md", "# Updated docs\n");
      runGit(fixture.repoDir, ["add", "README.md"]);
      runGit(fixture.repoDir, ["commit", "-m", "docs update"]);

      const result = runWorkflowScopeStep(scopeScript, fixture.repoDir, fixture.outDir, fixture.baseSha);
      expect(result.status).toBe(0);
      expect(result.githubOutput).toBe("docs=true\nfrontend=false\ngo=false\n");
    } finally {
      fixture.cleanup();
    }
  });

  it("isolates fixture Git commands and workflow subprocess from inherited GIT_* env vars", () => {
    const parentDir = mkdtempSync(join(tmpdir(), "ci-scope-parent-repo-"));
    let fixture: ReturnType<typeof initWorkflowFixtureRepo> | null = null;
    try {
      runGit(parentDir, ["init"]);
      runGit(parentDir, ["config", "user.email", "parent@example.com"]);
      runGit(parentDir, ["config", "user.name", "Parent Author"]);
      runGit(parentDir, ["config", "commit.gpgsign", "false"]);
      writeFixture(parentDir, "README.md", "# Parent\n");
      runGit(parentDir, ["add", "."]);
      runGit(parentDir, ["commit", "-m", "parent init"]);
      const parentHead = runGit(parentDir, ["rev-parse", "HEAD"]);

      const pollutedEnv: NodeJS.ProcessEnv = {
        ...process.env,
        GIT_DIR: join(parentDir, ".git"),
        GIT_WORK_TREE: parentDir,
        GIT_INDEX_FILE: join(parentDir, ".git", "index"),
        GIT_COMMON_DIR: join(parentDir, ".git"),
        GIT_OBJECT_DIRECTORY: join(parentDir, ".git", "objects"),
      };

      const cleaned = isolatedGitEnv(pollutedEnv);
      expect(cleaned.GIT_DIR).toBeUndefined();
      expect(cleaned.GIT_WORK_TREE).toBeUndefined();
      expect(cleaned.GIT_INDEX_FILE).toBeUndefined();
      expect(cleaned.GIT_CONFIG_NOSYSTEM).toBe("1");
      expect(cleaned.GIT_CONFIG_GLOBAL).toBe("/dev/null");

      fixture = initWorkflowFixtureRepo(undefined, pollutedEnv);
      writeFixture(fixture.repoDir, "README.md", "# Child docs update\n");
      runGit(fixture.repoDir, ["add", "README.md"], pollutedEnv);
      runGit(fixture.repoDir, ["commit", "-m", "child docs update"], pollutedEnv);

      const result = runWorkflowScopeStep(
        scopeScript,
        fixture.repoDir,
        fixture.outDir,
        fixture.baseSha,
        { baseEnv: pollutedEnv },
      );
      expect(result.status).toBe(0);
      expect(result.githubOutput).toBe("docs=true\nfrontend=false\ngo=false\n");

      expect(runGit(parentDir, ["rev-parse", "HEAD"])).toBe(parentHead);
      expect(runGit(parentDir, ["config", "--local", "user.name"])).toBe("Parent Author");
      expect(runGit(parentDir, ["status", "--porcelain"])).toBe("");
    } finally {
      fixture?.cleanup();
      rmSync(parentDir, { recursive: true, force: true });
    }
  });

  it.each([
    ".github/workflows/ci.yml",
    "scripts/ci-scope.sh",
    "src/ci-scope.test.ts",
  ])("forces full CI on self-change of %s without invoking the classifier", (selfPath) => {
    const sentinel = join(tmpdir(), `ci-scope-wf-self-${Math.random().toString(36).slice(2)}`);
    const stub = `#!/usr/bin/env bash\ntouch "${sentinel}"\nprintf 'docs=false\\nfrontend=false\\ngo=false\\n'\n`;
    const fixture = initWorkflowFixtureRepo(stub);
    try {
      if (selfPath === "scripts/ci-scope.sh") {
        writeFixture(fixture.repoDir, selfPath, `${stub}# touched\n`);
        chmodSync(join(fixture.repoDir, selfPath), 0o755);
      } else {
        writeFixture(fixture.repoDir, selfPath, `# modified ${selfPath}\n`);
      }
      runGit(fixture.repoDir, ["add", selfPath]);
      runGit(fixture.repoDir, ["commit", "-m", `modify ${selfPath}`]);

      const result = runWorkflowScopeStep(scopeScript, fixture.repoDir, fixture.outDir, fixture.baseSha);
      expect(result.status).toBe(0);
      expect(result.githubOutput).toBe("docs=true\nfrontend=true\ngo=true\n");
      expect(existsSync(sentinel)).toBe(false);
    } finally {
      rmSync(sentinel, { force: true });
      fixture.cleanup();
    }
  });

  it("fails closed to full CI without invoking classifier when git diff fails", () => {
    const sentinel = join(tmpdir(), `ci-scope-wf-diff-fail-${Math.random().toString(36).slice(2)}`);
    const stub = `#!/usr/bin/env bash\ntouch "${sentinel}"\nprintf 'docs=false\\nfrontend=false\\ngo=false\\n'\n`;
    const fixture = initWorkflowFixtureRepo(stub);
    try {
      const fakeBin = join(fixture.outDir, "fakebin-git");
      mkdirSync(fakeBin, { recursive: true });
      writeFixture(fixture.repoDir, "README.md", "# Docs change\n");
      runGit(fixture.repoDir, ["add", "README.md"]);
      runGit(fixture.repoDir, ["commit", "-m", "docs change"]);

      const realGit = spawnSync("bash", ["-c", "command -v git"], { encoding: "utf8" }).stdout.trim();
      expect(realGit).not.toBe("");
      const fakeGit = join(fakeBin, "git");
      writeFileSync(
        fakeGit,
        `#!/usr/bin/env bash\nif [ "\${1:-}" = "diff" ]; then\n  exit 1\nfi\nexec "${realGit}" "$@"\n`,
      );
      chmodSync(fakeGit, 0o755);

      const result = runWorkflowScopeStep(scopeScript, fixture.repoDir, fixture.outDir, fixture.baseSha, {
        extraEnv: { PATH: `${fakeBin}:${process.env.PATH ?? ""}` },
      });
      expect(result.status).toBe(0);
      expect(result.stdout).toContain("git diff failed");
      expect(result.githubOutput).toBe("docs=true\nfrontend=true\ngo=true\n");
      expect(existsSync(sentinel)).toBe(false);
    } finally {
      rmSync(sentinel, { force: true });
      fixture.cleanup();
    }
  });

  it("fails closed to full CI without invoking classifier when self-change grep fails", () => {
    const sentinel = join(tmpdir(), `ci-scope-wf-grep-fail-${Math.random().toString(36).slice(2)}`);
    const stub = `#!/usr/bin/env bash\ntouch "${sentinel}"\nprintf 'docs=false\\nfrontend=false\\ngo=false\\n'\n`;
    const fixture = initWorkflowFixtureRepo(stub);
    try {
      const fakeBin = join(fixture.outDir, "fakebin-grep");
      mkdirSync(fakeBin, { recursive: true });
      writeFixture(fixture.repoDir, "README.md", "# Docs change\n");
      runGit(fixture.repoDir, ["add", "README.md"]);
      runGit(fixture.repoDir, ["commit", "-m", "docs change"]);

      const fakeGrep = join(fakeBin, "grep");
      writeFileSync(fakeGrep, "#!/usr/bin/env bash\nexit 2\n");
      chmodSync(fakeGrep, 0o755);

      const result = runWorkflowScopeStep(scopeScript, fixture.repoDir, fixture.outDir, fixture.baseSha, {
        extraEnv: { PATH: `${fakeBin}:${process.env.PATH ?? ""}` },
      });
      expect(result.status).toBe(0);
      expect(result.stdout).toContain("Self-change grep failed (exit 2)");
      expect(result.githubOutput).toBe("docs=true\nfrontend=true\ngo=true\n");
      expect(existsSync(sentinel)).toBe(false);
    } finally {
      rmSync(sentinel, { force: true });
      fixture.cleanup();
    }
  });

  it.each([
    {
      label: "all-false output",
      stubBody: "printf 'docs=false\\nfrontend=false\\ngo=false\\n'",
    },
    {
      label: "NUL byte in output",
      stubBody: "printf 'docs=true\\0\\nfrontend=false\\ngo=false\\n'",
    },
    {
      label: "non-zero classifier exit",
      stubBody: "exit 1",
    },
  ])("fails closed to full CI on malformed classifier behavior ($label)", ({ stubBody }) => {
    const sentinel = join(tmpdir(), `ci-scope-wf-called-${Math.random().toString(36).slice(2)}`);
    const fixture = initWorkflowFixtureRepo(
      `#!/usr/bin/env bash\ntouch "${sentinel}"\n${stubBody}\n`,
    );
    try {
      writeFixture(fixture.repoDir, "README.md", "# Docs change triggering stub classifier\n");
      runGit(fixture.repoDir, ["add", "README.md"]);
      runGit(fixture.repoDir, ["commit", "-m", "docs change"]);

      const result = runWorkflowScopeStep(scopeScript, fixture.repoDir, fixture.outDir, fixture.baseSha);
      expect(result.status).toBe(0);
      expect(result.githubOutput).toBe("docs=true\nfrontend=true\ngo=true\n");
      expect(existsSync(sentinel)).toBe(true);
    } finally {
      rmSync(sentinel, { force: true });
      fixture.cleanup();
    }
  });

  it("fails closed to full CI when BASE_SHA is invalid or unreachable", () => {
    const fixture = initWorkflowFixtureRepo();
    try {
      writeFixture(fixture.repoDir, "README.md", "# Docs change\n");
      runGit(fixture.repoDir, ["add", "README.md"]);
      runGit(fixture.repoDir, ["commit", "-m", "docs change"]);

      const unreachable = runWorkflowScopeStep(scopeScript, fixture.repoDir, fixture.outDir, "0".repeat(40));
      expect(unreachable.status).toBe(0);
      expect(unreachable.githubOutput).toBe("docs=true\nfrontend=true\ngo=true\n");

      const invalid = runWorkflowScopeStep(scopeScript, fixture.repoDir, fixture.outDir, "not-a-sha");
      expect(invalid.status).toBe(0);
      expect(invalid.githubOutput).toBe("docs=true\nfrontend=true\ngo=true\n");
    } finally {
      fixture.cleanup();
    }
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

  it("findDocsImportsInSrc rejects a symlinked srcRoot pointing outside the repo without reading external files", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ci-scope-srcroot-"));
    const outside = mkdtempSync(join(tmpdir(), "ci-scope-srcroot-out-"));
    try {
      writeFixture(outside, "leak.ts", 'import g from "../docs/guide.md?raw";\nexport const x = g;\n');
      symlinkSync(outside, join(tmp, "src"));
      expect(findDocsImportsInSrc(join(tmp, "src"), tmp)).toEqual(["srcRoot: unsafe source directory"]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });

  it("findDocsImportsInSrc catches in-tree symlink imports pointing to docs-only files", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ci-scope-sym-imp-"));
    try {
      const srcDir = join(tmp, "src");
      writeFixture(tmp, "docs/guide.md", "# Guide\n");
      mkdirSync(srcDir, { recursive: true });
      symlinkSync(join("..", "docs", "guide.md"), join(srcDir, "guide.md"));
      writeFixture(tmp, "src/App.tsx", 'import g from "./guide.md?raw";\nexport const x = g;\n');
      expect(findDocsImportsInSrc(srcDir, tmp)).toEqual(["App.tsx:1"]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("findDocsImportsInSrc catches Vite import.meta.glob patterns matching docs-only paths while ignoring clean src globs", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ci-scope-glob-imp-"));
    try {
      const srcDir = join(tmp, "src");
      writeFixture(
        tmp,
        "src/App.tsx",
        [
          'const a = import.meta.glob("/docs/*.md", { eager: true, query: "?raw", import: "default" });',
          'const b = import.meta.glob(["./clean/*.ts", "../docs/screenshots/*.png"]);',
          'const c = import.meta.glob("./clean/*.ts");',
          'const d = import.meta.glob("/docs/nested/release-*");',
          'const e = import.meta.glob("@/components/*.tsx");',
          'const f = import.meta.glob("/src/**/*.ts");',
          'const g = import.meta.glob("/docs/examples/*.txt");',
          "export const used = [a, b, c, d, e, f, g];",
        ].join("\n"),
      );
      expect(findDocsImportsInSrc(srcDir, tmp)).toEqual(["App.tsx:1", "App.tsx:2", "App.tsx:4"]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("findDocsImportsInSrc catches docs-only inline script imports and entity-encoded asset refs in index.html while ignoring data-src and custom elements", () => {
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
          '    <!-- <img src="/docs/screenshots/a.png" /> -->',
          '    <img data-src="/docs/screenshots/a.png" />',
          '    <img-preview src="/docs/screenshots/a.png"></img-preview>',
          '    <img src="&#47;docs/screenshots/a.png" />',
          '    <img src="&#47docs/screenshots/a.png" />',
          '    <script type="module" src="&#x2f;docs/guide.md?raw"></script>',
          "  </head>",
          "  <body>",
          '    <script type="module">import g from "/docs/guide.md?raw";</script>',
          '    <script type="module" src="/src/spa/main.tsx"></script>',
          "  </body>",
          "</html>",
        ].join("\n"),
      );
      expect(findDocsImportsInSrc(srcDir, tmp)).toEqual([
        "index.html:10",
        "index.html:11",
        "index.html:12",
        "index.html:15",
        "index.html:5",
        "index.html:6",
      ]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("checkWebassetsEmbedWholeDir passes on live internal/webassets", () => {
    expect(checkWebassetsEmbedWholeDir(WEBASSETS_DIR, REPO_ROOT)).toEqual([]);
  });

  it("checkWebassetsEmbedWholeDir ignores //go:embed lines inside block comments and raw strings", () => {
    const tmpBlock = mkdtempSync(join(tmpdir(), "ci-scope-embed-block-"));
    const tmpRaw = mkdtempSync(join(tmpdir(), "ci-scope-embed-raw-"));
    try {
      writeFixture(
        tmpBlock,
        "internal/webassets/embed_dist.go",
        "package webassets\n/*\n//go:embed all:dist\n*/\nvar x int\n",
      );
      expect(checkWebassetsEmbedWholeDir(join(tmpBlock, "internal", "webassets"), tmpBlock)).toEqual([
        "missing //go:embed all:dist directive across internal/webassets",
      ]);

      writeFixture(
        tmpRaw,
        "internal/webassets/embed_dist.go",
        "package webassets\nconst s = `\n//go:embed all:dist\n`\n",
      );
      expect(checkWebassetsEmbedWholeDir(join(tmpRaw, "internal", "webassets"), tmpRaw)).toEqual([
        "missing //go:embed all:dist directive across internal/webassets",
      ]);
    } finally {
      rmSync(tmpBlock, { recursive: true, force: true });
      rmSync(tmpRaw, { recursive: true, force: true });
    }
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

  it("checkWebassetsEmbedWholeDir catches indented //go:embed directives inside grouped var (...) blocks", () => {
    const tmp = mkdtempSync(join(tmpdir(), "ci-scope-embed-grouped-"));
    try {
      writeFixture(
        tmp,
        "internal/webassets/embed_dist.go",
        [
          "//go:build embedweb",
          "package webassets",
          "//go:embed all:dist",
          "var distFS embed.FS",
          "var (",
          "\t//go:embed dist/favicon.ico",
          "\ticon embed.FS",
          ")",
        ].join("\n"),
      );
      expect(checkWebassetsEmbedWholeDir(join(tmp, "internal", "webassets"), tmp)).toEqual([
        "embed_dist.go:6: disallowed embed directive '//go:embed dist/favicon.ico' (only '//go:embed all:dist' is permitted)",
      ]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
