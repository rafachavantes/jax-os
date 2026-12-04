import { describe, expect, it } from "vitest";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const SRC_ROOT = fileURLToPath(new URL(".", import.meta.url));

const HEX_RE = /#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{4}|[0-9a-fA-F]{3})(?![0-9a-fA-F])/g;

// Paths this rule does not govern:
// - styles/ds/**: the token DEFINITIONS themselves, not a consumer of them.
// - *.test.ts / *.test.tsx: fixture data mimicking an EXTERNAL system's own color field
//   (Linear issue/label colors) -- never DS-token-governed UI. This is this plan's OWN 4th
//   exclusion, beyond the spec's literal 3-item list (see Global Constraints) -- flagged for
//   the owner, not silently invented.
function isExcludedPath(relPath: string): boolean {
  return relPath.startsWith("styles/ds/") || /\.test\.tsx?$/.test(relPath);
}

// Documented globals.css exception (AGENTS.md): --body-ink's two theme values.
// monacoTheme's resolveHex() "#000000" fallback is exempted by exact AST string-literal
// character offset spans below (never by line), so trailing hex on the same line is caught.
function isExcludedLine(relPath: string, line: string): boolean {
  return relPath === "app/globals.css" && line.includes("--body-ink:");
}

function listSourceFiles(root: string): string[] {
  return (readdirSync(root, { recursive: true }) as string[])
    .filter((p) => /\.(ts|tsx|css)$/.test(p))
    .filter((p) => statSync(`${root}/${p}`).isFile());
}

// Exact [start, end] character offset spans of `return "#000000"` string literals inside
// `function resolveHex(...) { ... }`, parsed by the real TypeScript AST — immune to braces
// inside strings/comments, never bleeding past the literal itself, and never exempting
// nested functions or trailing declarations on the same line.
function resolveHexFallbackSpans(content: string, fileName: string): { start: number; end: number }[] {
  const kind = fileName.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS;
  const source = ts.createSourceFile(fileName, content, ts.ScriptTarget.Latest, true, kind);
  const spans: { start: number; end: number }[] = [];
  const collectReturns = (node: ts.Node) => {
    if (ts.isFunctionLike(node)) return;
    if (
      ts.isReturnStatement(node) &&
      node.expression &&
      ts.isStringLiteral(node.expression) &&
      node.expression.text === "#000000"
    ) {
      spans.push({ start: node.expression.getStart(source), end: node.expression.getEnd() });
    }
    ts.forEachChild(node, collectReturns);
  };
  const visit = (node: ts.Node) => {
    if (ts.isFunctionDeclaration(node) && node.name?.text === "resolveHex" && node.body) {
      ts.forEachChild(node.body, collectReturns);
    }
    ts.forEachChild(node, visit);
  };
  visit(source);
  return spans;
}

function findUnscopedHex(root: string): string[] {
  const violations: string[] = [];
  for (const rel of listSourceFiles(root)) {
    if (isExcludedPath(rel)) continue;
    const content = readFileSync(`${root}/${rel}`, "utf-8");
    const exemptSpans = rel === "features/files/monacoTheme.ts" ? resolveHexFallbackSpans(content, rel) : [];
    let lineStart = 0;
    const lines = content.split("\n");
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const lineNo = i + 1;
      if (!isExcludedLine(rel, line)) {
        for (const match of line.matchAll(HEX_RE)) {
          const matchStart = lineStart + (match.index ?? 0);
          const matchEnd = matchStart + match[0].length;
          const exempt = exemptSpans.some((span) => matchStart >= span.start && matchEnd <= span.end);
          if (!exempt) {
            violations.push(`${rel}:${lineNo}`);
            break;
          }
        }
      }
      lineStart += line.length + 1;
    }
  }
  return violations;
}

describe("no unscoped raw hex in src/", () => {
  it("the live tree has zero unscoped hex literals today", () => {
    expect(findUnscopedHex(SRC_ROOT)).toEqual([]);
  });

  it("a DS token file (colors.css) is excluded by path, not by accident", () => {
    expect(isExcludedPath("styles/ds/colors.css")).toBe(true);
  });

  it("globals.css's --body-ink line is excluded; an unrelated hex line in the same file is not", () => {
    expect(isExcludedLine("app/globals.css", "  --body-ink: #c9bcaf;")).toBe(true);
    expect(isExcludedLine("app/globals.css", "  --something-else: #123456;")).toBe(false);
  });

  it("resolveHexFallbackSpans captures only the exact \"#000000\" return literal inside resolveHex()", () => {
    const src = [
      "function resolveHex(varName: string): string {",
      '  const x = "#abcdef";',
      '  return "#000000";',
      "}",
      'function other(): string { return "#000000"; }',
    ].join("\n");
    const spans = resolveHexFallbackSpans(src, "features/files/monacoTheme.ts");
    expect(spans).toHaveLength(1);
    expect(src.slice(spans[0].start, spans[0].end)).toBe('"#000000"');
  });

  it("a *.test.ts(x) fixture file is excluded by path", () => {
    expect(isExcludedPath("lib/boardView.test.ts")).toBe(true);
    expect(isExcludedPath("components/kanban/ListView.test.tsx")).toBe(true);
  });

  it("findUnscopedHex reports an ordinary source file with a raw hex literal (proves the check can fail — cold review F2)", () => {
    const dir = mkdtempSync(join(tmpdir(), "hex-scope-fixture-"));
    try {
      writeFileSync(join(dir, "Widget.tsx"), 'const bg = "#ABCDEF";\n');
      expect(findUnscopedHex(dir)).toEqual(["Widget.tsx:1"]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("findUnscopedHex exempts only the resolveHex() return literal in a monacoTheme-shaped fixture, even with braces inside strings and a later arrow return (cold review F3)", () => {
    const dir = mkdtempSync(join(tmpdir(), "hex-scope-fixture-"));
    try {
      mkdirSync(join(dir, "features", "files"), { recursive: true });
      writeFileSync(
        join(dir, "features", "files", "monacoTheme.ts"),
        [
          "function resolveHex(varName: string): string {",
          '  const x = "{";',
          '  if (typeof document === "undefined") return "#000000";',
          "  return String(varName);",
          "}",
          'const leak = () => { return "#000000"; };',
          "",
          "function otherFn(): string {",
          '  return "#000000";',
          "}",
        ].join("\n"),
      );
      expect(findUnscopedHex(dir)).toEqual(["features/files/monacoTheme.ts:6", "features/files/monacoTheme.ts:9"]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("findUnscopedHex reports a trailing hex leak on the same line after resolveHex() closes (cold review F5)", () => {
    const dir = mkdtempSync(join(tmpdir(), "hex-scope-fixture-"));
    try {
      mkdirSync(join(dir, "features", "files"), { recursive: true });
      writeFileSync(
        join(dir, "features", "files", "monacoTheme.ts"),
        'function resolveHex(varName: string): string { return "#000000"; } const leak = "#123456";\n',
      );
      expect(findUnscopedHex(dir)).toEqual(["features/files/monacoTheme.ts:1"]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
