import { describe, expect, it } from "vitest";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const SRC_ROOT = fileURLToPath(new URL(".", import.meta.url));

const HEX_RE = /#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{4}|[0-9a-fA-F]{3})(?![0-9a-fA-F])/;

// Paths this rule does not govern:
// - styles/ds/**: the token DEFINITIONS themselves, not a consumer of them.
// - *.test.ts / *.test.tsx: fixture data mimicking an EXTERNAL system's own color field
//   (Linear issue/label colors) -- never DS-token-governed UI. This is this plan's OWN 4th
//   exclusion, beyond the spec's literal 3-item list (see Global Constraints) -- flagged for
//   the owner, not silently invented.
function isExcludedPath(relPath: string): boolean {
  return relPath.startsWith("styles/ds/") || /\.test\.tsx?$/.test(relPath);
}

// Two documented single-line exceptions (AGENTS.md): --body-ink's two theme values, and
// monacoTheme's resolveHex() "#000000" fallback -- the one sanctioned Monaco chrome
// color-conversion path. `inResolveHex` is derived from the TypeScript AST span of the
// resolveHex function declaration, so it can never bleed past that function's own body.
function isExcludedLine(relPath: string, line: string, inResolveHex = false): boolean {
  if (relPath === "app/globals.css" && line.includes("--body-ink:")) return true;
  if (
    relPath === "features/files/monacoTheme.ts" &&
    inResolveHex &&
    /return "#000000"/.test(line)
  ) {
    return true;
  }
  return false;
}

function listSourceFiles(root: string): string[] {
  return (readdirSync(root, { recursive: true }) as string[])
    .filter((p) => /\.(ts|tsx|css)$/.test(p))
    .filter((p) => statSync(`${root}/${p}`).isFile());
}

// Exact [startLine, endLine] (1-based, inclusive) of every `function resolveHex(...) { ... }`
// body, parsed by the real TypeScript AST — immune to braces inside strings/comments and
// never bleeding into a following arrow function or declaration.
function resolveHexLineSpans(content: string, fileName: string): { start: number; end: number }[] {
  const kind = fileName.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS;
  const source = ts.createSourceFile(fileName, content, ts.ScriptTarget.Latest, true, kind);
  const spans: { start: number; end: number }[] = [];
  const visit = (node: ts.Node) => {
    if (ts.isFunctionDeclaration(node) && node.name?.text === "resolveHex" && node.body) {
      const start = source.getLineAndCharacterOfPosition(node.body.getStart(source)).line + 1;
      const end = source.getLineAndCharacterOfPosition(node.body.getEnd()).line + 1;
      spans.push({ start, end });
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
    const resolveSpans = rel === "features/files/monacoTheme.ts" ? resolveHexLineSpans(content, rel) : [];
    content.split("\n").forEach((line, i) => {
      const lineNo = i + 1;
      const inResolveHex = resolveSpans.some((span) => lineNo >= span.start && lineNo <= span.end);
      if (isExcludedLine(rel, line, inResolveHex)) return;
      if (HEX_RE.test(line)) violations.push(`${rel}:${lineNo}`);
    });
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

  it("monacoTheme's resolveHex() fallback is excluded only inside resolveHex() itself; the identical line text under another function is not", () => {
    expect(isExcludedLine("features/files/monacoTheme.ts", '  return "#000000";', true)).toBe(true);
    expect(isExcludedLine("features/files/monacoTheme.ts", '  return "#000000";', false)).toBe(false);
    expect(isExcludedLine("features/files/monacoTheme.ts", '  const x = "#abcdef";', true)).toBe(false);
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

  it("findUnscopedHex exempts only the resolveHex() body in a monacoTheme-shaped fixture, even with braces inside strings and a later arrow return (cold review F3)", () => {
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
});
