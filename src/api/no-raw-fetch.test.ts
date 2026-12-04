import { describe, expect, it } from "vitest";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SRC_ROOT = fileURLToPath(new URL("..", import.meta.url));

const SCANNED_DIRS = ["app", "components", "lib", "spa", "features"];
const EXCLUDED_DIRS = ["app/api"];

function isExcludedPath(relPath: string): boolean {
  return /\.test\.tsx?$/.test(relPath) || EXCLUDED_DIRS.some((dir) => relPath.startsWith(`${dir}/`));
}

function listSourceFiles(root: string): string[] {
  return (readdirSync(root, { recursive: true }) as string[])
    .filter((p) => /\.(ts|tsx)$/.test(p))
    .filter((p) => !isExcludedPath(p))
    .filter((p) => SCANNED_DIRS.some((dir) => p.startsWith(`${dir}/`)))
    .filter((p) => statSync(`${root}/${p}`).isFile());
}

// Strips // and /* */ comments while preserving string/template literals and newlines
// so line numbers computed from character offsets stay exact.
function stripCommentsPreserveLines(source: string): string {
  return source.replace(
    /("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(\/\/[^\n]*|\/\*[\s\S]*?\*\/)/g,
    (match, literal, comment) => (literal ? literal : comment.replace(/[^\n]/g, " ")),
  );
}

function lineAt(source: string, index: number): number {
  return source.slice(0, index).split("\n").length;
}

// Finds the matching closing `}` or `)` for the delimiter at `openIndex`,
// skipping string literals and template literals (including nested `${...}`).
function findBalancedEnd(source: string, openIndex: number, openChar: "{" | "(", closeChar: "}" | ")"): number {
  let targetDepth = 0;
  let braceDepth = 0;
  const templateBraceDepths: number[] = [];

  const scanTemplateTail = (start: number): number => {
    let j = start;
    while (j < source.length) {
      if (source[j] === "\\") { j += 2; continue; }
      if (source[j] === "`") return j + 1;
      if (source[j] === "$" && source[j + 1] === "{") {
        templateBraceDepths.push(braceDepth);
        braceDepth += 1;
        if (openChar === "{") targetDepth += 1;
        return j + 2;
      }
      j += 1;
    }
    return j;
  };

  let i = openIndex;
  while (i < source.length) {
    const ch = source[i];
    if (ch === "\"" || ch === "'") {
      i += 1;
      while (i < source.length) {
        if (source[i] === "\\") { i += 2; continue; }
        if (source[i] === ch) { i += 1; break; }
        i += 1;
      }
      continue;
    }
    if (ch === "`") {
      i = scanTemplateTail(i + 1);
      continue;
    }
    if (ch === "{") {
      braceDepth += 1;
      if (openChar === "{") targetDepth += 1;
      i += 1;
      continue;
    }
    if (ch === "}") {
      braceDepth -= 1;
      if (openChar === "{") {
        targetDepth -= 1;
        if (targetDepth === 0) return i;
      }
      if (templateBraceDepths.length > 0 && braceDepth === templateBraceDepths[templateBraceDepths.length - 1]) {
        templateBraceDepths.pop();
        i = scanTemplateTail(i + 1);
        continue;
      }
      i += 1;
      continue;
    }
    if (ch === openChar) targetDepth += 1;
    else if (ch === closeChar) {
      targetDepth -= 1;
      if (targetDepth === 0) return i;
    }
    i += 1;
  }
  return source.length - 1;
}

// Returns true if `expr` contains any string or template literal starting with
// `/api/` that is NOT wrapped inside an `apiUrl(...)` call within `expr`.
function hasUnwrappedApiLiteral(expr: string): boolean {
  const apiUrlRanges: Array<[number, number]> = [];
  for (const match of expr.matchAll(/(?<![A-Za-z0-9_$])apiUrl\s*\(/g)) {
    const openIdx = match.index + match[0].length - 1;
    const closeIdx = findBalancedEnd(expr, openIdx, "(", ")");
    apiUrlRanges.push([openIdx, closeIdx]);
  }
  const insideApiUrl = (idx: number) => apiUrlRanges.some(([start, end]) => idx > start && idx < end);

  const templateBraceDepths: number[] = [];
  let braceDepth = 0;

  const scanTemplateTail = (start: number): number => {
    let j = start;
    while (j < expr.length) {
      if (expr[j] === "\\") { j += 2; continue; }
      if (expr[j] === "`") return j + 1;
      if (expr[j] === "$" && expr[j + 1] === "{") {
        templateBraceDepths.push(braceDepth);
        braceDepth += 1;
        return j + 2;
      }
      j += 1;
    }
    return j;
  };

  let i = 0;
  while (i < expr.length) {
    const ch = expr[i];
    if (ch === "\"" || ch === "'") {
      if (expr.slice(i + 1, i + 6) === "/api/" && !insideApiUrl(i)) return true;
      i += 1;
      while (i < expr.length) {
        if (expr[i] === "\\") { i += 2; continue; }
        if (expr[i] === ch) { i += 1; break; }
        i += 1;
      }
      continue;
    }
    if (ch === "`") {
      if (expr.slice(i + 1, i + 6) === "/api/" && !insideApiUrl(i)) return true;
      i = scanTemplateTail(i + 1);
      continue;
    }
    if (ch === "{") {
      braceDepth += 1;
      i += 1;
      continue;
    }
    if (ch === "}") {
      braceDepth -= 1;
      if (templateBraceDepths.length > 0 && braceDepth === templateBraceDepths[templateBraceDepths.length - 1]) {
        templateBraceDepths.pop();
        i = scanTemplateTail(i + 1);
        continue;
      }
      i += 1;
      continue;
    }
    i += 1;
  }
  return false;
}

// Scans an assignment RHS expression from `rhsStart` (right after `=`) up to
// its statement terminator (`;`, `,`, unmatched closing delimiter, or ASI newline
// at depth 0), skipping strings and template literals (including `${...}`).
function findAssignmentEnd(source: string, rhsStart: number): number {
  let parenDepth = 0;
  let bracketDepth = 0;
  let braceDepth = 0;
  const templateBraceDepths: number[] = [];

  const scanTemplateTail = (start: number): number => {
    let j = start;
    while (j < source.length) {
      if (source[j] === "\\") { j += 2; continue; }
      if (source[j] === "`") return j + 1;
      if (source[j] === "$" && source[j + 1] === "{") {
        templateBraceDepths.push(braceDepth);
        braceDepth += 1;
        return j + 2;
      }
      j += 1;
    }
    return j;
  };

  let i = rhsStart;
  while (i < source.length) {
    const ch = source[i];
    if (ch === "\"" || ch === "'") {
      i += 1;
      while (i < source.length) {
        if (source[i] === "\\") { i += 2; continue; }
        if (source[i] === ch) { i += 1; break; }
        i += 1;
      }
      continue;
    }
    if (ch === "`") {
      i = scanTemplateTail(i + 1);
      continue;
    }
    if (ch === "(") { parenDepth += 1; i += 1; continue; }
    if (ch === ")") {
      if (parenDepth === 0) return i;
      parenDepth -= 1;
      i += 1;
      continue;
    }
    if (ch === "[") { bracketDepth += 1; i += 1; continue; }
    if (ch === "]") {
      if (bracketDepth === 0) return i;
      bracketDepth -= 1;
      i += 1;
      continue;
    }
    if (ch === "{") { braceDepth += 1; i += 1; continue; }
    if (ch === "}") {
      if (braceDepth === 0) return i;
      braceDepth -= 1;
      if (templateBraceDepths.length > 0 && braceDepth === templateBraceDepths[templateBraceDepths.length - 1]) {
        templateBraceDepths.pop();
        i = scanTemplateTail(i + 1);
        continue;
      }
      i += 1;
      continue;
    }
    if (parenDepth === 0 && bracketDepth === 0 && braceDepth === 0) {
      if (ch === ";" || ch === ",") return i;
      if (ch === "\n") {
        const before = source.slice(rhsStart, i).trimEnd();
        if (before.length > 0) {
          const after = source.slice(i + 1).trimStart();
          const continuesBefore = /(?:&&|\|\||\?\?|\?\.|[?:+.,=])$/.test(before);
          const continuesAfter = /^(?:&&|\|\||\?\?|\?\.|[?:+.])/.test(after);
          if (!continuesBefore && !continuesAfter) return i;
        }
      }
    }
    i += 1;
  }
  return source.length;
}

// A bare call, never apiFetch(/refetch(/prefetch(/useMutation( — the identifier
// must not be preceded by another identifier character.
const RAW_FETCH_RE = /(?<![A-Za-z0-9_$])fetch(?:Impl)?\s*\(/g;
// Quoted JSX/HTML attributes: src="/api/..." or href='/api/...'
const QUOTED_ATTR_RE = /(?<![A-Za-z0-9_$])(?:src|href)\s*=\s*["']\/api\//g;
// JSX expression attributes: inspect full balanced `{ ... }` for any unwrapped /api/ literal
const JSX_EXPR_ATTR_OPEN_RE = /(?<![A-Za-z0-9_$])(?:src|href)\s*=\s*\{/g;
// Variable assignments to rawSrc / downloadHref: inspect full RHS expression
const VAR_SINK_ASSIGN_RE = /\b(?:rawSrc|downloadHref)\s*=(?![=>])/g;
// Navigation / browser API sinks: inspect full RHS expression or argument list
const NAV_ASSIGN_START_RE = /\b(?:window\.)?location(?:\.href)?\s*=(?![=>])/g;
const NAV_CALL_OPEN_RE = /\b(?:(?:window\.)?location\.(?:assign|replace)|window\.open|new\s+EventSource|(?:navigator\.)?sendBeacon)\s*\(/g;
// Direct media/download URL literals anywhere outside apiUrl(...)
const MEDIA_LITERAL_RE = /["'`]\/api\/files\/(?:raw|download)/g;

const FULL_SOURCE_PATTERNS = [
  RAW_FETCH_RE,
  QUOTED_ATTR_RE,
];

const ASSIGNMENT_START_PATTERNS = [
  VAR_SINK_ASSIGN_RE,
  NAV_ASSIGN_START_RE,
];

export function findRawNetworkCalls(root: string): string[] {
  const violations: string[] = [];
  for (const rel of listSourceFiles(root)) {
    const raw = readFileSync(`${root}/${rel}`, "utf-8");
    const cleaned = stripCommentsPreserveLines(raw);
    const lines = new Set<number>();

    for (const pattern of FULL_SOURCE_PATTERNS) {
      for (const match of cleaned.matchAll(pattern)) {
        lines.add(lineAt(cleaned, match.index));
      }
    }
    for (const pattern of ASSIGNMENT_START_PATTERNS) {
      for (const match of cleaned.matchAll(pattern)) {
        const rhsStart = match.index + match[0].length;
        const rhsEnd = findAssignmentEnd(cleaned, rhsStart);
        if (hasUnwrappedApiLiteral(cleaned.slice(rhsStart, rhsEnd))) {
          lines.add(lineAt(cleaned, match.index));
        }
      }
    }
    for (const match of cleaned.matchAll(JSX_EXPR_ATTR_OPEN_RE)) {
      const openIdx = match.index + match[0].length - 1;
      const closeIdx = findBalancedEnd(cleaned, openIdx, "{", "}");
      if (hasUnwrappedApiLiteral(cleaned.slice(openIdx + 1, closeIdx))) {
        lines.add(lineAt(cleaned, match.index));
      }
    }
    for (const match of cleaned.matchAll(NAV_CALL_OPEN_RE)) {
      const openIdx = match.index + match[0].length - 1;
      const closeIdx = findBalancedEnd(cleaned, openIdx, "(", ")");
      if (hasUnwrappedApiLiteral(cleaned.slice(openIdx + 1, closeIdx))) {
        lines.add(lineAt(cleaned, match.index));
      }
    }
    for (const match of cleaned.matchAll(MEDIA_LITERAL_RE)) {
      const before = cleaned.slice(Math.max(0, match.index - 40), match.index);
      if (!/apiUrl\s*\(\s*$/.test(before)) {
        lines.add(lineAt(cleaned, match.index));
      }
    }

    for (const line of [...lines].sort((a, b) => a - b)) {
      violations.push(`${rel}:${line}`);
    }
  }
  return violations.sort();
}

describe("no raw fetch or unwrapped /api/ DOM URL outside src/api", () => {
  it("the live tree routes every HTTP call and media URL through src/api/client.ts", () => {
    expect(findRawNetworkCalls(SRC_ROOT)).toEqual([]);
  });

  it("catches indirect fetch(url), injected fetchImpl(...), JSX attributes (including ternaries), var sinks and multiline/parenthesized navigation calls (F6/F3)", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-raw-fetch-fixture-"));
    try {
      mkdirSync(join(dir, "lib"), { recursive: true });
      writeFileSync(join(dir, "lib", "a-fetch.ts"), "const url = \"/api/x\";\nfetch(url);\n");
      writeFileSync(join(dir, "lib", "b-fetchImpl.ts"), "function f(fetchImpl: typeof fetch) {\n  return fetchImpl(\n    \"/api/x\"\n  );\n}\n");
      writeFileSync(join(dir, "lib", "c-vars.tsx"), "const rawSrc = `/api/files/raw?x=1`;\nconst downloadHref =\n  \"/api/export\";\n");
      writeFileSync(join(dir, "lib", "d-jsx-quoted.tsx"), "export const x = <img src=\"/api/files/raw?x=1\" />;\nexport const y = <a href=\"/api/export\">dl</a>;\n");
      writeFileSync(
        join(dir, "lib", "e-jsx-expr.tsx"),
        "export const x = <img src={`/api/files/raw?x=1`} />;\nexport const y = <a href={\n  \"/api/export\"\n}>dl</a>;\nexport const z = <a href={enabled ? \"/api/export\" : undefined}>dl</a>;\n",
      );
      writeFileSync(
        join(dir, "lib", "f-nav-multiline.ts"),
        "window.location.href =\n  \"/api/files/download?x=1\";\nwindow.open(\n  \"/api/export\"\n);\nwindow.open((\"/api/export\"));\n",
      );
      writeFileSync(
        join(dir, "lib", "g-conditional-assign.ts"),
        [
          "window.location.href = enabled ? \"/api/export\" : \"/\";",
          "const rawSrc = ok ? \"/api/files/raw?a=1\" : \"\";",
          "const downloadHref = ok ? \"/api/export\" : \"\";",
        ].join("\n") + "\n",
      );
      writeFileSync(join(dir, "lib", "clean.ts"), "import { apiFetch } from \"@/api/client\";\napiFetch(\"/api/x\");\n");
      expect(findRawNetworkCalls(dir)).toEqual([
        "lib/a-fetch.ts:2",
        "lib/b-fetchImpl.ts:2",
        "lib/c-vars.tsx:1",
        "lib/c-vars.tsx:2",
        "lib/d-jsx-quoted.tsx:1",
        "lib/d-jsx-quoted.tsx:2",
        "lib/e-jsx-expr.tsx:1",
        "lib/e-jsx-expr.tsx:2",
        "lib/e-jsx-expr.tsx:5",
        "lib/f-nav-multiline.ts:1",
        "lib/f-nav-multiline.ts:2",
        "lib/f-nav-multiline.ts:3",
        "lib/f-nav-multiline.ts:6",
        "lib/g-conditional-assign.ts:1",
        "lib/g-conditional-assign.ts:2",
        "lib/g-conditional-assign.ts:3",
      ]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("permits relative /api paths passed to client wrappers and apiUrl-wrapped media/JSX/navigation URLs", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-raw-fetch-fixture-"));
    try {
      mkdirSync(join(dir, "lib"), { recursive: true });
      writeFileSync(join(dir, "lib", "ok.tsx"), [
        "import { apiGetJson, apiUrl } from \"@/api/client\";",
        "apiGetJson(\"/api/settings\");",
        "const rawSrc = apiUrl(`/api/files/raw?x=1`);",
        "const downloadHref = apiUrl(\"/api/files/download?x=1\");",
        "window.location.href = apiUrl(\"/api/files/download?x=1\");",
        "window.location.href = enabled ? apiUrl(\"/api/export\") : \"/\";",
        "{ const rawSrc = ok ? apiUrl(\"/api/files/raw?a=1\") : \"\"; }",
        "{ const rawSrc = apiUrl(\"/api/files/raw?x=1\")\napiGetJson(\"/api/settings\") }",
        "window.open((apiUrl(\"/api/export\")));",
        "export const img = <img src={apiUrl(`/api/files/raw?x=1`)} />;",
        "export const link = <a href={enabled ? apiUrl(\"/api/export\") : undefined}>dl</a>;",
        "// fetch(\"/api/commented-out\")",
      ].join("\n"));
      expect(findRawNetworkCalls(dir)).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
