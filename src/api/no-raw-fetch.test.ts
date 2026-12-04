import { describe, expect, it } from "vitest";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SRC_ROOT = fileURLToPath(new URL("..", import.meta.url));

const SCANNED_DIRS = ["app", "components", "lib", "spa"];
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

// A bare call, never apiFetch(/refetch(/prefetch(/useMutation( — the identifier
// must not be preceded by another identifier character.
const RAW_FETCH_RE = /(?<![A-Za-z0-9_$])fetch(?:Impl)?\s*\(/g;
// Quoted JSX/HTML attributes: src="/api/..." or href='/api/...'
const QUOTED_ATTR_RE = /(?<![A-Za-z0-9_$])(?:src|href)\s*=\s*["']\/api\//g;
// JSX expression attributes: src={`/api/...`} or href={"/api/..."} (not wrapped in apiUrl)
const JSX_EXPR_ATTR_RE = /(?<![A-Za-z0-9_$])(?:src|href)\s*=\s*\{\s*(?!apiUrl\s*\()["'`]\/api\//g;
// Variable assignments to rawSrc / downloadHref (single or multiline, not wrapped in apiUrl)
const VAR_SINK_RE = /\b(?:rawSrc|downloadHref)\s*=\s*(?!apiUrl\s*\()["'`]\/api\//g;
// Navigation / browser API sinks (single or multiline, not wrapped in apiUrl)
const NAV_ASSIGN_RE = /\b(?:window\.)?location(?:\.href)?\s*=\s*(?!apiUrl\s*\()["'`]\/api\//g;
const NAV_CALL_RE = /\b(?:(?:window\.)?location\.(?:assign|replace)|window\.open|new\s+EventSource|(?:navigator\.)?sendBeacon)\s*\(\s*(?!apiUrl\s*\()["'`]\/api\//g;
// Direct media/download URL literals anywhere outside apiUrl(...)
const MEDIA_LITERAL_RE = /["'`]\/api\/files\/(?:raw|download)/g;

const FULL_SOURCE_PATTERNS = [
  RAW_FETCH_RE,
  QUOTED_ATTR_RE,
  JSX_EXPR_ATTR_RE,
  VAR_SINK_RE,
  NAV_ASSIGN_RE,
  NAV_CALL_RE,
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

  it("catches indirect fetch(url), injected fetchImpl(...), JSX attributes, var sinks and multiline navigation calls (F6)", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-raw-fetch-fixture-"));
    try {
      mkdirSync(join(dir, "lib"), { recursive: true });
      writeFileSync(join(dir, "lib", "a-fetch.ts"), "const url = \"/api/x\";\nfetch(url);\n");
      writeFileSync(join(dir, "lib", "b-fetchImpl.ts"), "function f(fetchImpl: typeof fetch) {\n  return fetchImpl(\n    \"/api/x\"\n  );\n}\n");
      writeFileSync(join(dir, "lib", "c-vars.tsx"), "const rawSrc = `/api/files/raw?x=1`;\nconst downloadHref =\n  \"/api/export\";\n");
      writeFileSync(join(dir, "lib", "d-jsx-quoted.tsx"), "export const x = <img src=\"/api/files/raw?x=1\" />;\nexport const y = <a href=\"/api/export\">dl</a>;\n");
      writeFileSync(join(dir, "lib", "e-jsx-expr.tsx"), "export const x = <img src={`/api/files/raw?x=1`} />;\nexport const y = <a href={\n  \"/api/export\"\n}>dl</a>;\n");
      writeFileSync(join(dir, "lib", "f-nav-multiline.ts"), "window.location.href =\n  \"/api/files/download?x=1\";\nwindow.open(\n  \"/api/export\"\n);\n");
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
        "lib/f-nav-multiline.ts:1",
        "lib/f-nav-multiline.ts:2",
        "lib/f-nav-multiline.ts:3",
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
        "export const img = <img src={apiUrl(`/api/files/raw?x=1`)} />;",
        "// fetch(\"/api/commented-out\")",
      ].join("\n"));
      expect(findRawNetworkCalls(dir)).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
