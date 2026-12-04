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

// A bare call, never apiFetch(/refetch(/prefetch(/useMutation( — the identifier
// must not be preceded by another identifier character.
const RAW_FETCH_RE = /(?<![A-Za-z0-9_$])fetch(?:Impl)?\s*\(/;
const RAW_API_LITERAL_RE = /["'`]\/api\//;
const SINK_RE = /\b(rawSrc|downloadHref|src\s*=|href\s*=|window\.location|location\.(href|assign|replace)|window\.open|EventSource|sendBeacon)\b/;
const MEDIA_PATH_RE = /\/api\/files\/(raw|download)/;

export function findRawNetworkCalls(root: string): string[] {
  const violations: string[] = [];
  for (const rel of listSourceFiles(root)) {
    const content = readFileSync(`${root}/${rel}`, "utf-8");
    content.split("\n").forEach((line, i) => {
      const trimmed = line.trim();
      if (trimmed.startsWith("//") || trimmed.startsWith("*") || trimmed.startsWith("/*")) return;
      const at = `${rel}:${i + 1}`;
      if (RAW_FETCH_RE.test(line)) violations.push(at);
      else if (RAW_API_LITERAL_RE.test(line) && !line.includes("apiUrl(")) {
        if (SINK_RE.test(line) || MEDIA_PATH_RE.test(line)) violations.push(at);
      }
    });
  }
  return violations;
}

describe("no raw fetch or unwrapped /api/ DOM URL outside src/api", () => {
  it("the live tree routes every HTTP call and media URL through src/api/client.ts", () => {
    expect(findRawNetworkCalls(SRC_ROOT)).toEqual([]);
  });

  it("the scanner catches indirect fetch(url), injected fetchImpl(...) and a raw rawSrc literal", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-raw-fetch-fixture-"));
    try {
      mkdirSync(join(dir, "lib"), { recursive: true });
      writeFileSync(join(dir, "lib", "a.ts"), "const url = \"/api/x\";\nfetch(url);\n");
      writeFileSync(join(dir, "lib", "b.ts"), "function f(fetchImpl: typeof fetch) { return fetchImpl(\"/api/x\"); }\n");
      writeFileSync(join(dir, "lib", "c.tsx"), "const rawSrc = `/api/files/raw?x=1`;\n");
      writeFileSync(join(dir, "lib", "clean.ts"), "import { apiFetch } from \"@/api/client\";\napiFetch(\"/api/x\");\n");
      expect(findRawNetworkCalls(dir)).toEqual(["lib/a.ts:2", "lib/b.ts:1", "lib/c.tsx:1"]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("permits relative /api paths passed to client wrappers and apiUrl-wrapped media URLs", () => {
    const dir = mkdtempSync(join(tmpdir(), "no-raw-fetch-fixture-"));
    try {
      mkdirSync(join(dir, "lib"), { recursive: true });
      writeFileSync(join(dir, "lib", "ok.ts"), [
        "import { apiGetJson, apiUrl } from \"@/api/client\";",
        "apiGetJson(\"/api/settings\");",
        "const rawSrc = apiUrl(`/api/files/raw?x=1`);",
      ].join("\n"));
      expect(findRawNetworkCalls(dir)).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
