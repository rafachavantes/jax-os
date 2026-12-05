import { describe, expect, it } from "vitest";
import {
  lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, statSync,
  symlinkSync, writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));

const DOC_FILES = [
  "README.md",
  "INSTALL.md",
  "docs/ARCHITECTURE.md",
  "CONTRIBUTING.md",
  "SECURITY.md",
  "CODE_OF_CONDUCT.md",
  "LICENSE",
];
const ENV_KEY_RE = /^([A-Z][A-Z0-9_]*)=/gm;
const ENV_BLOCK_RE = /<!-- env-keys:start -->([\s\S]*?)<!-- env-keys:end -->/;
const REF_ANGLE_RE = /^\s*\[[^\]]+\]:\s*<([^>]+)>/;
const REF_BARE_RE = /^\s*\[[^\]]+\]:\s*(\S+)/;
const SCHEME_RE = /^[a-z]+:\/\//;

type Doc = { rel: string; text: string };

function errorCode(error: unknown): string {
  if (typeof error === "object" && error !== null && "code" in error) {
    return String((error as { code: unknown }).code);
  }
  return error instanceof Error && error.message ? error.message : "unknown";
}

function pathExists(path: string): boolean {
  try {
    lstatSync(path);
    return true;
  } catch {
    return false;
  }
}

function tryRealpath(path: string): { ok: true; real: string } | { ok: false; code: string } {
  try {
    return { ok: true, real: realpathSync.native(path) };
  } catch (error) {
    return { ok: false, code: errorCode(error) };
  }
}

function isContained(baseReal: string, targetReal: string, strict: boolean): boolean {
  const rel = relative(baseReal, targetReal);
  if (isAbsolute(rel)) return false;
  if (rel === ".." || rel.startsWith(`..${sep}`)) return false;
  if (strict && rel === "") return false;
  return true;
}

function validateInputDir(root: string, realRoot: string, relDir: string, failures: string[]): string | null {
  const absDir = join(root, relDir);
  if (!pathExists(absDir)) return null;
  const prefixProblem = checkRawPrefixes(root, relDir, realRoot);
  if (prefixProblem !== null) {
    failures.push(`${relDir}: unsafe input directory (${prefixProblem})`);
    return null;
  }
  const resolved = tryRealpath(absDir);
  if (!resolved.ok) {
    failures.push(`${relDir}: unsafe input directory (${resolved.code})`);
    return null;
  }
  if (!statSync(resolved.real).isDirectory() || !isContained(realRoot, resolved.real, true)) {
    failures.push(`${relDir}: unsafe input directory`);
    return null;
  }
  return resolved.real;
}

function expandDocs(root: string, realRoot: string, failures: string[]): string[] {
  const paths = [...DOC_FILES];
  for (const dir of ["workflow/contracts", "workflow/templates"]) {
    const dirReal = validateInputDir(root, realRoot, dir, failures);
    if (dirReal === null) continue;
    for (const entry of readdirSync(dirReal)) {
      if (entry.endsWith(".md")) paths.push(`${dir}/${entry}`);
    }
  }
  const skillsReal = validateInputDir(root, realRoot, "workflow/skills", failures);
  if (skillsReal !== null) {
    for (const entry of readdirSync(skillsReal)) {
      const skillDirRel = `workflow/skills/${entry}`;
      const skillDirAbs = join(root, skillDirRel);
      let entryStat;
      try {
        entryStat = lstatSync(skillDirAbs);
      } catch (error) {
        failures.push(`${skillDirRel}: unsafe input directory (${errorCode(error)})`);
        continue;
      }
      if (entryStat.isSymbolicLink()) {
        const resolved = tryRealpath(skillDirAbs);
        if (!resolved.ok || !isContained(realRoot, resolved.real, true)) {
          failures.push(`${skillDirRel}: unsafe input directory`);
          continue;
        }
      }
      const rel = `${skillDirRel}/SKILL.md`;
      if (pathExists(join(root, rel))) paths.push(rel);
    }
  }
  return paths;
}

// Pre-read guard: resolve, prove it is a regular file, and prove it is contained in the
// repository BEFORE reading a single byte (Spec §2.4).
export function readSafeDocFile(root: string, realRoot: string, relOrAbsPath: string): string {
  const candidate = isAbsolute(relOrAbsPath) ? relOrAbsPath : join(root, relOrAbsPath);
  const resolved = realpathSync.native(candidate);
  if (!statSync(resolved).isFile()) throw new Error("not a regular file");
  if (!isContained(realRoot, resolved, true)) throw new Error("outside the repository");
  return readFileSync(resolved, "utf8");
}

function readDocuments(root: string): { docs: Doc[]; failures: string[] } {
  const realRoot = realpathSync.native(root);
  const docs: Doc[] = [];
  const failures: string[] = [];
  for (const rel of expandDocs(root, realRoot, failures)) {
    const abs = join(root, rel);
    if (!pathExists(abs)) continue;
    try {
      docs.push({ rel, text: readSafeDocFile(root, realRoot, rel) });
    } catch (error) {
      failures.push(`${rel}: unsafe input document (${errorCode(error)})`);
    }
  }
  return { docs, failures };
}

export function checkNoPrivatePaths(root: string): string[] {
  const { docs, failures } = readDocuments(root);
  for (const { rel, text } of docs) {
    text.split("\n").forEach((line, index) => {
      if (line.includes("/home/rafa")) failures.push(`${rel}:${index + 1}: contains '/home/rafa'`);
      if (rel === "README.md" && line.includes(".local/")) failures.push(`README.md:${index + 1}: contains '.local/'`);
    });
  }
  return failures;
}

export function checkReadmeNoAgentDocs(root: string): string[] {
  const realRoot = realpathSync.native(root);
  const readme = join(root, "README.md");
  if (!pathExists(readme)) return ["README.md: missing"];
  let text: string;
  try {
    text = readSafeDocFile(root, realRoot, "README.md");
  } catch (error) {
    return [`README.md: unsafe input document (${errorCode(error)})`];
  }
  const failures: string[] = [];
  text.split("\n").forEach((line, index) => {
    for (const needle of ["AGENTS.md", "CLAUDE.md"]) {
      if (line.includes(needle)) failures.push(`README.md:${index + 1}: contains '${needle}'`);
    }
  });
  return failures;
}

export function checkEnvKeys(root: string): string[] {
  const realRoot = realpathSync.native(root);
  if (!pathExists(join(root, "INSTALL.md"))) return ["INSTALL.md: missing"];
  if (!pathExists(join(root, ".env.example"))) return [".env.example: missing"];
  const failures: string[] = [];
  let installText = "";
  let exampleText = "";
  try {
    installText = readSafeDocFile(root, realRoot, "INSTALL.md");
  } catch (error) {
    failures.push(`INSTALL.md: unsafe input document (${errorCode(error)})`);
  }
  try {
    exampleText = readSafeDocFile(root, realRoot, ".env.example");
  } catch (error) {
    failures.push(`.env.example: unsafe input document (${errorCode(error)})`);
  }
  if (failures.length > 0) return failures;
  const match = ENV_BLOCK_RE.exec(installText);
  if (match === null) return ["INSTALL.md: env-keys block markers not found"];
  const installKeys = new Set(match[1].split("\n").map((line) => line.trim()).filter((line) => line !== ""));
  const exampleKeys = new Set([...exampleText.matchAll(ENV_KEY_RE)].map((m) => m[1]));
  for (const key of [...exampleKeys].sort()) {
    if (!installKeys.has(key)) failures.push(`INSTALL.md: env-keys block is missing ${key}`);
  }
  for (const key of [...installKeys].sort()) {
    if (!exampleKeys.has(key)) failures.push(`.env.example: missing ${key} (named in INSTALL.md's env-keys block)`);
  }
  return failures;
}

type LinkTarget = { line: number; target: string };

function findClosingParen(line: string, start: number): number {
  let i = start;
  while (i < line.length && /\s/.test(line[i])) i++;
  if (i < line.length && line[i] === ")") return i;
  if (i < line.length && (line[i] === '"' || line[i] === "'" || line[i] === "(")) {
    const close = line[i] === "(" ? ")" : line[i];
    i++;
    while (i < line.length && line[i] !== close) {
      if (line[i] === "\\") i++;
      i++;
    }
    if (i >= line.length) return -1;
    i++;
    while (i < line.length && /\s/.test(line[i])) i++;
    if (i < line.length && line[i] === ")") return i;
  }
  return -1;
}

function extractInlineTargets(line: string): string[] {
  const targets: string[] = [];
  const openRe = /\[[^\]]*\]\(/g;
  let match: RegExpExecArray | null;
  while ((match = openRe.exec(line)) !== null) {
    let i = match.index + match[0].length;
    while (i < line.length && /\s/.test(line[i])) i++;
    if (i >= line.length) break;
    if (line[i] === "<") {
      let end = i + 1;
      while (end < line.length && line[end] !== ">") {
        if (line[end] === "\\") end++;
        end++;
      }
      if (end >= line.length) continue;
      const closeIdx = findClosingParen(line, end + 1);
      if (closeIdx < 0) continue;
      targets.push(line.slice(i + 1, end).split("#", 1)[0]);
      openRe.lastIndex = closeIdx + 1;
    } else {
      let end = i;
      let parenDepth = 0;
      while (end < line.length) {
        const ch = line[end];
        if (ch === "\\") {
          end += 2;
          continue;
        }
        if (/\s/.test(ch)) break;
        if (ch === "(") parenDepth++;
        else if (ch === ")") {
          if (parenDepth === 0) break;
          parenDepth--;
        }
        end++;
      }
      if (parenDepth !== 0 || end === i) continue;
      const closeIdx = findClosingParen(line, end);
      if (closeIdx < 0) continue;
      targets.push(line.slice(i, end).split("#", 1)[0]);
      openRe.lastIndex = closeIdx + 1;
    }
  }
  return targets;
}

export function extractLinkTargets(text: string): LinkTarget[] {
  const targets: LinkTarget[] = [];
  let fence: { char: string; len: number } | null = null;
  const lines = text.split("\n");
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    const opening = /^\s*(`{3,}|~{3,})/.exec(line);
    if (fence !== null) {
      if (opening !== null && opening[1][0] === fence.char && opening[1].length >= fence.len) fence = null;
      continue;
    }
    if (opening !== null) {
      fence = { char: opening[1][0], len: opening[1].length };
      continue;
    }
    for (const target of extractInlineTargets(line)) {
      targets.push({ line: index + 1, target });
    }
    const angle = REF_ANGLE_RE.exec(line);
    if (angle !== null) {
      targets.push({ line: index + 1, target: angle[1].split("#", 1)[0] });
      continue;
    }
    const bare = REF_BARE_RE.exec(line);
    if (bare !== null) targets.push({ line: index + 1, target: bare[1].split("#", 1)[0] });
  }
  return targets;
}

// Walk every raw prefix (never pre-cleaning `..`) from baseDir: dangling symlinks, escaping
// symlinks and ENOTDIR/non-ENOENT failures reject immediately.
function checkRawPrefixes(baseDir: string, rawTarget: string, realRoot: string): string | null {
  let cursor = baseDir;
  for (const segment of rawTarget.split("/")) {
    if (segment === "") continue;
    cursor = cursor + sep + segment;
    let stat;
    try {
      stat = lstatSync(cursor);
    } catch (error) {
      if (errorCode(error) === "ENOENT") continue;
      return "link traverses an unresolvable path";
    }
    if (stat.isSymbolicLink()) {
      const resolved = tryRealpath(cursor);
      if (!resolved.ok) return "link traverses a dangling symlink";
      if (!isContained(realRoot, resolved.real, false)) return "link exits the repository";
      continue;
    }
    const resolved = tryRealpath(cursor);
    if (!resolved.ok) return "link traverses an unresolvable path";
    if (!isContained(realRoot, resolved.real, false)) return "link exits the repository";
  }
  return null;
}

// Missing-screenshot exemption: only a target strictly inside docs/screenshots, reached without
// escaping the repository or redirecting the screenshots directory, may be absent on disk.
function screenshotExemption(
  root: string,
  realRoot: string,
  docDir: string,
  rawTarget: string,
): string | null {
  const screenshotsDir = resolve(root, "docs", "screenshots");
  const canonicalScreenshotsDir = join(realRoot, "docs", "screenshots");

  let candidateBase: string;
  if (isContained(screenshotsDir, resolve(docDir, rawTarget), true)) {
    candidateBase = docDir;
  } else if (
    docDir !== root
    && rawTarget.startsWith("docs/screenshots/")
    && isContained(screenshotsDir, resolve(root, rawTarget), true)
  ) {
    candidateBase = root;
  } else {
    return "unresolved link";
  }

  let targetScreenshotsReal: string;
  if (pathExists(screenshotsDir)) {
    const realScreenshots = tryRealpath(screenshotsDir);
    if (!realScreenshots.ok) return "docs/screenshots is a dangling symlink";
    if (realScreenshots.real !== canonicalScreenshotsDir) return "docs/screenshots redirects outside the repository";
    targetScreenshotsReal = realScreenshots.real;
  } else {
    const docsDir = join(root, "docs");
    if (pathExists(docsDir)) {
      const realDocs = tryRealpath(docsDir);
      if (!realDocs.ok) return "docs is a dangling symlink";
      if (realDocs.real !== join(realRoot, "docs")) return "docs redirects outside the repository";
    }
    targetScreenshotsReal = canonicalScreenshotsDir;
  }

  const segments = rawTarget.split("/").filter((segment) => segment !== "");
  let rawCursor = candidateBase;
  let deepestReal = realpathSync.native(candidateBase);
  let enteredScreenshots = isContained(targetScreenshotsReal, deepestReal, false);
  let missingAt = -1;
  for (let index = 0; index < segments.length; index++) {
    rawCursor = rawCursor + sep + segments[index];
    let stat;
    try {
      stat = lstatSync(rawCursor);
    } catch (error) {
      if (errorCode(error) !== "ENOENT") return "unresolvable link";
      missingAt = index;
      break;
    }
    const resolved = tryRealpath(rawCursor);
    if (!resolved.ok) return stat.isSymbolicLink() ? "link traverses a dangling symlink" : "unresolvable link";
    if (!isContained(realRoot, resolved.real, false)) return "link exits the repository";
    if (enteredScreenshots) {
      if (!isContained(targetScreenshotsReal, resolved.real, false)) return "unresolved link";
    } else if (isContained(targetScreenshotsReal, resolved.real, false)) {
      enteredScreenshots = true;
    }
    deepestReal = resolved.real;
  }

  const remainingSegments = missingAt >= 0 ? segments.slice(missingAt) : [];
  let cursor = deepestReal;
  for (const segment of remainingSegments) {
    cursor = resolve(cursor, segment);
    if (!isContained(realRoot, cursor, false)) return "link exits the repository";
    if (enteredScreenshots) {
      if (!isContained(targetScreenshotsReal, cursor, false)) return "unresolved link";
    } else if (isContained(targetScreenshotsReal, cursor, false)) {
      enteredScreenshots = true;
    }
  }
  if (!isContained(targetScreenshotsReal, cursor, true)) return "unresolved link";
  return null;
}

function checkLink(
  docRel: string,
  docDir: string,
  rawTarget: string,
  root: string,
  realRoot: string,
  line: number,
): string | null {
  const fail = (reason: string) => `${docRel}:${line}: ${reason} '${rawTarget}'`;
  if (rawTarget === "" || SCHEME_RE.test(rawTarget)) return null;
  if (isAbsolute(rawTarget)) return fail("absolute link target");

  const primary = docDir + sep + rawTarget;
  const primaryResult = tryRealpath(primary);
  if (primaryResult.ok) {
    if (!isContained(realRoot, primaryResult.real, false)) return fail("resolves outside the repository");
    const prefixProblem = checkRawPrefixes(docDir, rawTarget, realRoot);
    if (prefixProblem !== null) return fail(prefixProblem);
    return null;
  }
  if (primaryResult.code !== "ENOENT") return fail("unresolvable link");
  const primaryPrefixProblem = checkRawPrefixes(docDir, rawTarget, realRoot);
  if (primaryPrefixProblem !== null) return fail(primaryPrefixProblem);

  if (docDir !== root) {
    const fallback = root + sep + rawTarget;
    const fallbackResult = tryRealpath(fallback);
    if (fallbackResult.ok) {
      if (!isContained(realRoot, fallbackResult.real, false)) return fail("resolves outside the repository");
      const prefixProblem = checkRawPrefixes(root, rawTarget, realRoot);
      if (prefixProblem !== null) return fail(prefixProblem);
      return null;
    }
    if (fallbackResult.code !== "ENOENT") return fail("unresolvable link");
    const fallbackPrefixProblem = checkRawPrefixes(root, rawTarget, realRoot);
    if (fallbackPrefixProblem !== null) return fail(fallbackPrefixProblem);
  }

  const exemption = screenshotExemption(root, realRoot, docDir, rawTarget);
  return exemption === null ? null : fail(exemption);
}

export function checkRelativeLinks(root: string): string[] {
  const realRoot = realpathSync.native(root);
  const { docs, failures } = readDocuments(root);
  for (const { rel, text } of docs) {
    const docDir = dirname(join(root, rel));
    for (const { line, target } of extractLinkTargets(text)) {
      const problem = checkLink(rel, docDir, target, root, realRoot, line);
      if (problem !== null) failures.push(problem);
    }
  }
  return failures;
}

function tempRoot(prefix: string): string {
  return mkdtempSync(join(tmpdir(), prefix));
}

function write(root: string, rel: string, text: string): void {
  const abs = join(root, rel);
  mkdirSync(dirname(abs), { recursive: true });
  writeFileSync(abs, text);
}

describe("OSS docs checks — live repository", () => {
  it("passes all four checks", () => {
    expect(checkNoPrivatePaths(REPO_ROOT)).toEqual([]);
    expect(checkReadmeNoAgentDocs(REPO_ROOT)).toEqual([]);
    expect(checkEnvKeys(REPO_ROOT)).toEqual([]);
    expect(checkRelativeLinks(REPO_ROOT)).toEqual([]);
  });
});

describe("OSS docs checks — (a) private paths", () => {
  it("allows .local/ in contracts but not in README, and rejects /home/rafa everywhere", () => {
    const root = tempRoot("oss-a-");
    try {
      write(root, "README.md", "# clean\nNo private paths here.\n");
      write(root, "workflow/contracts/builder-contract.md", "Reports land in `<repo>/.local/reports/<run_id>.md`.\n");
      expect(checkNoPrivatePaths(root)).toEqual([]);

      write(root, "README.md", "Clone into /home/rafa/repos/jax-os.\n");
      expect(checkNoPrivatePaths(root)).not.toEqual([]);

      write(root, "README.md", "Docs live in .local/docs.\n");
      expect(checkNoPrivatePaths(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("rejects an input document symlinked to an external file before reading it", () => {
    const root = tempRoot("oss-a-symlink-");
    const outside = tempRoot("oss-a-outside-");
    try {
      write(outside, "secret.md", "/home/rafa/leak\n");
      symlinkSync(join(outside, "secret.md"), join(root, "README.md"));
      expect(checkNoPrivatePaths(root)).not.toEqual([]);
      expect(checkReadmeNoAgentDocs(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });

  it("rejects a matching contract entry symlinked to an external directory and an external glob directory (F2)", () => {
    const root = tempRoot("oss-a-dir-symlink-");
    const outside = tempRoot("oss-a-dir-outside-");
    const extGlobRoot = tempRoot("oss-a-glob-symlink-");
    try {
      mkdirSync(join(outside, "ext-dir"), { recursive: true });
      mkdirSync(join(root, "workflow", "contracts"), { recursive: true });
      write(root, "README.md", "# clean\n");
      symlinkSync(join(outside, "ext-dir"), join(root, "workflow", "contracts", "example.md"));
      expect(checkNoPrivatePaths(root)).not.toEqual([]);
      expect(checkRelativeLinks(root)).not.toEqual([]);

      mkdirSync(join(extGlobRoot, "workflow"), { recursive: true });
      write(extGlobRoot, "README.md", "# clean\n");
      symlinkSync(join(outside, "ext-dir"), join(extGlobRoot, "workflow", "contracts"));
      expect(checkNoPrivatePaths(extGlobRoot)).not.toEqual([]);
      expect(checkRelativeLinks(extGlobRoot)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
      rmSync(extGlobRoot, { recursive: true, force: true });
    }
  });
});

describe("OSS docs checks — (b) README agent docs", () => {
  it("passes a normal README and fails on AGENTS.md/CLAUDE.md", () => {
    const root = tempRoot("oss-b-");
    try {
      write(root, "README.md", "# Jax OS\nSee docs/ARCHITECTURE.md for the rules.\n");
      expect(checkReadmeNoAgentDocs(root)).toEqual([]);
      write(root, "README.md", "See AGENTS.md for more.\n");
      expect(checkReadmeNoAgentDocs(root)).not.toEqual([]);
      write(root, "README.md", "See CLAUDE.md for more.\n");
      expect(checkReadmeNoAgentDocs(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe("OSS docs checks — (c) env keys", () => {
  it("passes when INSTALL's env-keys block matches .env.example exactly", () => {
    const root = tempRoot("oss-c-pass-");
    try {
      write(root, "INSTALL.md", "<!-- env-keys:start -->\nALPHA\nBETA\n<!-- env-keys:end -->\n");
      write(root, ".env.example", "ALPHA=1\nBETA=2\n");
      expect(checkEnvKeys(root)).toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("fails on a missing or extra key", () => {
    const root = tempRoot("oss-c-fail-");
    try {
      write(root, "INSTALL.md", "<!-- env-keys:start -->\nALPHA\n<!-- env-keys:end -->\n");
      write(root, ".env.example", "ALPHA=1\nBETA=2\n");
      expect(checkEnvKeys(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("rejects .env.example symlinked to an external file before reading it", () => {
    const root = tempRoot("oss-c-symlink-");
    const outside = tempRoot("oss-c-outside-");
    try {
      write(root, "INSTALL.md", "<!-- env-keys:start -->\nALPHA\n<!-- env-keys:end -->\n");
      write(outside, "env", "ALPHA=1\n");
      symlinkSync(join(outside, "env"), join(root, ".env.example"));
      expect(checkEnvKeys(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });
});

describe("OSS docs checks — (d) relative links", () => {
  it("accepts existing files, in-repo directories and connectable reference definitions", () => {
    const root = tempRoot("oss-d-pass-");
    try {
      write(root, "docs/ARCHITECTURE.md", "# Architecture\n");
      write(root, "docs/Setup Guide.md", "# Setup\n");
      write(root, "workflow/contracts/builder-contract.md", "# Builder\n");
      write(root, "README.md", [
        "[Architecture](docs/ARCHITECTURE.md)",
        "[contracts](workflow/contracts/)",
        "[guide]: <docs/Setup Guide.md>",
        "<https://example.com> ignored",
        "<!-- env-keys:start -->",
        "[text](docs/ARCHITECTURE.md#section)",
        "<!-- env-keys:end -->",
      ].join("\n"));
      expect(checkRelativeLinks(root)).toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("rejects missing inline and reference links, absolute paths and fenced blocks are skipped", () => {
    const root = tempRoot("oss-d-fail-");
    try {
      write(root, "README.md", [
        "[missing](docs/NOPE.md)",
        "[missing-ref]: docs/does-not-exist.md",
        "[abs](/etc/passwd)",
        "```md",
        "[not-a-link]: docs/does-not-exist.md",
        "```",
      ].join("\n"));
      const failures = checkRelativeLinks(root);
      expect(failures).toHaveLength(3);
      expect(failures.join("\n")).toContain("docs/NOPE.md");
      expect(failures.join("\n")).toContain("docs/does-not-exist.md");
      expect(failures.join("\n")).toContain("/etc/passwd");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("accepts a missing screenshot strictly under docs/screenshots whether or not the directory exists", () => {
    const withDir = tempRoot("oss-d-shot-present-dir-");
    const withoutDir = tempRoot("oss-d-shot-absent-dir-");
    try {
      write(withDir, "docs/screenshots/health-dark.png", "png");
      write(withDir, "README.md", "![shot](docs/screenshots/mission-control-dark.png)\n");
      write(withDir, "docs/ARCHITECTURE.md", "![shot](screenshots/architecture.png)\n");
      expect(checkRelativeLinks(withDir)).toEqual([]);

      write(withoutDir, "README.md", "![shot](docs/screenshots/mission-control-dark.png)\n");
      write(withoutDir, "docs/ARCHITECTURE.md", "![shot](screenshots/architecture.png)\n");
      expect(checkRelativeLinks(withoutDir)).toEqual([]);
    } finally {
      rmSync(withDir, { recursive: true, force: true });
      rmSync(withoutDir, { recursive: true, force: true });
    }
  });

  it("rejects a missing screenshot that exits docs/screenshots and re-enters before or after a missing component (F1)", () => {
    const withDir = tempRoot("oss-d-shot-reenter-");
    const withoutDir = tempRoot("oss-d-shot-reenter-absent-");
    const existingBounce = tempRoot("oss-d-shot-reenter-existing-");
    try {
      write(withDir, "docs/screenshots/health-dark.png", "png");
      write(withDir, "README.md", "![shot](docs/screenshots/missing/../../docs/screenshots/shot.png)\n");
      expect(checkRelativeLinks(withDir)).not.toEqual([]);

      write(withoutDir, "README.md", "![shot](docs/screenshots/missing/../../docs/screenshots/shot.png)\n");
      expect(checkRelativeLinks(withoutDir)).not.toEqual([]);

      write(existingBounce, "docs/screenshots/health-dark.png", "png");
      write(existingBounce, "README.md", "![shot](docs/screenshots/../screenshots/shot.png)\n");
      expect(checkRelativeLinks(existingBounce)).not.toEqual([]);
    } finally {
      rmSync(withDir, { recursive: true, force: true });
      rmSync(withoutDir, { recursive: true, force: true });
      rmSync(existingBounce, { recursive: true, force: true });
    }
  });

  it("rejects the docs/screenshots/../../../outside escape", () => {
    const root = tempRoot("oss-d-shot-escape-");
    try {
      write(root, "README.md", "![shot](docs/screenshots/../../../outside)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("rejects missing links outside docs/screenshots", () => {
    const root = tempRoot("oss-d-missing-");
    try {
      write(root, "README.md", "[missing](docs/screenshots/../missing.md)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("rejects docs/symlink escapes: docs outside root, dangling screenshots, screenshots outside root", () => {
    const outside = tempRoot("oss-d-symlink-outside-");
    try {
      write(outside, "docs/keep.md", "# outside docs\n");

      const docsOutsideRoot = tempRoot("oss-d-docs-link-");
      symlinkSync(join(outside, "docs"), join(docsOutsideRoot, "docs"));
      write(docsOutsideRoot, "README.md", "![shot](docs/screenshots/shot.png)\n");
      expect(checkRelativeLinks(docsOutsideRoot)).not.toEqual([]);

      const danglingRoot = tempRoot("oss-d-dangling-");
      write(danglingRoot, "docs/keep.md", "# keep\n");
      symlinkSync(join(outside, "missing"), join(danglingRoot, "docs/screenshots"));
      write(danglingRoot, "README.md", "![shot](docs/screenshots/shot.png)\n");
      expect(checkRelativeLinks(danglingRoot)).not.toEqual([]);

      const redirectedRoot = tempRoot("oss-d-redirected-");
      write(redirectedRoot, "docs/keep.md", "# keep\n");
      write(outside, "shots/shot.png", "png");
      symlinkSync(join(outside, "shots"), join(redirectedRoot, "docs/screenshots"));
      write(redirectedRoot, "README.md", "![shot](docs/screenshots/other.png)\n");
      expect(checkRelativeLinks(redirectedRoot)).not.toEqual([]);
      rmSync(docsOutsideRoot, { recursive: true, force: true });
      rmSync(danglingRoot, { recursive: true, force: true });
      rmSync(redirectedRoot, { recursive: true, force: true });
    } finally {
      rmSync(outside, { recursive: true, force: true });
    }
  });

  it("rejects an in-repo screenshots alias whose missing target escapes the screenshots directory", () => {
    const root = tempRoot("oss-d-alias-");
    try {
      write(root, "docs/screenshots/shot.png", "png");
      write(root, "workflow/contracts/keep.md", "# keep\n");
      symlinkSync(join(root, "workflow"), join(root, "docs/screenshots/alias"));
      write(root, "README.md", "![shot](docs/screenshots/alias/shot.png)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("rejects ../outside traversal to an existing external file", () => {
    const base = tempRoot("oss-d-traversal-");
    const root = join(base, "repo");
    try {
      write(base, "outside.png", "png");
      write(root, "README.md", "![x](../outside.png)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
    } finally {
      rmSync(base, { recursive: true, force: true });
    }
  });

  it("rejects a primary escape even when the root fallback exists, including missing targets behind an external symlink (F5)", () => {
    const outside = tempRoot("oss-d-bounce-outside-");
    const root = tempRoot("oss-d-nested-");
    try {
      write(outside, "sub/README.md", "# outside\n");
      write(root, "README.md", "# root\n");
      write(root, "links/README.md", "# root links\n");
      write(root, "links/missing.md", "# root fallback\n");
      mkdirSync(join(root, "docs"), { recursive: true });
      symlinkSync(join(outside, "sub"), join(root, "docs/links"));

      write(root, "docs/ARCHITECTURE.md", "[x](links/README.md)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);

      // Primary resolves to ENOENT behind the external symlink while root/links/missing.md exists.
      write(root, "docs/ARCHITECTURE.md", "[x](links/missing.md)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });

  it("rejects an in-repo symlink pointing outside root", () => {
    const outside = tempRoot("oss-d-out-link-");
    const root = tempRoot("oss-d-out-link-root-");
    try {
      write(outside, "target.md", "# outside\n");
      symlinkSync(join(outside, "target.md"), join(root, "bad.md"));
      write(root, "README.md", "[x](bad.md)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });

  it("rejects escape-link/../README.md when both the external and in-repo README exist", () => {
    const outside = tempRoot("oss-d-escape-link-");
    const root = tempRoot("oss-d-escape-root-");
    try {
      write(outside, "sub/keep.md", "# keep\n");
      write(outside, "README.md", "# outside\n");
      write(root, "README.md", "# inside\n");
      symlinkSync(join(outside, "sub"), join(root, "escape-link"));
      write(root, "docs/ARCHITECTURE.md", "[x](escape-link/../README.md)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });

  it("rejects ../<repoName>/README.md bounce-backs through the repository parent", () => {
    const base = tempRoot("oss-d-reenter-");
    const root = join(base, "repo");
    try {
      write(root, "README.md", "# inside\n\n[x](../repo/README.md)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
    } finally {
      rmSync(base, { recursive: true, force: true });
    }
  });

  it("rejects a regular file as an intermediate component with ENOTDIR", () => {
    const root = tempRoot("oss-d-enotdir-");
    try {
      write(root, "docs/screenshots/file.png", "png");
      write(root, "README.md", "![shot](docs/screenshots/file.png/shot.png)\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("rejects a missing angle-bracketed reference definition while accepting an existing one", () => {
    const root = tempRoot("oss-d-reference-");
    try {
      write(root, "docs/Setup Guide.md", "# Setup\n");
      write(root, "README.md", "[missing-guide]: <docs/Missing Guide.md>\n");
      expect(checkRelativeLinks(root)).not.toEqual([]);
      write(root, "README.md", "[guide]: <docs/Setup Guide.md>\n");
      expect(checkRelativeLinks(root)).toEqual([]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("parses angle-bracketed inline links with spaces/titles and balanced-parenthesis destinations (F3)", () => {
    const root = tempRoot("oss-d-inline-forms-");
    try {
      write(root, "docs/Setup Guide.md", "# Setup\n");
      write(root, "docs/foo(1).md", "# Foo 1\n");

      write(root, "README.md", [
        '[guide](<docs/Setup Guide.md> "Setup")',
        '[guide-sec](<docs/Setup Guide.md#intro> "Setup")',
        "[doc](docs/foo(1).md)",
        '[doc-title](docs/foo(1).md#part "Part")',
      ].join("\n"));
      expect(checkRelativeLinks(root)).toEqual([]);

      write(root, "README.md", [
        '[missing-guide](<docs/Missing Guide.md> "Missing")',
        "[missing-doc](docs/missing(1).md)",
      ].join("\n"));
      const failures = checkRelativeLinks(root);
      expect(failures).toHaveLength(2);
      expect(failures.join("\n")).toContain("docs/Missing Guide.md");
      expect(failures.join("\n")).toContain("docs/missing(1).md");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
