import { spawnSync } from "node:child_process";

const BASE_SHA_RE = /^[0-9a-f]{40}$/;
const RAW_META_RE = /^:([0-7]{6}) ([0-7]{6}) ([0-9a-f]{40}) ([0-9a-f]{40}) ([A-Z][0-9]*)$/;
const ZERO_OID = "0".repeat(40);
const THRESHOLD = 300;
const MAX_BUFFER = 256 * 1024 * 1024;
const EXCLUDED_ROOT_PREFIXES = [
  "node_modules/",
  "vendor/",
  "dist/",
  "build/",
  "coverage/",
  ".next/",
  "web/dist/",
];
const SOURCE_SUFFIXES = [
  ".go",
  ".ts",
  ".tsx",
  ".mts",
  ".cts",
  ".js",
  ".jsx",
  ".mjs",
  ".cjs",
  ".sh",
  ".css",
  ".html",
  ".sql",
];

const utf8Decoder = new TextDecoder("utf-8", { fatal: true });

class UnavailableComparison extends Error {}

function unavailable() {
  throw new UnavailableComparison();
}

function isolatedEnv() {
  const env = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (!key.startsWith("GIT_")) env[key] = value;
  }
  env.GIT_CONFIG_NOSYSTEM = "1";
  env.GIT_CONFIG_GLOBAL = "/dev/null";
  env.GIT_OPTIONAL_LOCKS = "0";
  env.GIT_TERMINAL_PROMPT = "0";
  return env;
}

const GIT_ENV = isolatedEnv();

function runGit(args, input) {
  const result = spawnSync("git", args, {
    cwd: process.cwd(),
    env: GIT_ENV,
    input,
    maxBuffer: MAX_BUFFER,
  });
  if (result.error || result.status !== 0 || !Buffer.isBuffer(result.stdout)) {
    unavailable();
  }
  return result.stdout;
}

function decodeUtf8(buffer) {
  try {
    return utf8Decoder.decode(buffer);
  } catch {
    unavailable();
  }
}

function parseRawDiff(buffer) {
  const entries = [];
  let offset = 0;
  while (offset < buffer.length) {
    const metaEnd = buffer.indexOf(0, offset);
    if (metaEnd === -1) unavailable();
    const match = RAW_META_RE.exec(decodeUtf8(buffer.subarray(offset, metaEnd)));
    if (!match) unavailable();
    offset = metaEnd + 1;
    const [, oldMode, newMode, oldOid, newOid, status] = match;
    const statusType = status[0];
    const readPath = () => {
      const end = buffer.indexOf(0, offset);
      if (end === -1) unavailable();
      const raw = buffer.subarray(offset, end);
      offset = end + 1;
      if (raw.length === 0) unavailable();
      return decodeUtf8(raw);
    };
    if (statusType === "R" || statusType === "C") {
      const oldPath = readPath();
      const newPath = readPath();
      entries.push({ oldMode, newMode, oldOid, newOid, statusType, oldPath, path: newPath });
    } else {
      const path = readPath();
      entries.push({ oldMode, newMode, oldOid, newOid, statusType, oldPath: path, path });
    }
  }
  return entries;
}

function isRegularMode(mode) {
  return mode === "100644" || mode === "100755";
}

function isSourcePath(path, mode) {
  if (!isRegularMode(mode)) return false;
  for (const prefix of EXCLUDED_ROOT_PREFIXES) {
    if (path.startsWith(prefix)) return false;
  }
  if (path.startsWith("src/styles/ds/") && path.endsWith(".css")) return false;
  if (mode === "100755") return true;
  if (path.startsWith(".github/workflows/") && (path.endsWith(".yml") || path.endsWith(".yaml"))) {
    return true;
  }
  return SOURCE_SUFFIXES.some((suffix) => path.endsWith(suffix));
}

function buildPlans(entries) {
  const plans = [];
  const neededOids = new Set();
  for (const entry of entries) {
    if (entry.statusType === "D") continue;
    if (!isSourcePath(entry.path, entry.newMode)) continue;
    if (entry.newOid === ZERO_OID) unavailable();
    let beforeOid = null;
    const usesPreviousSource = entry.statusType === "R" || entry.statusType === "C";
    if (usesPreviousSource) {
      if (isSourcePath(entry.oldPath, entry.oldMode) && entry.oldOid !== ZERO_OID) {
        beforeOid = entry.oldOid;
      }
    } else if (entry.statusType !== "A") {
      if (isSourcePath(entry.path, entry.oldMode) && entry.oldOid !== ZERO_OID) {
        beforeOid = entry.oldOid;
      }
    }
    const plan = { path: entry.path, beforeOid, afterOid: entry.newOid };
    plans.push(plan);
    neededOids.add(plan.afterOid);
    if (plan.beforeOid !== null) neededOids.add(plan.beforeOid);
  }
  return { plans, neededOids: [...neededOids] };
}

function readBlobs(oids) {
  const blobs = new Map();
  if (oids.length === 0) return blobs;
  const input = Buffer.from(`${oids.join("\n")}\n`, "ascii");
  const output = runGit(["cat-file", "--batch"], input);
  let offset = 0;
  for (const oid of oids) {
    const newline = output.indexOf(0x0a, offset);
    if (newline === -1) unavailable();
    const header = decodeUtf8(output.subarray(offset, newline));
    const match = /^([0-9a-f]{40}) blob (0|[1-9][0-9]*)$/.exec(header);
    if (!match || match[1] !== oid) unavailable();
    const size = Number(match[2]);
    if (!Number.isSafeInteger(size)) unavailable();
    const start = newline + 1;
    const end = start + size;
    if (end + 1 > output.length || output[end] !== 0x0a) unavailable();
    blobs.set(oid, output.subarray(start, end));
    offset = end + 1;
  }
  if (offset !== output.length) unavailable();
  return blobs;
}

function countLines(buffer) {
  let count = 0;
  for (let index = 0; index < buffer.length; index += 1) {
    if (buffer[index] === 0x0a) count += 1;
  }
  if (buffer.length > 0 && buffer[buffer.length - 1] !== 0x0a) count += 1;
  return count;
}

function escapeWarningData(value) {
  return value.replaceAll("%", "%25").replaceAll("\r", "%0D").replaceAll("\n", "%0A");
}

function collectWarnings(plans, blobs) {
  const warnings = [];
  for (const plan of plans) {
    const afterBuffer = blobs.get(plan.afterOid);
    if (afterBuffer === undefined) unavailable();
    let beforeBuffer = null;
    if (plan.beforeOid !== null) {
      beforeBuffer = blobs.get(plan.beforeOid);
      if (beforeBuffer === undefined) unavailable();
    }
    const after = countLines(afterBuffer);
    const before = beforeBuffer === null ? 0 : countLines(beforeBuffer);
    if (after > THRESHOLD && after > before) {
      warnings.push({ path: plan.path, before, after });
    }
  }
  warnings.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return warnings;
}

function main() {
  const args = process.argv.slice(2);
  if (args.length !== 1 || !BASE_SHA_RE.test(args[0])) unavailable();
  const base = args[0];
  runGit(["merge-base", "--is-ancestor", base, "HEAD"]);
  const diff = runGit(["diff", "--raw", "-z", "--no-abbrev", "--find-renames", base, "HEAD"]);
  const { plans, neededOids } = buildPlans(parseRawDiff(diff));
  const blobs = readBlobs(neededOids);
  const warnings = collectWarnings(plans, blobs);
  if (warnings.length > 0) {
    const lines = warnings.map(
      ({ path, before, after }) =>
        `::warning::Source growth: ${escapeWarningData(path)}: ${before} -> ${after} lines (threshold ${THRESHOLD})`,
    );
    process.stdout.write(`${lines.join("\n")}\n`);
  }
}

try {
  main();
} catch {
  process.stderr.write("source-growth: comparison unavailable\n");
  process.exitCode = 1;
}
