#!/usr/bin/env node
import { execFileSync } from "node:child_process";

const GIT_MAX_BUFFER = 64 * 1024 * 1024;
const EXCLUDED_ROOT = /^(?:node_modules|vendor|dist|build|coverage|\.next|web\/dist)\//;
const SOURCE_SUFFIX = /\.(?:go|ts|tsx|mjs|sh|css|html|sql)$/;
const HEADER = /^([0-9]{6}) (blob|tree|commit) ([0-9a-f]{40}|[0-9a-f]{64})$/;

function fail(message) {
  process.stderr.write(`${message}\n`);
  process.exit(1);
}

function git(args, options = {}) {
  try {
    return execFileSync("git", args, { maxBuffer: GIT_MAX_BUFFER, ...options });
  } catch (error) {
    if (error?.code === "ENOBUFS" || error?.code === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") {
      fail(`git ${args[0]} exceeded the 64 MiB buffer limit`);
    }
    fail(`git ${args[0]} failed with exit code ${error?.status ?? "unknown"}`);
  }
}

function isSource(mode, path) {
  return (
    (mode === "100644" || mode === "100755") &&
    !EXCLUDED_ROOT.test(path) &&
    (mode === "100755" || SOURCE_SUFFIX.test(path))
  );
}

function physicalLines(bytes) {
  let lines = 0;
  for (const byte of bytes) if (byte === 10) lines++;
  return lines + Number(bytes.length > 0 && bytes.at(-1) !== 10);
}

const args = process.argv.slice(2);
if (args.length !== 1) fail("usage: node scripts/source-inventory.mjs <revision>");

const resolved = git(["rev-parse", "--verify", "--end-of-options", `${args[0]}^{commit}`], {
  encoding: "utf8",
}).trim();
if (!/^(?:[0-9a-f]{40}|[0-9a-f]{64})$/.test(resolved)) fail("git rev-parse returned an invalid commit");

const tree = git(["ls-tree", "-rz", "--full-tree", resolved]);
// A leading U+FEFF is part of a Git filename.
const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
const entries = [];
let offset = 0;
while (offset < tree.length) {
  const end = tree.indexOf(0, offset);
  if (end === -1) fail("malformed git ls-tree record");
  const record = tree.subarray(offset, end);
  offset = end + 1;

  const tab = record.indexOf(9);
  if (tab === -1) fail("malformed git ls-tree record");
  const header = HEADER.exec(record.subarray(0, tab).toString("latin1"));
  if (header === null || tab + 1 === record.length) fail("malformed git ls-tree record");

  let path;
  try {
    path = decoder.decode(record.subarray(tab + 1));
  } catch {
    fail("undecodable path in git tree");
  }
  entries.push({ mode: header[1], oid: header[3], path });
}

const selected = entries.filter((entry) => isSource(entry.mode, entry.path));
const rows = [];

if (selected.length > 0) {
  const ids = `${selected.map((entry) => entry.oid).join("\n")}\n`;
  const batch = git(["cat-file", "--batch"], { input: ids });
  let cursor = 0;

  for (const entry of selected) {
    const lf = batch.indexOf(10, cursor);
    if (lf === -1) fail("truncated git cat-file header");
    const header = batch.subarray(cursor, lf).toString("latin1").split(" ");
    cursor = lf + 1;

    if (header.length === 2) fail("git cat-file reported a missing object");
    if (header.length !== 3) fail("malformed git cat-file header");
    if (header[0] !== entry.oid || header[1] !== "blob") fail("unexpected git cat-file object");
    if (!/^(?:0|[1-9][0-9]*)$/.test(header[2])) fail("malformed git cat-file size");

    const size = Number(header[2]);
    if (!Number.isSafeInteger(size) || cursor + size > batch.length) fail("truncated git cat-file object");
    const bytes = batch.subarray(cursor, cursor + size);
    cursor += size;
    if (batch[cursor] !== 10) fail("malformed git cat-file terminator");
    cursor += 1;

    rows.push({ path: entry.path, physicalLines: physicalLines(bytes) });
  }

  if (cursor !== batch.length) fail("unexpected git cat-file output");
}

process.stdout.write(`${JSON.stringify(rows)}\n`);
