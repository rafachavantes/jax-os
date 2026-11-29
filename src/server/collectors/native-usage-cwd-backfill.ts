import { createReadStream } from "node:fs";
import { realpath, stat } from "node:fs/promises";
import { isAbsolute, join, relative } from "node:path";
import { createZstdDecompress } from "node:zlib";
import type Database from "better-sqlite3";
import { validCwd } from "./native-usage";

export const CWD_BACKFILL_FILE_CAP = 200; // files attempted per call
export const CWD_BACKFILL_MAX_BYTES = 1024 * 1024; // decompressed bytes read per file

export type CwdBackfillOptions = {
  root: string;
  apply: boolean;
  after: string | null;
  limit?: number;
  maxBytes?: number;
};
export type CwdBackfillResult = {
  mode: "dry-run" | "apply";
  filesSeen: number; // files attempted in this call
  filesWithCwd: number; // attempted files whose first line gave a valid cwd
  itemsToChange: number; // dry-run: items that would change; apply: items changed
  unreadable: number; // attempted files that were missing, escaped the root, malformed or over the cap
  next: string | null; // identity of the LAST file attempted (the next `after`), null if none attempted
  remaining: number; // eligible files with identity > next
};

// Candidates come from the items, not from native_usage_files: the registry forgets a
// file once Codex compresses it, while its items keep the original identity.
const ELIGIBLE = `harness = 'codex' AND cwd IS NULL AND file_identity IS NOT NULL AND file_identity > ?`;

type Candidate = { path: string; compressed: boolean };

async function resolveCandidate(root: string, identity: string): Promise<Candidate> {
  const plain = join(root, ...identity.split("/"));
  try {
    return { path: await realpath(plain), compressed: false };
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }
  return { path: await realpath(`${plain}.zst`), compressed: true };
}

// Reads the first line and stops there, or fails once the byte cap is crossed.
function firstLine(path: string, compressed: boolean, maxBytes: number): Promise<string> {
  return new Promise((resolve, reject) => {
    const source = createReadStream(path);
    const stream = compressed ? source.pipe(createZstdDecompress()) : source;
    if (compressed) source.on("error", (error) => stream.destroy(error));
    const chunks: Buffer[] = [];
    let size = 0;
    let done = false;
    const finish = (error: Error | null, value?: string) => {
      if (done) return;
      done = true;
      source.destroy();
      if (stream !== source) stream.destroy();
      if (error) reject(error);
      else resolve(value ?? "");
    };
    stream.on("data", (chunk: Buffer) => {
      const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      const newline = buffer.indexOf(0x0a);
      if (newline >= 0) {
        if (size + newline > maxBytes) return finish(new Error("line-too-long"));
        chunks.push(buffer.subarray(0, newline));
        return finish(null, Buffer.concat(chunks).toString("utf8"));
      }
      size += buffer.length;
      if (size > maxBytes) return finish(new Error("line-too-long"));
      chunks.push(buffer);
    });
    stream.on("end", () => finish(null, Buffer.concat(chunks).toString("utf8")));
    stream.on("error", (error: Error) => finish(error));
  });
}

export async function backfillCodexCwd(
  db: Database.Database,
  opts: CwdBackfillOptions,
): Promise<CwdBackfillResult> {
  const limit = opts.limit ?? CWD_BACKFILL_FILE_CAP;
  const maxBytes = opts.maxBytes ?? CWD_BACKFILL_MAX_BYTES;
  const cursor = opts.after ?? "";
  const rows = db
    .prepare(`SELECT DISTINCT file_identity AS identity FROM native_usage_items WHERE ${ELIGIBLE} ORDER BY file_identity LIMIT ?`)
    .all(cursor, limit) as { identity: string }[];
  const realRoot = await realpath(opts.root);
  let filesWithCwd = 0;
  let itemsToChange = 0;
  let unreadable = 0;
  let next: string | null = null;
  for (const row of rows) {
    next = row.identity;
    try {
      const file = await resolveCandidate(opts.root, row.identity);
      const rel = relative(realRoot, file.path);
      if (rel === "" || rel.startsWith("..") || isAbsolute(rel)) throw new Error("outside-root");
      if (!(await stat(file.path)).isFile()) throw new Error("not-a-file");
      const parsed: unknown = JSON.parse(await firstLine(file.path, file.compressed, maxBytes));
      const payload =
        typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)
          ? (parsed as Record<string, unknown>).payload
          : null;
      const cwd = validCwd(
        typeof payload === "object" && payload !== null && !Array.isArray(payload)
          ? (payload as Record<string, unknown>).cwd
          : undefined,
      );
      if (cwd === null) throw new Error("no-cwd");
      if (opts.apply) {
        itemsToChange += db
          .prepare(
            `UPDATE native_usage_items SET cwd = ?
              WHERE harness = 'codex' AND file_identity = ? AND cwd IS NULL`,
          )
          .run(cwd, row.identity).changes;
      } else {
        itemsToChange += (
          db
            .prepare(
              `SELECT COUNT(*) AS n FROM native_usage_items
                WHERE harness = 'codex' AND file_identity = ? AND cwd IS NULL`,
            )
            .get(row.identity) as { n: number }
        ).n;
      }
      filesWithCwd += 1;
    } catch {
      unreadable += 1;
    }
  }
  const remaining =
    next === null
      ? 0
      : (
          db
            .prepare(`SELECT COUNT(DISTINCT file_identity) AS n FROM native_usage_items WHERE ${ELIGIBLE}`)
            .get(next) as { n: number }
        ).n;
  return {
    mode: opts.apply ? "apply" : "dry-run",
    filesSeen: rows.length,
    filesWithCwd,
    itemsToChange,
    unreadable,
    next,
    remaining,
  };
}
