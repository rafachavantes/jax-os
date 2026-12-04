// Build-time bridge from public/ to the Vite SPA output. Replaces
// build.copyPublicDir so the generated public/monaco-vs directory is never
// copied, and so Vite never cleans or mutates anything inside public/.
// Every path is validated BEFORE any emit/clean: lexical containment, an
// un-resolved component-by-component symlink walk, canonical containment and
// a pre-existing-entry scan inside the output directory.
import { lstatSync, readFileSync, readdirSync, realpathSync } from "node:fs";
import path from "node:path";
import type { Plugin } from "vite";

export type PublicAsset = { fileName: string; source: Buffer };

const MONACO_DIR = "monaco-vs";

function isStrictlyInside(inner: string, outer: string): boolean {
  const rel = path.relative(outer, inner);
  return rel !== "" && rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel);
}

function isSameOrInside(inner: string, outer: string): boolean {
  return inner === outer || isStrictlyInside(inner, outer);
}

// Canonicalize a possibly non-existent path: realpath the nearest existing
// ancestor, then re-append the trailing names EXACTLY as written (never
// resolved) so a symlink in a trailing component is not silently followed.
function canonicalize(target: string): string {
  let current = path.resolve(target);
  const trailing: string[] = [];
  for (;;) {
    try {
      const real = realpathSync(current);
      return trailing.length === 0 ? real : path.join(real, ...trailing.reverse());
    } catch {
      const parent = path.dirname(current);
      if (parent === current) return path.resolve(target);
      trailing.push(path.basename(current));
      current = parent;
    }
  }
}

// Walk every component strictly below rootDir down to (and including) target,
// using lstat so a symlink is seen AS a symlink. Missing components stop the
// walk (nothing deeper can exist yet); an existing non-directory or symlink
// throws immediately.
function assertRealComponents(rootDir: string, target: string): void {
  const rel = path.relative(rootDir, target);
  if (rel === "" || rel === ".." || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel)) {
    throw new Error(`path escapes the project root: ${target}`);
  }
  let current = rootDir;
  for (const segment of rel.split(path.sep)) {
    current = path.join(current, segment);
    let st;
    try {
      st = lstatSync(current);
    } catch {
      return;
    }
    if (st.isSymbolicLink()) throw new Error(`refusing symlinked path component: ${current}`);
    if (!st.isDirectory()) throw new Error(`refusing non-directory path component: ${current}`);
  }
}

// Recursively reject symlinks and multiply hard-linked regular files already
// present inside an existing output directory, BEFORE Rollup/Vite clean or
// write anything.
function assertCleanTree(target: string): void {
  let st;
  try {
    st = lstatSync(target);
  } catch {
    return;
  }
  if (st.isSymbolicLink() || (!st.isDirectory() && !st.isFile())) {
    throw new Error(`refusing unsafe output entry: ${target}`);
  }
  if (st.isFile()) {
    if (st.nlink > 1) throw new Error(`refusing hard-linked output file: ${target}`);
    return;
  }
  for (const entry of readdirSync(target)) {
    assertCleanTree(path.join(target, entry));
  }
}

export function assertSafeOutDir(rootDir: string, outDir: string, publicDir: string): void {
  const root = path.resolve(rootDir);
  const configuredOutDir = path.resolve(root, outDir);
  if (!isStrictlyInside(configuredOutDir, root)) {
    throw new Error(`output directory is not strictly inside the project root: ${configuredOutDir}`);
  }
  assertRealComponents(root, configuredOutDir);

  const canonicalRoot = canonicalize(root);
  const canonicalOut = canonicalize(configuredOutDir);
  const canonicalPublic = canonicalize(path.resolve(root, publicDir));
  if (!isStrictlyInside(canonicalOut, canonicalRoot)) {
    throw new Error(`output directory resolves outside the project root: ${canonicalOut}`);
  }
  if (isSameOrInside(canonicalOut, canonicalPublic) || isSameOrInside(canonicalPublic, canonicalOut)) {
    throw new Error(`output directory overlaps the public directory: ${canonicalOut}`);
  }

  assertCleanTree(configuredOutDir);
}

export function collectPublicAssets(rootDir: string, publicDir: string): PublicAsset[] {
  const root = path.resolve(rootDir);
  const configuredPublicDir = path.resolve(root, publicDir);
  if (!isStrictlyInside(configuredPublicDir, root)) return [];
  try {
    assertRealComponents(root, configuredPublicDir);
  } catch {
    return [];
  }

  const canonicalRoot = canonicalize(root);
  const canonicalPublic = canonicalize(configuredPublicDir);
  if (!isStrictlyInside(canonicalPublic, canonicalRoot)) return [];

  let publicStat;
  try {
    publicStat = lstatSync(canonicalPublic);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw err;
  }
  if (publicStat.isSymbolicLink() || !publicStat.isDirectory()) return [];

  const assets: PublicAsset[] = [];
  const walk = (dir: string, prefix: string) => {
    let entries: string[];
    try {
      entries = readdirSync(dir);
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === "ENOENT") return;
      throw err;
    }
    for (const entry of entries) {
      const full = path.join(dir, entry);
      const rel = prefix === "" ? entry : `${prefix}/${entry}`;
      let st;
      try {
        st = lstatSync(full);
      } catch {
        continue;
      }
      if (entry === MONACO_DIR) continue;
      if (st.isSymbolicLink()) continue;
      if (st.isDirectory()) {
        walk(full, rel);
        continue;
      }
      if (!st.isFile() || st.nlink > 1) continue;
      assets.push({ fileName: rel, source: readFileSync(full) });
    }
  };
  walk(canonicalPublic, "");
  return assets;
}

function outputDirs(root: string, outDir: string, output: unknown): string[] {
  const dirs = [path.resolve(root, outDir)];
  const outputs = Array.isArray(output) ? output : output ? [output] : [];
  for (const entry of outputs) {
    if (!entry || typeof entry !== "object") continue;
    const record = entry as { dir?: unknown; file?: unknown };
    if (typeof record.dir === "string" && record.dir !== "") dirs.push(path.resolve(root, record.dir));
    else if (typeof record.file === "string" && record.file !== "") dirs.push(path.dirname(path.resolve(root, record.file)));
  }
  return [...new Set(dirs)];
}

function collides(fileName: string, bundleKeys: string[]): boolean {
  return bundleKeys.some(
    (key) => key === fileName || fileName.startsWith(`${key}/`) || key.startsWith(`${fileName}/`),
  );
}

export function createCopyPublicAssetsPlugin(publicDir = "public"): Plugin {
  let root = process.cwd();
  let resolvedPublicDir = path.resolve(root, publicDir);
  let outputDirsToCheck: string[] = [];
  let writeEnabled = true;

  const validate = () => {
    for (const dir of outputDirsToCheck) assertSafeOutDir(root, dir, resolvedPublicDir);
  };

  return {
    name: "jaxos-copy-public-assets",
    apply: "build",
    enforce: "post",
    configResolved(config) {
      root = path.resolve(config.root);
      resolvedPublicDir = path.resolve(root, publicDir);
      writeEnabled = config.build.write !== false;
      outputDirsToCheck = outputDirs(root, config.build.outDir, config.build.rollupOptions?.output);
      if (writeEnabled) validate();
    },
    buildStart() {
      if (writeEnabled) validate();
    },
    generateBundle(_options, bundle) {
      if (!writeEnabled) return;
      const keys = Object.keys(bundle);
      for (const asset of collectPublicAssets(root, resolvedPublicDir)) {
        if (collides(asset.fileName, keys)) continue;
        this.emitFile({ type: "asset", fileName: asset.fileName, source: asset.source });
      }
    },
  };
}

