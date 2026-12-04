import { afterEach, describe, expect, it } from "vitest";
import { existsSync, linkSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { build } from "vite";
import { assertSafeOutDir, collectPublicAssets, createCopyPublicAssetsPlugin } from "./copyPublicAssets";

const dirs: string[] = [];

function tempDir(prefix = "copy-public-"): string {
  const dir = mkdtempSync(path.join(tmpdir(), prefix));
  dirs.push(dir);
  return dir;
}

afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function write(root: string, rel: string, content: string | Buffer = "x") {
  const file = path.join(root, rel);
  mkdirSync(path.dirname(file), { recursive: true });
  writeFileSync(file, content);
}

function project(): string {
  const root = tempDir();
  write(root, "index.html", '<!doctype html><html><body><div id="app"></div><script type="module" src="/main.ts"></script></body></html>');
  write(root, "main.ts", 'console.log("ok");');
  return root;
}

function filesUnder(root: string): string[] {
  if (!existsSync(root)) return [];
  return (readdirSync(root, { recursive: true, withFileTypes: true }) as unknown as { isFile(): boolean; name: string; parentPath?: string; path?: string }[])
    .filter((entry) => entry.isFile())
    .map((entry) => path.relative(root, path.join(entry.parentPath ?? entry.path ?? root, entry.name)));
}

async function runBuild(root: string, extra: Record<string, unknown> = {}) {
  const buildOptions = (extra.build as Record<string, unknown> | undefined) ?? {};
  return build({
    root,
    configFile: false,
    logLevel: "silent",
    plugins: [createCopyPublicAssetsPlugin()],
    ...extra,
    build: { copyPublicDir: false, ...buildOptions },
  });
}

describe("assertSafeOutDir", () => {
  it("rejects '.', '..' and any path lexically outside the project root", () => {
    const root = project();
    mkdirSync(path.join(root, "public"));
    for (const bad of [".", "..", "../outside", path.join(root, "..", "outside")]) {
      expect(() => assertSafeOutDir(root, bad, path.join(root, "public"))).toThrow(/not strictly inside/);
    }
  });

  it("accepts a plain nested output directory", () => {
    const root = project();
    expect(() => assertSafeOutDir(root, "dist", path.join(root, "public"))).not.toThrow();
  });
});

describe("collectPublicAssets", () => {
  it("collects real files, skips monaco-vs and never mutates public/", () => {
    const root = project();
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    write(root, "public/monaco-vs/dummy.js", "stale");
    const assets = collectPublicAssets(root, "public");
    expect(assets.map((a) => a.fileName)).toEqual(["brand/logo-dark.svg"]);
    expect(assets[0].source.toString()).toBe("<svg/>");
    expect(readFileSync(path.join(root, "public/monaco-vs/dummy.js"), "utf8")).toBe("stale");
  });

  it("skips an in-checkout symlink pointing at a private sentinel", () => {
    const root = project();
    write(root, ".env.local", "SECRET=1");
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    symlinkSync(path.join(root, ".env.local"), path.join(root, "public/leak.txt"));
    expect(collectPublicAssets(root, "public").map((a) => a.fileName)).toEqual(["brand/logo-dark.svg"]);
  });

  it("skips a multiply hard-linked regular file but keeps normal single-link assets", () => {
    const root = project();
    write(root, "sentinel.txt", "SECRET=1");
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    linkSync(path.join(root, "sentinel.txt"), path.join(root, "public/leak.txt"));
    expect(lstatSync(path.join(root, "public/leak.txt")).nlink).toBeGreaterThan(1);
    expect(collectPublicAssets(root, "public").map((a) => a.fileName)).toEqual(["brand/logo-dark.svg"]);
  });

  it("returns [] for a symlinked public root and leaves the external directory untouched", () => {
    const root = project();
    const external = tempDir("copy-public-external-");
    write(external, "brand/logo-dark.svg", "<svg/>");
    symlinkSync(external, path.join(root, "public"));
    expect(collectPublicAssets(root, "public")).toEqual([]);
    expect(readFileSync(path.join(external, "brand/logo-dark.svg"), "utf8")).toBe("<svg/>");
  });

  it("returns [] when an ancestor above publicDir is a symlink", () => {
    const root = project();
    const external = tempDir("copy-public-external-");
    write(external, "public/brand/leak.svg", "<svg/>");
    symlinkSync(external, path.join(root, "link-parent"));
    expect(collectPublicAssets(root, "link-parent/public")).toEqual([]);
    expect(existsSync(path.join(external, "public/brand/leak.svg"))).toBe(true);
  });

  it("returns [] when public directory does not exist", () => {
    const root = project();
    expect(collectPublicAssets(root, "public")).toEqual([]);
  });
});

describe("createCopyPublicAssetsPlugin build behaviour", () => {
  it("emits real public assets, omits monaco-vs, and leaves a stale public/monaco-vs untouched", async () => {
    const root = project();
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    write(root, "public/monaco-vs/dummy.js", "stale");
    await runBuild(root);
    expect(existsSync(path.join(root, "dist/brand/logo-dark.svg"))).toBe(true);
    expect(existsSync(path.join(root, "dist/monaco-vs"))).toBe(false);
    expect(readFileSync(path.join(root, "public/monaco-vs/dummy.js"), "utf8")).toBe("stale");
  });

  it("never emits an in-checkout symlink target nor a hard link target", async () => {
    const root = project();
    write(root, ".env.local", "SECRET=1");
    write(root, "sentinel.txt", "SECRET=2");
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    symlinkSync(path.join(root, ".env.local"), path.join(root, "public/link.txt"));
    linkSync(path.join(root, "sentinel.txt"), path.join(root, "public/hard.txt"));
    await runBuild(root);
    expect(existsSync(path.join(root, "dist/brand/logo-dark.svg"))).toBe(true);
    expect(existsSync(path.join(root, "dist/link.txt"))).toBe(false);
    expect(existsSync(path.join(root, "dist/hard.txt"))).toBe(false);
  });

  it("emits zero assets from a symlinked public root and leaves it untouched", async () => {
    const root = project();
    const external = tempDir("copy-public-external-");
    write(external, "brand/logo-dark.svg", "<svg/>");
    symlinkSync(external, path.join(root, "public"));
    await runBuild(root);
    expect(existsSync(path.join(root, "dist/brand"))).toBe(false);
    expect(filesUnder(external)).toEqual(["brand/logo-dark.svg"]);
  });

  it("emits zero assets when an ancestor above publicDir is a symlink", async () => {
    const root = project();
    const external = tempDir("copy-public-external-");
    write(external, "public/brand/leak.svg", "<svg/>");
    symlinkSync(external, path.join(root, "link-parent"));
    await build({
      root,
      configFile: false,
      logLevel: "silent",
      plugins: [createCopyPublicAssetsPlugin("link-parent/public")],
      build: { copyPublicDir: false },
    });
    expect(filesUnder(external)).toEqual(["public/brand/leak.svg"]);
    expect(existsSync(path.join(root, "dist/brand/leak.svg"))).toBe(false);
  });

  it("rejects an externally symlinked outDir before writing and leaves the target untouched", async () => {
    const root = project();
    const external = tempDir("copy-public-external-");
    write(external, "sentinel.txt", "keep");
    symlinkSync(external, path.join(root, "dist"));
    await expect(runBuild(root)).rejects.toThrow(/symlink/);
    expect(filesUnder(external)).toEqual(["sentinel.txt"]);
    expect(readFileSync(path.join(external, "sentinel.txt"), "utf8")).toBe("keep");
  });

  it("rejects an outside symlink pointing back into the checkout before walking anything", async () => {
    const root = project();
    const target = path.join(root, "target");
    write(root, "target/sentinel.txt", "keep");
    const outside = tempDir("copy-public-outside-");
    symlinkSync(target, path.join(outside, "outside-link"));
    await expect(
      build({
        root,
        configFile: false,
        logLevel: "silent",
        plugins: [createCopyPublicAssetsPlugin()],
        build: { copyPublicDir: false, outDir: path.join(outside, "outside-link") },
      }),
    ).rejects.toThrow(/outside|not strictly inside|symlink/);
    expect(readFileSync(path.join(target, "sentinel.txt"), "utf8")).toBe("keep");
  });

  it("rejects an outDir inside public/brand and leaves the public tree unchanged", async () => {
    const root = project();
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    await expect(runBuild(root, { build: { outDir: "public/brand/dist" } })).rejects.toThrow(/overlaps the public directory/);
    expect(readFileSync(path.join(root, "public/brand/logo-dark.svg"), "utf8")).toBe("<svg/>");
    expect(existsSync(path.join(root, "public/brand/dist"))).toBe(false);
  });

  it("rejects emptyOutDir:false with a symlinked outDir/assets and leaves the external target untouched", async () => {
    const root = project();
    const external = tempDir("copy-public-external-");
    write(external, "sentinel.txt", "keep");
    mkdirSync(path.join(root, "dist"), { recursive: true });
    symlinkSync(external, path.join(root, "dist/assets"));
    await expect(runBuild(root, { build: { emptyOutDir: false } })).rejects.toThrow(/symlink|unsafe/);
    expect(filesUnder(external)).toEqual(["sentinel.txt"]);
  });

  it("rejects an in-checkout symlinked outDir, proving the un-resolved segment walk", async () => {
    const root = project();
    write(root, "target/sentinel.txt", "keep");
    symlinkSync(path.join(root, "target"), path.join(root, "dist"));
    await expect(runBuild(root)).rejects.toThrow(/symlink/);
    expect(readFileSync(path.join(root, "target/sentinel.txt"), "utf8")).toBe("keep");
  });

  it("rejects emptyOutDir:false with a hard-linked regular file and leaves the public source byte-identical", async () => {
    const root = project();
    write(root, "public/brand/logo-dark.svg", "<svg>original</svg>");
    mkdirSync(path.join(root, "dist"), { recursive: true });
    linkSync(path.join(root, "public/brand/logo-dark.svg"), path.join(root, "dist/hard.svg"));
    await expect(runBuild(root, { build: { emptyOutDir: false } })).rejects.toThrow(/hard-linked/);
    expect(readFileSync(path.join(root, "public/brand/logo-dark.svg"), "utf8")).toBe("<svg>original</svg>");
  });

  it("writes public assets into an overridden Rollup output.dir", async () => {
    const root = project();
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    write(root, "public/monaco-vs/dummy.js", "stale");
    await runBuild(root, { build: { rollupOptions: { output: { dir: path.join(root, "custom-out") } } } });
    expect(existsSync(path.join(root, "custom-out/brand/logo-dark.svg"))).toBe(true);
    expect(existsSync(path.join(root, "custom-out/monaco-vs"))).toBe(false);
  });

  it("writes nothing when build.write is false", async () => {
    const root = project();
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    await runBuild(root, { build: { write: false } });
    expect(filesUnder(path.join(root, "dist"))).toEqual([]);
  });

  it("builds cleanly when no public directory exists", async () => {
    const root = project();
    expect(existsSync(path.join(root, "public"))).toBe(false);
    await runBuild(root);
    expect(existsSync(path.join(root, "dist/index.html"))).toBe(true);
  });
});

describe("createCopyPublicAssetsPlugin collision precedence", () => {
  it("lets a generated index.html win over a colliding public/index.html file", async () => {
    const root = project();
    write(root, "public/index.html", "STALE_PUBLIC_INDEX");
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    await runBuild(root);
    const html = readFileSync(path.join(root, "dist/index.html"), "utf8");
    expect(html).toContain('<div id="app">');
    expect(html).not.toContain("STALE_PUBLIC_INDEX");
    expect(existsSync(path.join(root, "dist/brand/logo-dark.svg"))).toBe(true);
  });

  it("skips a public file nested below the generated index.html path", async () => {
    const root = project();
    write(root, "public/index.html/logo.svg", "<svg/>");
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    await runBuild(root);
    expect(lstatSync(path.join(root, "dist/index.html")).isFile()).toBe(true);
    expect(existsSync(path.join(root, "dist/index.html/logo.svg"))).toBe(false);
    expect(existsSync(path.join(root, "dist/brand/logo-dark.svg"))).toBe(true);
  });

  it("skips a public file that is an ancestor of the generated assets/ directory", async () => {
    const root = project();
    write(root, "public/assets", "STALE_ASSETS_FILE");
    write(root, "public/brand/logo-dark.svg", "<svg/>");
    await runBuild(root);
    expect(lstatSync(path.join(root, "dist/assets")).isDirectory()).toBe(true);
    const assets = readdirSync(path.join(root, "dist/assets"));
    expect(assets.some((name) => name.endsWith(".js"))).toBe(true);
    expect(existsSync(path.join(root, "dist/brand/logo-dark.svg"))).toBe(true);
  });
});
