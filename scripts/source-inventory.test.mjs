import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { chmodSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const SCRIPT = fileURLToPath(new URL("./source-inventory.mjs", import.meta.url));

function initFixture(t) {
  const root = mkdtempSync(join(tmpdir(), "source-inventory-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));

  const home = join(root, "home");
  const hooks = join(root, "hooks");
  mkdirSync(home, { recursive: true });
  mkdirSync(hooks, { recursive: true });

  const env = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (!key.startsWith("GIT_")) env[key] = value;
  }
  env.HOME = home;
  env.XDG_CONFIG_HOME = join(home, ".config");
  env.GIT_CONFIG_NOSYSTEM = "1";
  env.GIT_CONFIG_GLOBAL = "/dev/null";

  const git = (...args) =>
    execFileSync("git", args, { cwd: root, env, encoding: "utf8" }).trim();

  git("init", "--quiet");
  git("config", "user.email", "fixture@example.com");
  git("config", "user.name", "Fixture");
  git("config", "core.hooksPath", hooks);
  git("config", "commit.gpgsign", "false");

  return { root, env, git };
}

function write(root, rel, content) {
  const abs = join(root, rel);
  mkdirSync(dirname(abs), { recursive: true });
  writeFileSync(abs, content);
}

function run(root, env, args) {
  return spawnSync(process.execPath, [SCRIPT, ...args], {
    cwd: root,
    env,
    encoding: "utf8",
  });
}

test("inventories tracked source files at a commit in Git tree order", (t) => {
  const fixture = initFixture(t);
  const { root, env, git } = fixture;

  const cases = [
    ["empty.ts", "", 0],
    ["fixture.html", "x\r\ny", 2],
    ["new\nname.go", "a\n\n", 2],
    ["two words.sh", "z", 1],
    ["script.mjs", "x\n", 1],
    ["schema.sql", "a\n", 1],
    ["a.tsx", "x\n".repeat(300) + "y", 301],
    ["a.css", "\n", 1],
    [".githooks/commit-msg", "#!/bin/sh\n", 1],
  ];
  for (const [rel, content] of cases) write(root, rel, content);
  chmodSync(join(root, ".githooks/commit-msg"), 0o755);

  write(root, "vendor/a.go", "package vendor\n");
  write(root, "README.md", "# fixture\n");
  write(root, "data.json", "{}\n");
  write(root, "plain", "not source\n");
  symlinkSync("empty.ts", join(root, "link.go"));

  git("add", "-A");
  git("add", "-f", "vendor/a.go");
  git("commit", "-m", "fixture");
  const sha = git("rev-parse", "HEAD");

  write(root, "a.css", "\n\n\n");

  const result = run(root, env, [sha]);
  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(JSON.parse(result.stdout), [
    { path: ".githooks/commit-msg", physicalLines: 1 },
    { path: "a.css", physicalLines: 1 },
    { path: "a.tsx", physicalLines: 301 },
    { path: "empty.ts", physicalLines: 0 },
    { path: "fixture.html", physicalLines: 2 },
    { path: "new\nname.go", physicalLines: 2 },
    { path: "schema.sql", physicalLines: 1 },
    { path: "script.mjs", physicalLines: 1 },
    { path: "two words.sh", physicalLines: 1 },
  ]);
});

test("exits nonzero with empty stdout on unresolved revisions and invalid arguments", (t) => {
  const fixture = initFixture(t);
  const { root, env, git } = fixture;

  write(root, "a.ts", "x\n");
  git("add", "-A");
  git("commit", "-m", "fixture");
  const sha = git("rev-parse", "HEAD");

  const unresolved = run(root, env, ["0".repeat(40)]);
  assert.notEqual(unresolved.status, 0);
  assert.equal(unresolved.stdout, "");

  for (const args of [[], [sha, sha]]) {
    const invalid = run(root, env, args);
    assert.notEqual(invalid.status, 0);
    assert.equal(invalid.stdout, "");
  }
});

for (const suffix of [".ts", ".txt"]) {
  test(`refuses an undecodable ${suffix} path before classification`, (t) => {
    const { root, env, git } = initFixture(t);
    write(root, "ok.ts", "x\n");
    writeFileSync(
      Buffer.concat([Buffer.from(`${root}/bad-`), Buffer.from([0xff]), Buffer.from(suffix)]),
      "x\n",
    );
    git("add", "-A");
    git("commit", "-m", "fixture");

    const result = run(root, env, ["HEAD"]);
    assert.notEqual(result.status, 0);
    assert.equal(result.stdout, "");
    assert.match(result.stderr, /undecodable path/);
  });
}

test("preserves distinct paths for identical blobs, including a leading U+FEFF", (t) => {
  const fixture = initFixture(t);
  const { root, env, git } = fixture;

  write(root, "same-a.ts", "same\n");
  write(root, "\uFEFFsame-a.ts", "same\n");
  git("add", "-A");
  git("commit", "-m", "fixture");
  const sha = git("rev-parse", "HEAD");

  const result = run(root, env, [sha]);
  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(JSON.parse(result.stdout), [
    { path: "same-a.ts", physicalLines: 1 },
    { path: "\uFEFFsame-a.ts", physicalLines: 1 },
  ]);
});
