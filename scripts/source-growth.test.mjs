import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const TEST_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(TEST_DIR, "..");
const SCRIPT_PATH = join(REPO_ROOT, "scripts", "source-growth.mjs");
const WORKFLOW_PATH = join(REPO_ROOT, ".github", "workflows", "ci.yml");
const UNAVAILABLE = "source-growth: comparison unavailable\n";

function isolatedGitEnv(extra = {}) {
  const env = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (!key.startsWith("GIT_")) env[key] = value;
  }
  env.GIT_CONFIG_NOSYSTEM = "1";
  env.GIT_CONFIG_GLOBAL = "/dev/null";
  env.GIT_TERMINAL_PROMPT = "0";
  env.GIT_AUTHOR_NAME = "Source Growth Test";
  env.GIT_AUTHOR_EMAIL = "source-growth@example.invalid";
  env.GIT_COMMITTER_NAME = "Source Growth Test";
  env.GIT_COMMITTER_EMAIL = "source-growth@example.invalid";
  return { ...env, ...extra };
}

function git(cwd, args, env) {
  const res = spawnSync(
    "git",
    ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", ...args],
    { cwd, env, encoding: "utf8" },
  );
  assert.equal(res.error, undefined);
  assert.equal(res.status, 0, `git ${args.join(" ")} failed: ${res.stderr}`);
  return res.stdout.trim();
}

function writeFile(repo, rel, content, mode) {
  const abs = join(repo, rel);
  mkdirSync(dirname(abs), { recursive: true });
  writeFileSync(abs, content);
  if (mode !== undefined) chmodSync(abs, mode);
}

function lines(count, prefix = "line") {
  return (
    Array.from({ length: count }, (_, index) => `${prefix} ${index + 1}`).join("\n") + (count ? "\n" : "")
  );
}

function physicalLines(count, trailingNewline = true) {
  const body = Array.from({ length: count }, (_, index) => `physical ${index + 1}`).join("\n");
  return trailingNewline ? `${body}\n` : body;
}

function commit(repo, env, message) {
  git(repo, ["add", "-A"], env);
  git(repo, ["commit", "-q", "-m", message], env);
  return git(repo, ["rev-parse", "HEAD"], env);
}

function initRepo(baseFiles = { "README.md": "# Base\n" }) {
  const root = mkdtempSync(join(tmpdir(), "source-growth-"));
  const repo = join(root, "repo");
  mkdirSync(repo, { recursive: true });
  const env = isolatedGitEnv();
  git(repo, ["init", "-q", "-b", "main"], env);
  git(repo, ["config", "user.name", "Source Growth Test"], env);
  git(repo, ["config", "user.email", "source-growth@example.invalid"], env);
  git(repo, ["config", "commit.gpgsign", "false"], env);
  git(repo, ["config", "core.hooksPath", "/dev/null"], env);
  for (const [rel, value] of Object.entries(baseFiles)) {
    if (typeof value === "string") {
      writeFile(repo, rel, value);
    } else if (value.symlink !== undefined) {
      const abs = join(repo, rel);
      mkdirSync(dirname(abs), { recursive: true });
      symlinkSync(value.symlink, abs);
    } else {
      writeFile(repo, rel, value.content, value.mode);
    }
  }
  const base = commit(repo, env, "base");
  return {
    root,
    repo,
    env,
    base,
    cleanup() {
      rmSync(root, { recursive: true, force: true });
    },
  };
}

function runGrowth(repo, env, base) {
  const res = spawnSync(process.execPath, [SCRIPT_PATH, base], {
    cwd: repo,
    env,
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
  });
  assert.equal(res.error, undefined);
  return res;
}

function escapeWarningData(value) {
  return value.replaceAll("%", "%25").replaceAll("\r", "%0D").replaceAll("\n", "%0A");
}

function warningLine(path, before, after) {
  return `::warning::Source growth: ${escapeWarningData(path)}: ${before} -> ${after} lines (threshold 300)`;
}

function byPath(a, b) {
  return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
}

function expectWarnings(result, entries) {
  assert.equal(result.status, 0);
  const expected = [...entries]
    .sort(byPath)
    .map(([path, before, after]) => warningLine(path, before, after));
  assert.equal(result.stdout, expected.length === 0 ? "" : `${expected.join("\n")}\n`);
  assert.equal(result.stderr, "");
}

function findWorkflowStep(workflow, name) {
  const linesInFile = workflow.split(/\r?\n/);
  const start = linesInFile.findIndex((line) => line.trim() === `- name: ${name}`);
  assert.notEqual(start, -1, `workflow step not found: ${name}`);
  let end = start + 1;
  while (end < linesInFile.length && !/^\s{6}- /.test(linesInFile[end])) end += 1;
  return {
    start,
    end,
    lines: linesInFile.slice(start, end),
    text: linesInFile.slice(start, end).join("\n"),
  };
}

function workflowStepNames(workflow) {
  return [...workflow.matchAll(/^ {6}- name: (.+)$/gm)].map((match) => match[1]);
}

function installScriptCopy(repo) {
  const dest = join(repo, "scripts", "source-growth.mjs");
  mkdirSync(dirname(dest), { recursive: true });
  copyFileSync(SCRIPT_PATH, dest);
}

function runWorkflowGrowthStep(repo, baseSha) {
  const workflow = readFileSync(WORKFLOW_PATH, "utf8");
  const step = findWorkflowStep(workflow, "Source growth advisory");
  const match = /^\s*run: (.+)$/m.exec(step.text);
  assert.ok(match, "growth step has no single-line run command");
  const res = spawnSync("bash", ["-c", match[1]], {
    cwd: repo,
    env: isolatedGitEnv({ BASE_SHA: baseSha }),
    encoding: "utf8",
  });
  assert.equal(res.error, undefined);
  return res;
}

test("warns for a new source above 300 lines but not at exactly 300", () => {
  const fx = initRepo();
  try {
    writeFile(fx.repo, "src/at300.ts", lines(300));
    writeFile(fx.repo, "src/at301.ts", lines(301));
    commit(fx.repo, fx.env, "new files");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [["src/at301.ts", 0, 301]]);
  } finally {
    fx.cleanup();
  }
});

test("counts 300-line and unterminated 301-line versions of the same file", () => {
  const fx = initRepo({ "README.md": "# Base\n", "src/edge.ts": lines(300) });
  try {
    writeFile(fx.repo, "src/edge.ts", physicalLines(301, false));
    commit(fx.repo, fx.env, "unterminated final line");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [["src/edge.ts", 300, 301]]);
  } finally {
    fx.cleanup();
  }
});

test("warns when a source grows from 420 to 421 lines", () => {
  const fx = initRepo({ "README.md": "# Base\n", "src/grow.ts": lines(420) });
  try {
    writeFile(fx.repo, "src/grow.ts", lines(421));
    commit(fx.repo, fx.env, "grow");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [["src/grow.ts", 420, 421]]);
  } finally {
    fx.cleanup();
  }
});

test("stays silent when 420 lines change without growing", () => {
  const fx = initRepo({ "README.md": "# Base\n", "src/same.ts": lines(420, "base") });
  try {
    writeFile(fx.repo, "src/same.ts", lines(420, "changed"));
    commit(fx.repo, fx.env, "same size");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), []);
  } finally {
    fx.cleanup();
  }
});

test("stays silent when a large file shrinks to 401 lines", () => {
  const fx = initRepo({ "README.md": "# Base\n", "src/shrink.ts": lines(420) });
  try {
    writeFile(fx.repo, "src/shrink.ts", lines(401));
    commit(fx.repo, fx.env, "shrink");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), []);
  } finally {
    fx.cleanup();
  }
});

test("stays silent for deleted sources and docs-only changes", () => {
  const fx = initRepo({
    "README.md": "# Base\n",
    "src/deleted.ts": lines(420),
  });
  try {
    rmSync(join(fx.repo, "src/deleted.ts"));
    writeFile(fx.repo, "docs/guide.md", lines(500));
    writeFile(fx.repo, "README.md", lines(400));
    commit(fx.repo, fx.env, "delete and docs");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), []);
  } finally {
    fx.cleanup();
  }
});

test("uses the detected rename source for before counts with and without growth", () => {
  const fx = initRepo({ "README.md": "# Base\n", "src/old-name.ts": lines(310) });
  try {
    git(fx.repo, ["mv", "src/old-name.ts", "src/new-name.ts"], fx.env);
    commit(fx.repo, fx.env, "rename only");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), []);

    git(fx.repo, ["mv", "src/new-name.ts", "src/grown-name.ts"], fx.env);
    writeFile(fx.repo, "src/grown-name.ts", lines(311));
    commit(fx.repo, fx.env, "rename and grow");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [["src/grown-name.ts", 310, 311]]);
  } finally {
    fx.cleanup();
  }
});

test("treats an out-of-scope original as zero lines when it becomes a source", () => {
  const fx = initRepo({ "README.md": "# Base\n", "docs/notes.txt": lines(310) });
  try {
    mkdirSync(join(fx.repo, "src"), { recursive: true });
    git(fx.repo, ["mv", "docs/notes.txt", "src/notes.ts"], fx.env);
    commit(fx.repo, fx.env, "rename into scope");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [["src/notes.ts", 0, 310]]);
  } finally {
    fx.cleanup();
  }
});

test("counts an extensionless hook when it gains executable mode", () => {
  const fx = initRepo({
    "README.md": "# Base\n",
    "hooks/pre-commit": { content: lines(310), mode: 0o644 },
  });
  try {
    chmodSync(join(fx.repo, "hooks/pre-commit"), 0o755);
    commit(fx.repo, fx.env, "make hook executable");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [["hooks/pre-commit", 0, 310]]);
  } finally {
    fx.cleanup();
  }
});

test("includes tests, migrations and workflow YAML in source scope", () => {
  const fx = initRepo();
  try {
    writeFile(fx.repo, "src/feature.test.ts", lines(301));
    writeFile(fx.repo, "src/feature_test.go", lines(301));
    writeFile(fx.repo, "internal/migrations/0002_growth.sql", lines(301));
    writeFile(fx.repo, ".github/workflows/growth.yml", lines(301));
    writeFile(fx.repo, ".github/workflows/growth.yaml", lines(301));
    commit(fx.repo, fx.env, "source scope additions");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [
      [".github/workflows/growth.yaml", 0, 301],
      [".github/workflows/growth.yml", 0, 301],
      ["internal/migrations/0002_growth.sql", 0, 301],
      ["src/feature.test.ts", 0, 301],
      ["src/feature_test.go", 0, 301],
    ]);
  } finally {
    fx.cleanup();
  }
});

test("excludes root vendor/build directories, design-system CSS, and source symlinks", () => {
  const fx = initRepo();
  try {
    for (const excluded of [
      "web/dist/bundle.js",
      "node_modules/pkg/index.js",
      "vendor/lib.go",
      "dist/out.js",
      "build/out.js",
      "coverage/report.js",
      ".next/server.js",
      "src/styles/ds/tokens.css",
    ]) {
      writeFile(fx.repo, excluded, lines(400));
    }
    writeFile(fx.repo, "src/styles/ds/index.ts", lines(301));
    writeFile(fx.repo, "src/app/main.css", lines(301));
    writeFile(fx.root, "outside-target.ts", lines(400));
    symlinkSync("../../outside-target.ts", join(fx.repo, "src", "link.ts"));
    commit(fx.repo, fx.env, "exclusions");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [
      ["src/app/main.css", 0, 301],
      ["src/styles/ds/index.ts", 0, 301],
    ]);
  } finally {
    fx.cleanup();
  }
});

test("escapes an unusual path so it cannot emit another workflow command", () => {
  const fx = initRepo();
  try {
    const unusual = "src/odd%dir/line\nwith\rpercent%::error::name.ts";
    writeFile(fx.repo, unusual, lines(301));
    commit(fx.repo, fx.env, "unusual path");
    const result = runGrowth(fx.repo, fx.env, fx.base);
    expectWarnings(result, [[unusual, 0, 301]]);
    assert.equal(result.stdout, `${warningLine(unusual, 0, 301)}\n`);
    assert.equal(result.stdout.split("\n").length, 2);
    assert.ok(!result.stdout.includes("\r"));
  } finally {
    fx.cleanup();
  }
});

test("ignores dirty worktree contents and untracked source files", () => {
  const fx = initRepo({ "README.md": "# Base\n", "src/dirty.ts": lines(280) });
  try {
    writeFile(fx.repo, "src/dirty.ts", lines(301));
    commit(fx.repo, fx.env, "committed growth");
    writeFile(fx.repo, "src/dirty.ts", lines(500));
    writeFile(fx.repo, "src/untracked.ts", lines(400));
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [["src/dirty.ts", 280, 301]]);
  } finally {
    fx.cleanup();
  }
});

test("verifies a real merge with independent additions totaling 301 against its base", () => {
  const baseLines = Array.from({ length: 20 }, (_, index) => `base ${index + 1}`);
  const fx = initRepo({
    "README.md": "# Base\n",
    "src/shared.ts": `${baseLines.join("\n")}\n`,
  });
  try {
    git(fx.repo, ["checkout", "-q", "-b", "left"], fx.env);
    writeFile(
      fx.repo,
      "src/shared.ts",
      [
        ...baseLines.slice(0, 2),
        ...Array.from({ length: 150 }, (_, index) => `left ${index + 1}`),
        ...baseLines.slice(2),
      ].join("\n") + "\n",
    );
    commit(fx.repo, fx.env, "left additions");

    git(fx.repo, ["checkout", "-q", "-b", "right", fx.base], fx.env);
    writeFile(
      fx.repo,
      "src/shared.ts",
      [
        ...baseLines.slice(0, 18),
        ...Array.from({ length: 151 }, (_, index) => `right ${index + 1}`),
        ...baseLines.slice(18),
      ].join("\n") + "\n",
    );
    commit(fx.repo, fx.env, "right additions");

    git(fx.repo, ["checkout", "-q", "left"], fx.env);
    git(fx.repo, ["merge", "--no-ff", "-m", "merge right", "right"], fx.env);
    const mergeHead = git(fx.repo, ["rev-parse", "HEAD"], fx.env);
    assert.equal(git(fx.repo, ["diff", "--numstat", fx.base, mergeHead], fx.env), "301\t0\tsrc/shared.ts");
    expectWarnings(runGrowth(fx.repo, fx.env, fx.base), [["src/shared.ts", 20, 321]]);
  } finally {
    fx.cleanup();
  }
});

test("treats invalid, missing, or unrelated bases as unavailable comparisons", () => {
  const fx = initRepo();
  try {
    git(fx.repo, ["checkout", "-q", "-b", "unrelated", fx.base], fx.env);
    writeFile(fx.repo, "src/unrelated.ts", lines(10));
    const unrelated = commit(fx.repo, fx.env, "unrelated commit");

    git(fx.repo, ["checkout", "-q", "main"], fx.env);
    writeFile(fx.repo, "src/head.ts", lines(301));
    commit(fx.repo, fx.env, "head work");

    for (const base of ["not-a-sha", "A".repeat(40), "a".repeat(39), "0".repeat(40), unrelated]) {
      const result = runGrowth(fx.repo, fx.env, base);
      assert.equal(result.status, 1);
      assert.equal(result.stdout, "");
      assert.equal(result.stderr, UNAVAILABLE);
    }
  } finally {
    fx.cleanup();
  }
});

test("CI workflow places one unconditional growth step between Node and Enable pnpm", () => {
  const workflow = readFileSync(WORKFLOW_PATH, "utf8");
  const names = workflowStepNames(workflow);
  const nodeIndex = names.indexOf("Node");
  const growthIndex = names.indexOf("Source growth advisory");
  const pnpmIndex = names.indexOf("Enable pnpm");
  assert.ok(nodeIndex >= 0);
  assert.equal(growthIndex, nodeIndex + 1);
  assert.equal(pnpmIndex, growthIndex + 1);
  assert.equal(names.filter((name) => name === "Source growth advisory").length, 1);

  const step = findWorkflowStep(workflow, "Source growth advisory");
  assert.ok(!/^\s+if:/m.test(step.text));
  assert.ok(step.text.includes("BASE_SHA: ${{ github.event.pull_request.base.sha }}"));
  assert.ok(
    step.text.includes(
      'run: node scripts/source-growth.mjs "$BASE_SHA" || echo "::warning::Source growth comparison unavailable"',
    ),
  );
  assert.ok(!step.text.includes("origin/"));
});

test("CI workflow growth step is silent for docs-only changes with shell exit zero", () => {
  const fx = initRepo();
  try {
    writeFile(fx.repo, "docs/guide.md", lines(400));
    commit(fx.repo, fx.env, "docs only");
    installScriptCopy(fx.repo);
    const result = runWorkflowGrowthStep(fx.repo, fx.base);
    assert.equal(result.status, 0);
    assert.equal(result.stdout, "");
    assert.equal(result.stderr, "");
  } finally {
    fx.cleanup();
  }
});

test("CI workflow growth step warns on growth and still exits zero", () => {
  const fx = initRepo();
  try {
    writeFile(fx.repo, "src/grow.ts", lines(301));
    commit(fx.repo, fx.env, "grow source");
    installScriptCopy(fx.repo);
    const result = runWorkflowGrowthStep(fx.repo, fx.base);
    assert.equal(result.status, 0);
    assert.equal(result.stdout, `${warningLine("src/grow.ts", 0, 301)}\n`);
    assert.equal(result.stderr, "");
  } finally {
    fx.cleanup();
  }
});

test("CI workflow growth step warns and exits zero when comparison is unavailable", () => {
  const fx = initRepo();
  try {
    installScriptCopy(fx.repo);
    const result = runWorkflowGrowthStep(fx.repo, "not-a-base-sha");
    assert.equal(result.status, 0);
    assert.equal(result.stdout, "::warning::Source growth comparison unavailable\n");
    assert.equal(result.stderr, UNAVAILABLE);
  } finally {
    fx.cleanup();
  }
});
