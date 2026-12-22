import { describe, expect, it } from "vitest";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));

type PackageJSON = { scripts?: Record<string, string> };

const pkg = JSON.parse(readFileSync(join(REPO_ROOT, "package.json"), "utf8")) as PackageJSON;
const verifyScript = pkg.scripts?.verify as string;
const buildScript = pkg.scripts?.["verify:build"] as string;

type StubResponse = { code?: number; stdout?: string; stderr?: string };

type StubConfig = {
  absentGofmt?: boolean;
  absentLinter?: boolean;
  gofmt?: StubResponse;
  lintVersion?: StubResponse;
  lintRun?: StubResponse;
  goVet?: StubResponse;
  goTest?: StubResponse;
  tsc?: StubResponse;
  pnpmTest?: StubResponse;
  buildWeb?: StubResponse;
  taggedTest?: StubResponse;
  goBuild?: StubResponse;
};

type RunOutcome = {
  status: number | null;
  stdout: string;
  stderr: string;
  calls: string[];
};

const VERIFY_CALLS = [
  "gofmt -l cmd internal workflow",
  "golangci-lint version --short",
  "golangci-lint run ./...",
  "go vet ./... [CGO_ENABLED=unset]",
  "go test -race ./... [CGO_ENABLED=unset]",
  "pnpm exec tsc --noEmit",
  "pnpm test",
];

const BUILD_CALLS = [
  "pnpm build:web:embed",
  "go test -tags embedweb -race ./cmd/jaxos [CGO_ENABLED=unset]",
  "go build -tags embedweb -o /dev/null ./cmd/jaxos [CGO_ENABLED=0]",
];

function shQuote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`;
}

function emit(response: StubResponse | undefined): string {
  const resolved = response ?? { code: 0 };
  const lines: string[] = [];
  if (resolved.stdout) lines.push(`printf '%s' ${shQuote(resolved.stdout)}`);
  if (resolved.stderr) lines.push(`printf '%s' ${shQuote(resolved.stderr)} >&2`);
  lines.push(`exit ${resolved.code ?? 0}`);
  return lines.join("\n");
}

function logger(name: string, includeCgo = false): string {
  const lines = [
    "{",
    `  printf '%s' ${shQuote(name)}`,
    `  for arg in "$@"; do printf ' %s' "$arg"; done`,
  ];
  if (includeCgo) lines.push(`  printf ' [CGO_ENABLED=%s]' "\${CGO_ENABLED-unset}"`);
  lines.push(`  printf '\\n'`, `} >> "$VERIFY_LOG"`);
  return lines.join("\n");
}

function writeStub(bin: string, name: string, body: string): void {
  const path = join(bin, name);
  writeFileSync(path, `#!/bin/sh\n${body}\n`);
  chmodSync(path, 0o755);
}

function runWithStubs(script: string, config: StubConfig = {}): RunOutcome {
  expect(typeof script).toBe("string");
  expect(script.length).toBeGreaterThan(0);
  const dir = mkdtempSync(join(tmpdir(), "jax-verify-test-"));
  try {
    const bin = join(dir, "bin");
    mkdirSync(bin, { recursive: true });
    const log = join(dir, "calls.log");
    writeFileSync(log, "");
    symlinkSync("/bin/sh", join(bin, "sh"));

    if (!config.absentGofmt) {
      writeStub(bin, "gofmt", [logger("gofmt"), emit(config.gofmt)].join("\n"));
    }
    if (!config.absentLinter) {
      writeStub(
        bin,
        "golangci-lint",
        [
          logger("golangci-lint"),
          'if [ "${1-}" = "version" ]; then',
          emit(config.lintVersion ?? { code: 0, stdout: "2.15.0\n" }),
          "else",
          emit(config.lintRun),
          "fi",
        ].join("\n"),
      );
    }
    writeStub(
      bin,
      "go",
      [
        logger("go", true),
        'case " $* " in',
        '  *" -tags embedweb -race "*)',
        emit(config.taggedTest),
        "    ;;",
        '  *" test -race "*)',
        emit(config.goTest),
        "    ;;",
        '  *" vet "*)',
        emit(config.goVet),
        "    ;;",
        '  *" build "*)',
        emit(config.goBuild),
        "    ;;",
        "  *)",
        "    exit 0",
        "    ;;",
        "esac",
      ].join("\n"),
    );
    writeStub(
      bin,
      "pnpm",
      [
        logger("pnpm"),
        'case "$*" in',
        '  "build:web:embed")',
        emit(config.buildWeb),
        "    ;;",
        '  "exec tsc --noEmit")',
        emit(config.tsc),
        "    ;;",
        '  "test")',
        emit(config.pnpmTest),
        "    ;;",
        "  *)",
        '    printf \'unexpected pnpm call: %s\\n\' "$*" >&2',
        "    exit 127",
        "    ;;",
        "esac",
      ].join("\n"),
    );

    const result = spawnSync("/bin/sh", ["-c", script], {
      cwd: REPO_ROOT,
      encoding: "utf8",
      env: { PATH: bin, VERIFY_LOG: log },
    });
    const calls = readFileSync(log, "utf8")
      .split("\n")
      .filter((line) => line !== "");
    return {
      status: result.status,
      stdout: result.stdout ?? "",
      stderr: result.stderr ?? "",
      calls,
    };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

type FailureCase = {
  name: string;
  config: StubConfig;
  failedIndex: number;
  missingExecutable?: boolean;
  diagnostic: string;
};

describe("project verification commands", () => {
  it("runs the ordered verify sequence with the pinned linter and exits zero", () => {
    const result = runWithStubs(verifyScript);
    expect(result.status).toBe(0);
    expect(result.calls).toEqual(VERIFY_CALLS);
  });

  it("runs the ordered build sequence with CGO_ENABLED=0 and exits zero", () => {
    const result = runWithStubs(buildScript);
    expect(result.status).toBe(0);
    expect(result.calls).toEqual(BUILD_CALLS);
  });

  const verifyFailures: FailureCase[] = [
    {
      name: "zero-exit formatter listing an unformatted path",
      config: { gofmt: { code: 0, stdout: "internal/bad.go\n" } },
      failedIndex: 0,
      diagnostic: "internal/bad.go",
    },
    {
      name: "formatter error",
      config: { gofmt: { code: 2, stderr: "gofmt parse error\n" } },
      failedIndex: 0,
      diagnostic: "gofmt parse error",
    },
    {
      name: "absent linter",
      config: { absentLinter: true },
      failedIndex: 1,
      missingExecutable: true,
      diagnostic: "2.15.0",
    },
    {
      name: "failed version query",
      config: { lintVersion: { code: 1, stderr: "version query failed\n" } },
      failedIndex: 1,
      diagnostic: "version query failed",
    },
    {
      name: "different linter version",
      config: { lintVersion: { code: 0, stdout: "2.14.0\n" } },
      failedIndex: 1,
      diagnostic: "2.15.0",
    },
    {
      name: "lint violation",
      config: { lintRun: { code: 1, stdout: "internal/x.go:1: lint violation\n" } },
      failedIndex: 2,
      diagnostic: "lint violation",
    },
    {
      name: "vet failure",
      config: { goVet: { code: 1, stderr: "vet diagnostic\n" } },
      failedIndex: 3,
      diagnostic: "vet diagnostic",
    },
    {
      name: "Go test failure",
      config: { goTest: { code: 1, stderr: "go test diagnostic\n" } },
      failedIndex: 4,
      diagnostic: "go test diagnostic",
    },
    {
      name: "typecheck failure",
      config: { tsc: { code: 1, stderr: "typecheck diagnostic\n" } },
      failedIndex: 5,
      diagnostic: "typecheck diagnostic",
    },
    {
      name: "frontend test failure",
      config: { pnpmTest: { code: 1, stderr: "frontend test diagnostic\n" } },
      failedIndex: 6,
      diagnostic: "frontend test diagnostic",
    },
  ];

  it.each(verifyFailures)(
    "fails verify on $name without later calls",
    ({ config, failedIndex, missingExecutable, diagnostic }) => {
      const result = runWithStubs(verifyScript, config);
      expect(result.status).not.toBeNull();
      expect(result.status).not.toBe(0);
      expect(result.calls).toEqual(
        VERIFY_CALLS.slice(0, missingExecutable ? failedIndex : failedIndex + 1),
      );
      expect(`${result.stdout}${result.stderr}`).toContain(diagnostic);
    },
  );

  const buildFailures: FailureCase[] = [
    {
      name: "web staging failure",
      config: { buildWeb: { code: 1, stderr: "step pnpm build:web:embed failed\n" } },
      failedIndex: 0,
      diagnostic: "step pnpm build:web:embed failed",
    },
    {
      name: "tagged test failure",
      config: { taggedTest: { code: 1, stderr: "step embedweb tests failed\n" } },
      failedIndex: 1,
      diagnostic: "step embedweb tests failed",
    },
    {
      name: "compiler failure",
      config: { goBuild: { code: 1, stderr: "step go build failed\n" } },
      failedIndex: 2,
      diagnostic: "step go build failed",
    },
  ];

  it.each(buildFailures)(
    "fails build on $name without later calls and preserves stderr",
    ({ config, failedIndex, diagnostic }) => {
      const result = runWithStubs(buildScript, config);
      expect(result.status).not.toBeNull();
      expect(result.status).not.toBe(0);
      expect(result.calls).toEqual(BUILD_CALLS.slice(0, failedIndex + 1));
      expect(result.stderr).toContain(diagnostic);
    },
  );
});

describe("CI Go lint pin", () => {
  const ci = readFileSync(join(REPO_ROOT, ".github/workflows/ci.yml"), "utf8");

  it("pins the Go lint action to v2.15.0", () => {
    const match = /uses:\s*golangci\/golangci-lint-action@v7\n\s+with:\n\s+version:\s*(\S+)/.exec(ci);
    expect(match?.[1]).toBe("v2.15.0");
    expect(ci).not.toContain("version: latest");
  });

  it("keeps unrelated CI steps independent", () => {
    expect(ci).toContain("pnpm exec vitest run src/messages.test.ts");
    expect(ci).toContain("go test -tags embedweb -race ./cmd/jaxos");
    expect(ci).toContain("CGO_ENABLED=0 go build -tags embedweb -o /tmp/jaxos ./cmd/jaxos");
    expect(ci).toContain("go run golang.org/x/vuln/cmd/govulncheck@latest ./...");
  });
});
