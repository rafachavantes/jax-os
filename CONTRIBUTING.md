# Contributing

Thanks for wanting to contribute. Jax OS is a personal, single-owner project;
this file tells you how a change gets through review without guessing.

## Local checks

CI is deliberately lean: it type-checks, runs the static repo checks
(`src/messages.test.ts`, `src/hex-scope.test.ts`, `src/oss-copy.test.ts`,
`src/oss-docs.test.ts`, `src/types/no-server-imports.test.ts`), formats/vets/lints
the Go code, builds the embedded single binary, and runs `govulncheck`. Before
opening a PR, run the full suite locally too — it includes integration tests
that need the agent CLIs and a real home directory, which a clean CI runner does
not have:

```bash
pnpm exec tsc --noEmit
pnpm exec vitest run src/messages.test.ts src/hex-scope.test.ts src/oss-copy.test.ts src/oss-docs.test.ts src/types/no-server-imports.test.ts
pnpm test
pnpm build:web:embed
gofmt -l cmd internal workflow
go vet ./...
go test -race ./...
go test -tags embedweb -race ./cmd/jaxos
golangci-lint run
CGO_ENABLED=0 go build -tags embedweb ./cmd/jaxos
go run golang.org/x/vuln/cmd/govulncheck@latest ./...
```

## Local frontend development

`pnpm dev` serves the Vite frontend at **`http://127.0.0.1:5173`** and proxies
`/api` to `http://127.0.0.1:3101` by default (a separate dev Go backend). To
target an installed `jaxos.service` on port `3100` instead, run:

```bash
JAXOS_API_URL=http://127.0.0.1:3100 pnpm dev
```

The browser still opens `http://127.0.0.1:5173`.

## Commit hook

`.githooks/commit-msg` rejects `Co-Authored-By:` trailers. It only runs when
`core.hooksPath` points at `.githooks` — local git config a fresh clone never
inherits, so do not count on the hook firing for you. The real enforcement
point for a pull request is CI's own no-`Co-Authored-By` step in
`.github/workflows/ci.yml`, which checks every commit the PR adds.

## Opening a PR

An ordinary fork PR is enough. No `jaxflow` run, and no paid model call, is
ever a prerequisite for contributing: CI plus a human review is the whole
path.

## How an external PR is reviewed

`jaxflow review --diff` takes a build `run_id` — `jaxflow review --help` says
it plainly: "RUN ID of a finished 'jaxflow build' whose diff to review -- NOT
a path and NOT a branch name". A fork PR was never built through `jaxflow`, so
there is no `run_id` for it. The maintainer reviews it as an ordinary human
code review, or — at the maintainer's own choice — runs a manual
companion-script pass per the project's bypass rule. Do not expect `--diff` to
work on a bare branch name.

## CLI layout

The `jaxos` binary is one Go program: `cmd/jaxos/` holds the thin command
entry points, and the work lives in `internal/httpapi/` (HTTP API routes and
embedded SPA serving), `internal/setup/` (`jaxos setup`, `jaxos uninstall`),
`internal/jinit/` (`jaxos init`), `internal/flow/` (dispatch, review, merge, record,
ledger, worker), `internal/hook/` (harness hook translation), `internal/workflow/`
(native session and webhook ingress), and `internal/db/` (SQLite state). It
also responds to the `jaxflow`, `jaxflow-hook` and `jax-init` names. Run
`jaxos flow --help` (or the installed `jaxflow` shim) for the authoritative
command list — read it there instead of trusting a copy that can drift.
