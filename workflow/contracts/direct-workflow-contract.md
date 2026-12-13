# Direct Workflow Contract

Applies to projects declaring `**Preset: `direct`**` as the SOLE active preset under
`## Deploy policy` in `AGENTS.md`, with or without a local `.git` repository. The
responsible agent inspects, implements, and verifies changes directly in the project's
authorized environment instead of the Git builder/worktree pipeline in
`merge-contract.md`.

## Execution

- Work directly in the authorized non-production environment/branch using the project's
  declared tools. A `direct` project with its own `.git` repository may keep using it for
  local history; it does not trigger `jaxflow build`, worktree reservations, or Git merges
  for platform-native changes.
- When `AGENTS.md` declares `- Profile: `<name>``, resolve `<name>` against
  `$JAXOS_HOME/profiles/<name>.md` (default `~/.jax-os/profiles/<name>.md`). Enforce the
  name token `^[a-z0-9]+(?:-[a-z0-9]+)*$` (1–64 chars) and strict containment: resolve
  `$JAXOS_HOME` first, verify `<realJaxosHome>/profiles` resolves strictly inside
  `<realJaxosHome>` (refusing when `profiles/` points to `$JAXOS_HOME` itself or escapes
  it), then verify `<realProfiles>/<name>.md` resolves strictly inside `<realProfiles>` as
  a regular file. Never bake a home path into `AGENTS.md`.
- No Git ceremony: do not require Git branches, worktrees, `jaxflow build`, Git merges, or
  default cold reviews (`jaxflow review --diff`) for platform-native changes.

## Documentation and review, proportional to risk

- Simple changes need only an objective, the planned change, and a verification plan.
- Detailed specs/plans — and the optional document reviews `jaxflow review --spec` /
  `jaxflow review --plan`, which also work on non-Git `direct` projects — are used when
  resolving real design decisions.
- Companion/own code (extensions, scripts, external services): apply tests and review
  proportional to size and risk without forcing the full Git builder pipeline on minor
  scripts/extensions. A standalone external code repository uses its own Git preset.
- Verify behavior with the platform's diagnostics, browser, data, workflows, and logs.

## Gates

- Production / Live publishing or deploying ALWAYS requires the owner's explicit
  approval, separate from dev/test/branch work. Never fabricate an approval.

## Honest tracking

- Record progress, verification evidence, pending items, and outcomes with
  `jaxflow record`, and rewrite `.local/handoff.md` at session end.
- Never fabricate a `jaxflow build` event or a `merge-approved` event.
- `jaxflow record` is a synchronous writer only: it never touches the run ledger, the
  merge ledger, Git refs, worktrees, or commits.
