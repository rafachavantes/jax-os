# AGENTS.md — <PROJECT NAME>

<!-- TEMPLATE. Copy to <repo>/AGENTS.md, fill every <PLACEHOLDER>, delete the presets you
     did not choose and every HTML comment. Keep it lean: rules, not prose. English only.
     CLAUDE.md contains exactly one line: `@AGENTS.md`. Both files, `.local/`, and
     `.jax-os/` are gitignored. -->

Single source of project context for AI agents. Universal rules only — role-specific
rules (builder / reviewer / merge) live in the workflow contracts. Builder/reviewer
contracts are injected per run; the merge contract is injected only after the owner's
explicit merge approval.

## What this is

<ONE PARAGRAPH: what the product does, who it is for, current stage.>

## Stack

- <Framework + version, language, package manager>
- <Backend / DB / auth>
- <Hosting / deploy target>
- <Key libs worth naming>

## Commands

- Install: `<cmd>`
- Dev: `<cmd>`
- Test: `<cmd>`
- Build: `<cmd>`
- Lint/typecheck: `<cmd>`
- Verify (Git projects only; omit for `direct`): `<cmd>` — required lint, formatting
  checks, type checks and tests together

## Layout

- `src/` — <what lives where, one line per top-level dir that matters>
- `.local/` — ALL non-code project memory, gitignored: `docs/specs/`, `docs/plans/`,
  `reports/` (workflow run reports), `scratch/` (per-run temp, auto-deleted), `handoff.md`
  (session summary — last session only, always overwritten).
- `.jax-os/status.md` — Jax OS dashboard card (gitignored). Schema: see
  `workflow/contracts/status-report-contract.md` in jax-os.

## Project conventions

<!-- These fields only override the named Jax defaults. Omit one and the default applies;
     every other guarantee stays binding. They are prose for the tech lead and builder,
     not templates or regexes. -->

- Commit convention: imperative subjects with `feat:`/`fix:`/`docs:` prefixes — e.g.
  `feat: add checkout retry`.
- PR title convention: `No additional rule` — e.g. `feat: add checkout retry`. Production
  promotions keep the fixed `Release: <target> promotion <date>` format.
- Implementation branch convention: `feat/<phase>` — e.g. `feat/checkout-retry`.

A `single-branch` preset may set `Merge method` (`merge` or `squash`; default `merge`). Other
local presets cannot set it. PR presets retain `Merge method` (`merge`, `squash`, `rebase`, or
`auto`) and `Merge subject` (`default`, `pr-title`, or `phase`). Local `Merge subject`
(`default` or `phase`) is unchanged: `phase` appends ` (merge <branch>)` to the validated
subject locally, while a PR delivery passes the exact phase text. `release/*` production
promotions always keep the legacy `--merge` format and generated
`feat: <phase> (merge release/...)` subject, regardless of these fields.

## Deploy policy  <!-- CHOOSE ONE PRESET, DELETE THE OTHERS -->

**Preset: `single-branch`** — trunk-based development: only `main`, local merge and push.
- Base branch: `main` (default). `main` is the only PERSISTENT branch.
- Merge method: `merge`
- Squash is optional for this preset; it keeps source commits unchanged and records their
  approved full SHA in the delivery commit body.
- Implementation runs use temporary branches following the Implementation branch
  convention above (default `feat/<phase>`) from the base.
- Delivery target: `main`, merged and pushed per `merge-contract.md` after the owner's merge
  approval.
- Create `staging` when the project first ships to real users; then switch preset to
  `dual-branch` or `dual-branch-pr`.
- Verification deployment target: none.

**Preset: `single-branch-pr`** — GitHub Flow: only `main`, feature PR with CI required.
- Base branch: `main` (default). `main` is the only PERSISTENT branch.
- Delivery target: `main` (feature-branch PR against `main`); executor and gate per
  `merge-contract.md`.
- Merge method: `merge`
- Merge subject: `default`
- Implementation runs use temporary branches following the Implementation branch
  convention above (default `feat/<phase>`) from the base.
- Never commit directly to `main`.
- Delivery per feature: `jaxflow pr open` right after a diff review passes (or after an
  eligible standalone short-path branch's checks and self-review), then the owner's
  merge approval, then `jaxflow merge` — merges on GitHub, no local merge, no manual
  `gh` command. No release step: the merged PR is the delivery. Standalone short-path
  work needs explicit owner approval on its pinned head and is never covered by an
  autonomous mission exception.
- "CI required" is a ONE-TIME per-repo GitHub setting (branch protection); jaxflow neither sets nor
  checks it. Run once with `<target>` = `main`; `<ci-check>` is the CI job id (the check context)
  and must be renamed together with the job:
  ```
  gh api -X PUT repos/<owner>/<repo>/branches/<target>/protection --input - <<'JSON'
  {"required_status_checks":{"strict":false,"contexts":["<ci-check>"]},
   "enforce_admins":true,"required_pull_request_reviews":null,"restrictions":null}
  JSON
  ```
- Verification deployment target: none.

**Preset: `dual-branch`** — environment branches: `staging` + `main`, local merge into `staging`.
- Base branch: `staging` (default). Delivery target: `staging`, merged and pushed per
  `merge-contract.md` after the owner's merge approval.
- Implementation runs use temporary branches following the Implementation branch
  convention above (default `feat/<phase>`) from the base.
- `staging → main` promotion only under a distinct, explicit promotion approval from the owner,
  executed by the tech lead — never implied by a phase merge approval.
- Verification deployment target: none.

**Preset: `dual-branch-pr`** — GitLab Flow with PRs: `staging` + `main`, feature PR into `staging`.
- Base branch: `staging` (default). Delivery target: feature-branch PR against
  `staging`; executor and gate per `merge-contract.md`.
- Production target: `main`.
- Merge method: `merge`
- Merge subject: `default`
- Implementation runs use temporary branches following the Implementation branch
  convention above (default `feat/<phase>`) from the base.
- Never commit directly to `staging` or `main`.
- Delivery per feature: `jaxflow pr open` right after a diff review passes (or after an
  eligible standalone short-path branch's checks and self-review), then the owner's
  merge approval, then `jaxflow merge` — merges on GitHub, no local merge, no manual
  `gh` command. Standalone short-path work needs explicit owner approval on its pinned
  head and is never covered by an autonomous mission exception.
- `staging → main` promotion: `jaxflow release` cuts and opens the promotion PR; a SEPARATE,
  explicit approval from the owner gates its own `jaxflow merge`. Any other production deploy:
  the owner only, separate gate.
- "CI required" is a ONE-TIME per-repo GitHub setting (branch protection); jaxflow neither sets nor
  checks it. Run it twice, once with `<target>` = `staging` and once with `<target>` = `main`;
  `<ci-check>` is the CI job id (the check context) and must be renamed together with the job:
  ```
  gh api -X PUT repos/<owner>/<repo>/branches/<target>/protection --input - <<'JSON'
  {"required_status_checks":{"strict":false,"contexts":["<ci-check>"]},
   "enforce_admins":true,"required_pull_request_reviews":null,"restrictions":null}
  JSON
  ```
- Verification deployment target: none.

**Preset: `direct`** — external-platform or direct-execution project (with optional local Git or `--no-git`).
- Profile: `<name>`  <!-- OPTIONAL: remove if unused; resolved at load time from $JAXOS_HOME/profiles/<name>.md (default ~/.jax-os) -->
- Authorized non-production environment / branch: `<env-or-branch>`.
- Execution follows `workflow/contracts/direct-workflow-contract.md` (no `jaxflow build`, worktree, or Git merge pipeline).
- Production / Live deploy gate: ALWAYS requires explicit owner approval separate from dev/test work.
- Tracking: record progress, verification evidence, pending items, and outcomes via `jaxflow record`; rewrite `.local/handoff.md` at session end.

## Threat model  <!-- CHOOSE ONE MODE -->
mode: internal-single-user
<!-- internal-single-user: a single user on a VPS behind Tailscale. Only the owner or the
     agents he dispatched write files and the DB. A hostile local process is OUT of scope.
     Path traversal, symlink escape outside the allowlist and secret leaks stay IN scope.
     public-app: anything reached by users you do not control (app with sign-ups, public
     API). Full scope: the whole OWASP surface. -->

## Verification policy  <!-- CHOOSE ONE DEFAULT; the phase handoff may override -->

- `owner-verifies` — after completing the handoff's named Verify/Build commands, the
  builder runs no additional verification command; the owner checks by hand.
  — `owner-verifies` (legacy `rafa-verifies` is still accepted) is this workflow's fixed name for "the owner verifies by hand,"
  independent of who the owner is.
- `agent-verify: <Playwright | agent browser | curl smoke | …>` — the builder runs the
  named check and pastes evidence in the report.
- `agent-deploy-verify: target=<Verification deployment target>; check=<check>` — ONLY
  when the selected preset's Verification deployment target is a concrete, non-`none`
  DEV/TEST target; `target=none` is invalid and never deploys;
  the builder deploys there for verification only, then runs the named check.

## Rules (hard)

1. <PROJECT-SPECIFIC HARD RULE — e.g. "never bind 0.0.0.0", "RLS on every table">
2. <…>

## Persistent tech-lead session end

Does not apply to one-shot builder or reviewer runs. REWRITE `.local/handoff.md`:
what closed, what is open, the exact next step. Last session only — overwrite, do
not append.

## Do NOT

- <top 3–5 project-specific traps, one line each>
