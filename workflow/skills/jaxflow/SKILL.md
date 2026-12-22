---
name: jaxflow
description: Use when the tech lead needs to dispatch a cold review (spec, plan or a build's diff), dispatch a builder, merge an approved branch, or check on/read the result of/cancel a run already going. Trigger any time you would otherwise ask a human to run one of those by hand.
---

# jaxflow

One command dispatches every review, build and merge, and reads the outcome back. Never
call a reviewer or builder runtime (`codex`, `claude`, `agy`, `opencode`) directly — always go
through `jaxflow`.

## Applies to every dispatch

`review`, `build` and `merge` share the rules below. `status`, `result` and `cancel` read
the run ledger only — they need no git repo, no caller identity, and touch no status file.
`record` is a synchronous, non-ledger command for `Preset: direct` projects: it needs no
caller identity and writes `.local/reports/` plus the project's `.jax-os/status.md`.

- **Run it from inside a git repo.** Anywhere else refuses `not-a-git-toplevel`. The two
  exceptions are `review --spec|--plan` and `record` on a non-Git `Preset: direct`
  project: both run from the project root (still inside the allowlist, with no `.git` on
  the directory or any ancestor). `build`, `review --diff`, `pr open`, `release`, and
  `merge` refuse `preset-not-git` on every `direct` project, with or without `.git`.
- **Caller identity.** jaxflow reads `CLAUDECODE` / `CODEX_THREAD_ID` /
  `ANTIGRAVITY_AGENT` (or `ANTIGRAVITY_CONVERSATION_ID`) from the environment to know
  which tech lead is calling. `--from claude|codex|agy` is REQUIRED whenever MORE THAN ONE
  marker is set (the nested case — a Codex session dispatched from inside Claude Code
  inherits both markers) or NONE is; otherwise it refuses `caller-unknown`. The named side
  also needs its session-id variable set (`CLAUDE_CODE_SESSION_ID` for claude,
  `CODEX_THREAD_ID` for codex, `ANTIGRAVITY_CONVERSATION_ID` for agy) or it refuses
  `caller-session-missing`; `agy`'s value must be a UUID or it refuses
  `caller-session-invalid` before anything is created. `CLAUDECODE=1` only marks the
  environment; `CLAUDE_CODE_SESSION_ID` carries the id recorded as the run's
  `caller_session`. On the Codex side `CODEX_THREAD_ID` does both jobs. On the Antigravity
  side `ANTIGRAVITY_AGENT` marks the environment and `ANTIGRAVITY_CONVERSATION_ID`
  carries the id.
- **`--phase` on `review`/`build` is a token**, not a title: `[A-Za-z0-9._-]`, 1–64 chars,
  no spaces. Anything else refuses `malformed phase`. (`merge --phase` is the opposite — a
  free-text commit subject; see that section.)
- **The callback line.** Codex callers receive it through native `codex queue` on the
  captured canonical `caller_session`, whether or not a pane was recorded. Claude callers
  receive it through a native `asyncRewake` hook — no tmux pane needed — which wakes the
  originating session and delivers the line on the hook's stderr, wrapped in Claude
  Code's own "Stop hook feedback/blocking error" text; delivery needs the one-time
  `claude-callback` hook installed in `~/.claude/settings.json` (a missing hook prints
  one dispatch-time warning, never blocks dispatch) and the originating session still
  running from dispatch until the run finishes — exiting the session kills its watcher
  immediately, so that notice is lost; a run longer than ~4h gets a "watcher expired"
  wake instead. `status`/`result` is the fallback either way. `--no-callback`
  suppresses both routes. Queue needs an installed CLI that supports that command and an
  accessible existing session; acceptance does not prove receipt. Delivery failure is
  best-effort (worker stderr, then `status`/`result`) with no retry or fallback.
  Antigravity callers register their live language-server endpoint in `jaxos.service` RAM
  over a private Unix domain socket (`$JAXOS_HOME/agy-callback.sock`) at dispatch time; on
  finish, `jaxflow` delivers the `[JAXFLOW] ...` line directly into the originating session
  via `agy agentapi send-message` so it wakes immediately without background `jaxflow wait`
  or polling. Whenever direct delivery is unavailable or fails (for example after a
  `jaxos.service` restart or when resuming the same conversation UUID via `agy -r` /
  `agy -c`), `jaxflow` falls back to the `.line` drop, which drains automatically on the
  next turn via the `PreInvocation` (`agy-userprompt`) hook when the conversation UUID is
  preserved. If you open a brand-new conversation instead, use `jaxflow wait <run_id>` (or
  `jaxflow status` / `jaxflow result <run_id>`) directly — `wait` also recovers from the
  ledger's `run-finished` row and pending-delivery spool.
- **`.jax-os/status.md`** is rewritten as a by-product of a finished run and of `merge`,
  and directly by `jaxflow record` (for `Preset: direct` projects) — always in the
  CONTROL repo — a run dispatched from inside a linked worktree updates the control repo's
  card, never the worktree's (`build`, `review`, `merge` and `record` all share this).
  Run-driven updates (`build`, `review`, `merge`, `pr open`) are best-effort: a repo with
  no such file, or one whose frontmatter does not parse, is skipped with a note, and a
  newer run's write is never overwritten by an older one. `jaxflow record` is NOT
  best-effort: it fails explicitly (`status-missing` or `status-invalid`) on a missing or
  unparseable status file. Never hand-edit it, and never instruct a builder to touch one —
  the wrapper is the only writer.
- **Runtime capability coverage** (which signals each runtime actually delivers — run
  started/finished, turn-stopped, questions, callbacks, last-tool-used, subagent
  start/stop) is a committed reference table, not a guess:
  `workflow/contracts/runtime-capability-matrix.md`.

## Dispatch a review

```
jaxflow review --spec <path>   # or --plan <path> — exactly one of --spec/--plan/--diff
```

Runs immediately in the background (a new tmux session) and prints a `run_id`. Each
tech lead routes to an enabled reviewer agent configured in `/settings` -> Agents
(`claude`, `codex`, or `agy`); cross-model routing is the default, and an intentional
same-runtime assignment still runs in a fresh cold session (never labeled a fallback).
On an uninitialized or v1 install, jaxflow uses its default cross-model preference order
for the enabled agents. `jaxflow review --reviewer <claude|codex|agy>` overrides the
configured routing for one run. A disabled configured or requested reviewer refuses
`reviewer-agent-disabled` with the enabled reviewers listed (re-run with
`--reviewer <enabled>`); an unknown `--reviewer` value refuses `reviewer-invalid`. There
is no silent fallback, and dispatch, `jaxflow result`, and callbacks never print
`(fallback: ...)` labels. A malformed or unreadable `settings.json` refuses `review` and
`build` (`settings-malformed` / `settings-unreadable`).
Model and effort default to the saved reviewer settings from `/settings` Agents; `--model`,
`--effort`, and `--reviewer <claude|codex|agy>` remain per-call overrides. Other optional
flags are `--focus "<text>"` (extra reviewer instructions), `--phase <token>` (defaults to
the target file's stem), `--no-callback` (suppress the `[JAXFLOW] ...` line), and
`--from claude|codex|agy`.

Every reviewer handoff also carries one `threat-model:` line, injected automatically from
the project's own `AGENTS.md` `## Threat model` section (`mode: internal-single-user` or
`mode: public-app`) — no flag needed. `--focus` stays for per-review extras on top of it.

```
jaxflow review --spec <path> --from claude   # dispatching as the Claude Code tech lead
jaxflow review --plan <path> --from codex    # dispatching as the Codex tech lead
jaxflow review --spec <path> --reviewer agy  # one-run reviewer override
```

Spec and plan reviews pass the canonical document path, not the document contents,
to either reviewer runtime. The reviewer reads the document and named evidence
from disk. Claude reviewers receive the directory access they need via `--add-dir`
— deduplicated: the canonical control repo (added when the review or the build under
review originates in a linked worktree), the build worktree for diffs, the ROOT of a
related linked worktree when the reviewed document lives inside one, and a validated
external document's parent only when the document lives outside every granted root.
Never a sibling-repo grant. This does not change the Codex reviewer's or builders' argv.
Directory grants do not permit reviewing unnamed inputs; the reviewer contract still
defines the evidence scope.

Antigravity (`agy`) reviewers run read-only: the prompt arrives on stdin (never `-p`),
argv is `--input-format text --output-format text --sandbox --disable-slash-commands
--no-server --model <model> [--effort <effort>] --settings <scratch>/agy-settings.json`
with one `--add-dir <root>` per deduplicated root, and `<scratch>/agy-settings.json`
denies writes/commands/URLs/MCP (except the two allowed `git diff` commands for diff
reviews) plus sensitive-root reads. The reviewer runs with an ephemeral `HOME`
(`jaxflow-agy-home-*`, `0700`, removed after child exit) that only symlinks
`antigravity-oauth-token` when present, with `ANTIGRAVITY_*`/`JETSKI_*` stripped;
stdout is the report and stderr goes to `child.log`.

Refusals specific to `review --spec|--plan`:

- `dirty-tracked-tree` — **the caller's OWN repo** has a staged or modified tracked file.
  Untracked files are fine. Commit or stash before dispatching.
- `detached-head` — the caller's repo is not on a branch.
- `secret-detected: <path>` — the target resolved to a `.env*`/key/credential-shaped path;
  jaxflow refuses to read it, ever.
- `path-outside-allowlist` — the target is outside `~/repos`.
- `no-reviewer-agent` — none of Claude Code, Codex, or Antigravity is switched on (OpenCode alone cannot review).
- `reviewer-invalid` — `--reviewer` is not `claude`, `codex`, or `agy`.
- `reviewer-agent-disabled` — the configured or requested reviewer is off in `/settings` -> General; the hint lists the enabled reviewers.

On finish (unless `--no-callback`) the caller receives, with `<kind>` = `spec` or
`plan` (and `diff` for `review --diff`), via `codex queue` for Codex, the native
`asyncRewake` hook for Claude (no tmux pane needed), or direct `agy agentapi
send-message` delivery (with automatic `.line` PreInvocation drain when the conversation
UUID is preserved, and `jaxflow wait <run_id>` for a new conversation or explicit
fallback) for Antigravity. The outcome of a review is the
report's own `verdict` —
`approve` / `approve-with-changes` / `reject` — not a build's `result`.
Dispatch, result, and callback lines never append a `(fallback: ...)` suffix.

```
[JAXFLOW] <kind> <run_id> finished — <verdict> — <summary> — <report_path>
```

## Dispatch a build

```
jaxflow build --plan <path> --phase <token> --branch <name> \
    --whitelist <p1,p2,...> --verify "<cmd>" [--build "<cmd>"] [--base <ref>] \
    [--fallback] [--from claude|codex|agy] [--no-callback]

jaxflow build --resume <run_id> [--fallback] [--from claude|codex|agy] [--no-callback]
```

Reserves a fresh worktree at `~/repos/<project>-<branch-slug>` and dispatches a builder
there. The plan — and the spec it declares — are read by the builder from their ORIGINAL
locations in the validated read scope (control repo, worktree, or an explicitly
validated external document parent); no plan/spec copies are made, and AGENTS.md stays
the only file jaxflow brings into the worktree. Prints a `run_id`, same as `review`.
**Never create that worktree yourself** (by hand or through a worktree skill) — `build`
owns the reservation.

Before the worktree is reserved, jaxflow validates the plan's structure and refuses
`plan-invalid` rather than burning a reservation on a defective plan. There is no
required heading shape any more — no `**Goal:**`/H1 line, no `### Task N:` heading is
checked — the builder reads the whole plan regardless. The one check that remains: a
`**Spec:**` line (`**Spec:**`, `Spec:`, or `spec:`, backticks optional, case-
insensitive), if the plan has one, must resolve to a real, non-secret, in-allowlist file
— including any `#<heading>` fragment it names (see the `**Spec:**` line below).

A plan's `**Spec:**` line may carry a `#<heading>` fragment — `**Spec:** <path>#<heading
text>` — naming the ONE section builders and reviewers are meant to read instead of the
whole document (matches the first heading, any level, whose trimmed text equals the
fragment, case-sensitive). A fragment naming no heading in the resolved document is a
`plan-invalid` defect. No fragment means the whole document, exactly as before.

- `--branch` names a NEW branch — refuses `branch-exists` if it (or its worktree path)
  already exists.
- `--base <ref>` is the ref the new branch starts from; the default is the repo's own
  default branch. Use it to STACK work: a part-2 plan that has to build on part 1's branch
  is `--base feat/thing-p1 --branch feat/thing-p2`. The ref is resolved to a commit SHA
  before anything is created, so a typo costs nothing — an unknown or malformed ref refuses
  `base-invalid`.
- `--whitelist` is a comma-separated list of paths the builder may touch.
- `--verify` is the project's canonical Verify command: ONE shell command string
  (pipelines/`&&` chains count as one) covering required lint, formatting checks, type
  checks and tests applicable to the project. Required on a fresh build, and it must not
  be blank. `--resume` keeps the original recorded command — it never adds a missing one.
- `--build` is the optional separate Build command (`none` when the project has none).
  Pass it rather than chaining a build into `--verify`: both commands always run, each
  gets its own frame in `<worktree>/.local/reports/<run_id>.tests.txt` (redacted), and a
  failure of EITHER folds into the run's `result`. Chaining with `&&` means a failing
  Verify skips the Build, so you never learn whether the tree still compiles — and the
  builder's handoff would say `commands.build: none`, which would be false.
- **Builder profiles.** Save profiles in `/settings` → Agents; jaxflow reads
  `~/.jax-os/agent-settings.json`. Builds use `opencode-builder` with saved Default, or
  Fallback with `--fallback`; provider/model/effort/routing come from the selected profile.
  Native credentials stay in OpenCode, and an `env` credential injects only the named key
  from `$JAXOS_HOME/.env`. Stale native sources refuse
  `agent-settings-source-changed`; alias/model/variant/routing mismatches refuse
  `agent-profile-conflict` — no overlay repair.
- `--resume <run_id>` retries a managed builder that finished `failure` or `blocked` and
  still has its registered worktree and checkpoint. Reuses the recorded branch/worktree;
  plan/phase/whitelist/verify/build/base come from the prior attempt — passing any of
  those fresh-build options is refused. No `--force`. Without
  `--fallback`, the prior profile NAME is kept and its **current** saved config is
  resolved at child start; with `--fallback`, current Fallback. New run id, report and
  callback; previous evidence is not rewritten. Partial tracked/untracked work is kept;
  a checkpoint mismatch refuses instead of resetting. Verify/build always rerun. The
  diff base stays the original base, not the partial HEAD. Cleanup never deletes a
  worktree this attempt did not reserve. `status`/`result` label the persisted
  selection as **resolved selection**, never "launched": the record is observation,
  not proof the child started.

Other refusals and result values:

- `secret-detected: <path>` — `--plan` (or a `**Spec:**` file the plan itself names) resolved
  to a `.env*`/key/credential-shaped path.
- `builder-on-default-branch` — the freshly reserved worktree's branch collided with the
  repo's own default (`main`/`master`/its real default); practically unreachable through
  `build` itself (the branch it just created is never one of those names), but still the
  refusal `Preflight` in `internal/flow/preflight.go` raises if it ever is.
- A finished run's own `result` (in the callback line, or `jaxflow result <run_id>`) is one
  of `success`/`failure`/`blocked`/omitted (report missing or invalid) — `failure` covers
  BOTH the builder's own claim of failure AND a `success` report whose verification commands
  themselves failed (jaxflow's own verify overrides only this ledger field, never the builder's
  report text).
- `agent-disabled: opencode` — OpenCode is switched off in `/settings` -> General (applies to `--resume` too; nothing is reserved).

On finish (unless `--no-callback`), Codex callers receive a line through `codex queue`,
Claude callers receive it through the native `asyncRewake` hook (no tmux pane needed),
and Antigravity callers receive it directly via `agy agentapi send-message` (with
automatic `.line` PreInvocation drain when the conversation UUID is preserved, and
`jaxflow wait <run_id>` for a new conversation or explicit fallback):

```
[JAXFLOW] build <run_id> finished — <result> — <summary> — <report_path>
```

```
jaxflow build --plan .local/docs/plans/2026-09-06-my-plan.md --phase my-phase \
    --branch feat/my-phase --whitelist src/foo.ts,src/foo.test.ts \
    --verify "pnpm verify" --build "pnpm verify:build"
```

Verify only — `--build` is optional (the project has no separate Build command), and
the handoff then honestly says `commands.build: none`:

```
jaxflow build --plan .local/docs/plans/2026-09-06-my-plan.md --phase my-phase \
    --branch feat/my-phase --whitelist src/foo.ts,src/foo.test.ts \
    --verify "pnpm verify"
```

Part 2 of a split plan, stacked on part 1's branch:

```
jaxflow build --plan .local/docs/plans/2026-09-06-my-plan-p2.md --phase my-phase-p2 \
    --base feat/my-phase --branch feat/my-phase-p2 \
    --whitelist src/foo.ts --verify "pnpm verify"
```

From inside a Claude Code session, dispatching its own nested build (naming the caller
explicitly whenever the environment can't infer it on its own):

```
jaxflow build --plan .local/docs/plans/my-plan.md --phase my-phase --branch feat/my-phase \
    --whitelist src/foo.ts --verify "pnpm verify" --from claude
```

From inside a Codex session, the same shape, naming the other side:

```
jaxflow build --plan .local/docs/plans/my-plan.md --phase my-phase --branch feat/my-phase \
    --whitelist src/foo.ts --verify "pnpm verify" --from codex
```

The worktree, and everything under it (including the builder's own `report.md`), lives until
`jaxflow merge` removes it — `build` itself never cleans up a SUCCESSFUL run's worktree.

Project instructions: when the control repo's `AGENTS.md` is tracked, the selected base's
committed file is what the worktree uses — `build` never copies over it. Before reserving a
worktree it refuses `agents-tracked-dirty` (uncommitted tracked AGENTS.md) or
`agents-tracked-mismatch` (control file differs from the selected base), with directions to
reconcile through the project's own workflow. A local-only AGENTS.md is copied only into an
absent, untracked, effectively ignored destination; otherwise `agents-copy-collision` or
`agents-copy-not-ignored` refuses before builder dispatch.

## Verification and acceptance

Git projects declare a canonical Verify command alongside Test (focused development)
and optional Build. Verify includes required lint, formatting checks, type checks and
tests applicable to the project; Build is separate and optional when the project has
none. For a legacy project missing Verify, assemble it from established checks, record
the exact string in the plan or short-path handoff and flag any unresolved requirement
before dispatch; never guess tools or change unowned files. A missing check in an older
run remains an evidence gap — `--resume` keeps the original recorded commands and
`--reverify` reruns only those recorded commands, so neither adds a missing one.

The builder uses focused red/green tests per task, then runs the full handoff Verify
and applicable Build once on the final work before success and again after relevant
fixes; jaxflow's wrapper independently runs the same recorded commands after the
builder exits, including Build after a failed Verify, and owns the evidence file.

Before dispatching a review, the tech lead checks the effective run result, report,
deviations, clean worktree, expected HEAD, changed paths against the whitelist and
remaining acceptance items. Resolve unexplained edits, incomplete work or conflicting
evidence first. No routine full diff read, lint pass or test rerun by the lead; for any
extra check, name the specific gap in one sentence.

Assign every uncovered acceptance criterion an evidence owner and timing: visible
changes → owner validates the affected UI, including viewport, theme and locale; CLI or
integration → exercise the changed command or integration with a safe fixture or
authorized target; migration → exercise on a representative private copy; permissions
or security → confirm expected acceptance and denial; internal refactor already covered
→ no additional manual pass. The lead and owner close remaining acceptance items on the
final candidate, preferably after review and before merge, recording the result and
commit as proof on the final SHA in the existing PR or handoff and rechecking affected
items after a change. A mandatory check that cannot run stays visibly pending and
blocks delivery; never infer approval to deploy, touch live data or restart a service.
The project's `Verification policy` (`owner-verifies` / `agent-verify` /
`agent-deploy-verify`) stays independent of Verify and Build; it may require extra
evidence but never replaces either command.

## Short path and escalation

The canonical Workflow rule owns short-path eligibility, risk exclusions and size
limits. Announce the choice and reason in one sentence without a new permission prompt;
the tech lead executes eligible low-risk work directly or via a delegated subagent —
never as a `jaxflow build`. Standalone work uses its own isolated branch and registered
worktree from the start, focused tests where applicable, a full self-review of the
short diff and a final eligibility check, and skips formal spec, plan, builder and cold
review. Never invent a build ID or use a companion reviewer for a short path. For an
eligible correction in an existing worktree, work on the same branch: a pre-review fix
still gets the first whole-branch review, and after `approve-with-changes` only
eligible fixes mapped exclusively to accepted LOW/MEDIUM findings may skip another
review; preserve the commit-to-finding mappings and dismissal reasons.

Stop short-path edits as soon as eligibility fails (or when a diff HIGH is accepted
after triage). Preserve the original worktree, commits and uncommitted work, record the
scope change and outstanding findings, and carry the original acceptance criteria and
open review findings into a fresh `jaxflow build` with a distinct branch from the
intended delivery baseline, covering the complete change in its plan. Do not base the
new build on the unreviewed partial head and do not manually reserve the builder's
worktree. Require a new whole-branch diff review chain for the replacement build: no
`--since` and no `paths.prior-review` from the superseded lineage, and the lead
verifies every accepted finding is closed. Same-branch `--since` remains available only
within an existing valid lineage; never use it across branches. Deliver only the
replacement candidate and preserve any superseded PR for explicit disposition. Mission
count and convergence rules remain per milestone across branches; a standalone short
path needs explicit owner approval on the pinned head for its merge and never creates
an autonomous reviewed-head exception.

## Review a build's diff

```
jaxflow review --diff <builder_run_id> [--focus "<text>"] [--model <id>] [--effort <level>] \
    [--phase <token>] [--from claude|codex|agy] [--no-callback] \
    [--since <prior_diff_review_run_id> | --full "<reason>"] [--reverify]
```

A new stacked or correction build's first `--diff` is still `<merge-base>..HEAD`
(inherited commits included). `--since` only narrows a later correction round on
an already-reviewed branch; a later dispatch base is not permission to shrink
that first review.

Looks up the finished `build` run by its `run_id`. `run_id` must name a **finished** `build` run —
finished, not successful: a build whose `result` is `failure` can still be diff-reviewed (its
verification commands have to pass at review time, which is what `verify-failed` enforces), and a
build whose REPORT was invalid or missing is still reviewable as long as it finished with a
`head_sha` recorded. `unknown-run` now means only: no run with that id, the id names a reviewer
run (spec/plan/diff) instead of a build, the build hasn't finished yet, or a finished build has no
`head_sha`. A `run_id` whose worktree was already removed refuses `worktree-missing` instead. The
handoff also names the build's own plan and the spec it declares (the plan itself when it declares
none) — the same required spec/plan evidence a builder's own handoff names, at their ORIGINAL paths;
a missing or unusable build manifest refuses `unknown-run` with a hint naming the manifest path.
`--phase` defaults to the builder run's own phase (there is no filename to take a stem from, unlike
`review --spec|--plan`). `--no-callback` suppresses the `[JAXFLOW] diff <run_id> finished — ...` line
normally delivered on completion (`codex queue` for Codex, the native `asyncRewake` hook
for Claude, or direct `agy agentapi send-message` delivery (with automatic `.line`
PreInvocation drain when the conversation UUID is preserved, and `jaxflow wait <run_id>`
for a new conversation or explicit fallback) for Antigravity).

**Terminal-verdict re-review guard.** A second `review --diff` dispatch against a branch whose most
recent terminal diff-review verdict (`approve`/`approve-with-changes`) is still current refuses
`prior-review-accepted`, naming the prior run id, its verdict and its `head_sha` — no point paying for
a fresh review of a branch already accepted. A diff review still running on that branch always refuses
`review-running` first, regardless of any flag below. A prior `reject` verdict never blocks — dispatch
proceeds as a full review, with an advisory hint suggesting `--since`. Every refusal from either lock
is appended as one line to `<control repo>/.local/runs/refusals.jsonl`.

- `--full "<reason>"` bypasses the terminal-verdict guard and runs a full review anyway. The reason is
  required (blank refuses `full-reason-blank`) and recorded verbatim in the manifest.
- `--since <prior_diff_review_run_id>` bypasses the same guard as a CORRECTION ROUND: it reviews only
  `<prior run's head_sha>..HEAD` instead of `<merge-base>..HEAD`, on top of the same fresh verify. The
  prior run must be a finished `diff` review with a terminal verdict on the SAME branch (its linked
  build must target the same branch too) whose `head_sha` is an ancestor of current `HEAD`, and the
  whole `--since` chain back to its full-range root must check out — every node re-checked, not only
  the one named. Refusal codes (all mean: run a full review instead):
  - `since-invalid` — the `--since` value isn't shaped like a run id.
  - `since-chain-missing` — a node's manifest is missing or unreadable while walking the chain.
  - `since-chain-cycle` / `since-chain-depth` — the chain revisits a run id, or exceeds the bounded walk depth.
  - `since-chain-broken` — the `--since` target itself has no recorded `head_sha`.
  - `since-not-ancestor` — the target's `head_sha` isn't an ancestor of current `HEAD`.
  - `since-lineage-mismatch` — some node's review, or its linked build, targets a different branch.
  - `since-not-terminal` — some node in the chain has no terminal verdict.
  - `since-ancestry-broken` — some node's own `base_sha` isn't an ancestor of its own `head_sha`.
  - `since-root-stale` — the chain's full-range root `base_sha` no longer matches the current merge-base.
  - `since-continuity-broken` — a non-root node's `base_sha` doesn't match its predecessor's `head_sha`.
  - `since-full-conflict` — `--since` and `--full` given together.
  - `full-reason-blank` — `--full` with an empty or whitespace-only reason.
- **Verify reuse.** When current `HEAD`, a clean worktree, the verify/build command strings, and the
  builder's own `.tests.txt` evidence all still match the linked build's finished run, jaxflow skips
  re-running verify/build entirely and the manifest records `verify: {mode: reused, ...}` (printed as
  "verification reused from build `<id>` at `<sha>`"). Any mismatch — a moved `HEAD`, a dirty tree, a
  changed command, missing/malformed `.tests.txt`, or a non-zero exit recorded in it — reruns verify
  exactly as before (`mode: rerun`, reason printed) and a failure of either command still refuses
  `verify-failed` before any reviewer is dispatched. `--reverify` forces a full rerun of
  the recorded commands only unconditionally — reserve it for a known reason such as a
  changed toolchain; it never adds a missing command.

**Diff secret preflight.** Before a diff reviewer starts — at dispatch and again in the worker —
jaxflow inspects the exact committed range the reviewer will see
(`git diff --raw -z --no-renames --no-abbrev <base> <head>`). `.env*`, `.pem`/`.key`, `id_rsa*`
and `id_ed25519*` names stay blocked on either side; the three public `.env.example`/`.sample`/
`.template` names stay allowed. A basename containing `credentials` or `secret` is only a weak
signal: regular source with one of these case-insensitive suffixes is allowed after the whole
committed blob is checked for recognized credential formats and lexical credential assignments —
`.py`, `.pyi`, `.go`, `.js`, `.jsx`, `.ts`, `.tsx`, `.mjs`, `.cjs`, `.rs`, `.java`, `.c`, `.h`,
`.cc`, `.cpp`, `.hpp`, `.cs`, `.rb`, `.php`, `.sh`, `.swift`, `.kt`, `.kts` (`reviewSourceSuffixes`
in `internal/flow/review_content.go` is the exact list). Data/config formats (`.json`, `.yaml`,
`.yml`, `.toml`, `.ini`, `.cfg`, `.properties`) and every other extension stay refused. Inspection
is fail-closed: a missing object, non-UTF-8 or NUL-bearing content, or a blob over 1 MiB refuses
before the reviewer starts. Full reviews check the full range and correction rounds check only
their actual `--since` range, including base-side deletions. Refusals keep `secret-detected`,
`secret-check-unavailable` or `diff-read-failed` and a sanitized hint with the entry number and a
pinned-SHA reproduction command — never the path, blob content or matched value. This is a
bounded preflight, not a general-purpose secret scanner.

A branch that was NOT built through `jaxflow build` has no `run_id`, and therefore no `--diff` path
at all. That is a bypass case: report it, propose the alternative, and wait for confirmation before
reviewing it another way.

```
jaxflow review --diff a1b2c3d4e5f6
jaxflow review --diff a1b2c3d4e5f6 --full "branch changed materially since approval"
jaxflow review --diff a1b2c3d4e5f6 --since <prior_diff_review_run_id>
```

`status`/`result`/`cancel` work identically on a `diff` review's `run_id` as on any other run.

## Record direct-workflow progress

```
jaxflow record --stage <spec|build|review|test|ship> --summary "<text>" \
  [--branch "<env-or-branch>"] [--gate <awaiting-approval|blocked>] \
  [--outcome <in-progress|done|blocked|failed>] \
  [--evidence "<text>"]... [--pending "<text>"]... [--no-report]
```

Works only on a project whose `AGENTS.md` declares `direct` as the sole active preset
(`preset-not-direct` otherwise; a linked worktree refuses `record-linked-worktree`, so run
it from the main checkout). It atomically publishes a private `0600`
`.local/reports/direct-<timestamp>-<hex>.md` report (unless `--no-report`) and then
atomically updates `.jax-os/status.md` (`stage`, `builder: direct`, `updated`, `## Now`,
optional `branch`, optional `gate`), preserving unmanaged frontmatter and following
sections. It never writes the run/merge ledger, Git refs, worktrees, or commits, and
never fabricates a build or an approval.

- `--outcome` defaults to `in-progress` when `--gate awaiting-approval` (even with
  `--stage ship`), `blocked` when `--gate blocked`, `done` when there is no `--gate` and
  `--stage ship`, otherwise `in-progress`. Explicit `--outcome done` with a gate refuses
  `record-invalid-outcome`.
- `--evidence` and `--pending` are repeatable; each value must be trimmed non-empty
  single-line text with no control characters (cap 4000 runes each, 16000 total) and
  becomes one bullet. `--summary` must be trimmed non-empty single-line text, at most 300
  runes, and must not start with `#` (`record-invalid-summary`). `--branch` is optional,
  single-line, at most 128 runes.
- `--no-report` persists only `stage`, `summary`, optional `branch`, optional `gate`,
  `builder: direct`, and `updated`; combining it with `--evidence`, `--pending`, or an
  explicit `--outcome` refuses `record-no-report-conflict`.
- Refuse any `//` (URLs, scheme-relative links, Markdown links), any query-bearing path
  (`?` followed by non-whitespace), or a recognized secret with `record-secret-detected`
  (`--summary`, `--branch`, `--evidence`, `--pending`). Record plain descriptions,
  issue/artifact IDs, or relative paths without queries instead. All persisted free-text
  fields also pass through redaction.
- Other refusals: `record-invalid-stage|branch|gate|evidence|pending`,
  `record-field-too-long`, `status-missing`, `status-invalid`, `status-write-failed`,
  `report-write-failed`, and `path-outside-allowlist`. A `status-write-failed` after the
  report was published includes the published report path in the hint.

On a non-Git `direct` project, `review --spec|--plan` also works: it skips the Git
preflight and reads the project's `AGENTS.md` safely before allocating the run.

## Open a PR (PR presets)

```
jaxflow pr open <branch> --sha <full-40-sha> --target <base> --title "<text>" \
    [--body-file <path>] [--from claude|codex|agy]
```

Run right after a diff review passes — or, for an eligible standalone short-path
branch, after its checks and self-review pass — no separate approval from the owner to
open one (opening delivers nothing but a Vercel-style preview; the merge question is
the ONE gate). Compose `--title`
from the project's `PR title convention` in AGENTS.md (the tech lead does this; jaxflow
does not format titles). `--target` must equal
the Delivery target for a normal branch, or the Production target for a `release/*` branch
(from `jaxflow release`) — anything else refuses `target-mismatch` before any mutation.
Re-running it is safe: the same sha reuses the existing PR (prints its URL, no mutation); a
descendant sha fast-forward-pushes and refreshes the record (a NEW approval is then required
for that sha); a diverged remote head refuses `pr-remote-diverged`; a closed-and-unmerged PR is
reported, never reopened (`pr-closed`).

Refusals: `sha-mismatch`, `branch-invalid`, `target-invalid`, `target-mismatch`,
`production-target-unconfigured` (the project's `AGENTS.md` has no `Production target:` line; always the case for `single-branch-pr`),
`preset-not-pr` (the repo's Preset is not `single-branch-pr` or `dual-branch-pr`; refused for ANY head, `release/*`
included, before any push or `gh` call),
`pr-remote-diverged`, `pr-closed`, `pr-ambiguous` (an un-recorded PR and more than one
`gh pr list` match), `push-failed`, `github-unreachable`, `hub-unreachable` (the PR exists on
GitHub, re-run the same command to record it), `hub-rejected: <status> <hub error>` (the hub
answered and refused; re-running will not fix it, read the error). A `<field>-too-long (n > cap)`
refusal happens before any side effect; for `verify`/`build`, move long commands into a
package.json script.

## Cut a release (dual-branch-pr only)

```
jaxflow release [--from claude|codex|agy]
```

Snapshots the current Delivery target, names `release/<date>-staging-promotion` (a numeric
suffix if that name is already taken today), and opens its PR against the Production target
through the same routine as `pr open`. An existing open release PR is reused and reported —
never silently advanced to newer staging work. Prints the PR URL, the snapshot sha, and the
exact `jaxflow merge` command to run once the owner gives a SEPARATE production-promotion approval
(`merge-contract.md`'s own gate, distinct from the per-feature merge question).
Refuses `preset-no-release` on every preset except `dual-branch-pr`, before any ledger read, fetch or ref write.

## Merge an approved branch

ONLY after the owner agrees to your question, phrased as "May I merge `<branch>` into `<destination>`?" (the Portuguese "Posso mergear `<branch>` em `<destination>`?" is also accepted; backticks required, no SHA in the text, or the dashboard's Approve merge button stays off) —
any clear yes is enough. Resolve the branch head SHA when you ask and pass it as `--sha`; if
the branch moves afterwards, ask again. An eligible standalone short-path head needs this
explicit owner approval on its pinned head; the autonomous mission exception never
covers standalone short-path work. The detector tolerates the verb in either language, a backticked branch and target, an optional (`sha`) and any trailing words before the `?`; the legacy gate fallback applies only to rows stored before this change. Run it from the control repo:

    jaxflow merge <branch> --sha <full-40-sha> --phase "<phase title>" \
        --checks "<cmd && cmd>" --target <approved-destination>

Here `--phase` is a free-text commit subject (spaces welcome), NOT the token the other verbs
take. `--checks` must not be blank — an empty string would exit 0 without checking anything,
and is refused at the CLI boundary before any git state is touched. `--target` is required:
it is the approved destination, asserted against the Deploy policy target — it cannot
override policy and is never defaulted from current policy. A legacy retry missing
`--target` must add its originally approved destination; do not guess it from policy,
audit rows, or ref membership. Add `--recheck` to force the `--checks` run even when the reuse rule would skip it; it changes no other gate and does nothing when the delivery is already merged.

`--checks` is the fallback command string — for a PR preset jaxflow executes only that
supplied string. When complete reusable evidence on the reviewed SHA covers the
delivery tree and the recorded Build proof is also valid, pass the identical Verify
string (`--checks "pnpm verify"` for Jax OS); when full coverage is needed — a
standalone short path, a post-review fix without another review, missing build proof, a
forced recheck or a different staged tree — supply complete checks at merge
(`--checks "pnpm verify && pnpm verify:build"` for Jax OS; a project with no Build can
use Verify alone). Never trade required coverage for reuse. Confirm the evidence covers
any required separate Build as well.

    jaxflow merge <branch> --sha <full-40-sha> --phase "<phase title>" \
        --checks "<cmd && cmd>" --target <approved-destination> --from claude

`--checks` runs inside the branch's registered worktree at `~/repos/<project>-<branch-slug>`
(the slug is the branch name with `/` turned into `-`), never in the control repo. A build
leaves that worktree behind; a short-path branch has no build, so create it yourself before
asking for the merge — `git worktree add ~/repos/<project>-<branch-slug> <branch>`, then the
project setup from its `AGENTS.md` (e.g. `pnpm install --frozen-lockfile`). Without it the
merge refuses `checks-failed` with `hint: no registered build worktree`. The short path skips
spec and plan, not the worktree. For a PR preset this registered branch worktree is
where checks run — distinct from any local staged tree. `jaxflow merge` removes the
worktree afterwards as usual.

It runs in the foreground and prints a pass/fail — there is no run id, no tmux session, and
no `status`/`result` for a merge. It resolves the delivery target from the project's
`AGENTS.md` Deploy policy, refuses `target-mismatch` if `--target` differs, runs the
merge-contract sequence on the merged tree (a local preset's `Merge subject: phase` commits
the exact validated `--phase` plus ` (merge <branch>)`, and its resume requires that whole
subject plus the approved second parent for `Merge method: merge`), posts the
`merge-approved` audit event, pushes when an `origin` remote exists, copies the build
worktree's reports into the control repo, removes that worktree and cleans up its source
branch per the selected delivery method, and writes `status.md` with `stage: ship`.

The last two lines of its output are the outcome to relay to the owner:

    merged <merge-sha> pushed origin/<target>
    checks: <command> exit 0

or, with no remote configured, `merged <merge-sha> — no remote delivery configured`.

`--checks` is still required, but it only RUNS on code nobody has tested yet. When the SHA to be
tested is the `verify.head_sha` of the branch's latest diff review, `--checks` equals the Verify
command that build recorded, every frame of the build worktree's `tests.txt` is `EXIT: 0` and the
worktree is clean, the run is skipped and the second output line reads:

    checks: reused from review <review-run-id> at <sha:12>

On a local preset this only applies when the target has not moved since the branch was cut (a
fast-forward-shaped merge). A branch with a commit after its last diff review, a moved target, an
EQUAL tip (`--sha` already IS the target's tip: it fails at `git commit` with nothing staged,
`merge-failed`, as before) or a `release/*` head runs the full checks. A lookup problem (no
review, unreadable manifest, missing build worktree) never refuses: the checks simply run. The
`merge-approved` audit carries `checks: reused|run|resumed`; a retry of an already-merged delivery
(`resumed`) prints no `checks:` line. When valid Build proof is uncertain, choose complete
checks up front; a changed head or stale evidence never reuses.

Only `single-branch` may configure local `Merge method: squash`; omitted means `merge`.
`dual-branch` rejects this field. Squash stages with `git merge
--squash`, then uses the same tree fingerprints and checks as the merge method. A failure
uses `git reset --merge HEAD` and reports tracked changes that remain; never use
`reset --hard` or `clean`. The successful commit has one parent (the previous target tip),
the normal generated subject, and exactly one body trailer
`Jaxflow-Squash-Source: <approved-full-sha>`. Source commits are not rewritten.

A squash retry examines the current target tip and resumes only when it has the exact
generated subject, exactly one parent, and a body consisting of exactly one
`Jaxflow-Squash-Source: <approved-full-sha>` trailer matching the approved SHA; the named
source branch must be absent or still point to that SHA. It posts the audit and
continues push/cleanup without rerunning checks or creating another commit. If the matching
receipt is on an older target ancestor, it refuses `sha-mismatch` instead of delivering
again. Cleanup removes the worktree first and deletes the source ref only if it still points
to the approved SHA; otherwise the branch is kept and the reason reported. Owner approval,
full checks (subject to the existing checks-reuse rule), audit, and push gates are unchanged.

Refusals: `sha-mismatch` (HEAD is not the approved SHA, or `--sha` is not full 40-hex),
`phase-invalid` (`--phase` is empty, untrimmed, over 200 UTF-16 code units, or carries a
tab, newline, BOM or unpaired surrogate), `branch-invalid` (`--branch` is empty, over 512
characters, or contains whitespace), `target-invalid` (`--target` missing on a direct call,
empty, whitespace, leading dash, over 512 UTF-16 code units, unencodable, or rejected by
`git check-ref-format refs/heads/<name>`), `dirty-tracked-tree` (untracked files are fine),
`target-mismatch` (git switch failed, or approved `--target` differs from the policy
target), `merge-failed`,
`checks-failed`, `checks-dirtied-tree` (the checks modified a tracked file),
`push-failed`, `preset-unknown` (two preset blocks, one that does not name a delivery
target, or a name outside the four valid Git presets — the hint lists them; `direct` is
refused earlier as `preset-not-git`), `merge-policy-invalid`
(a malformed, duplicated, out-of-block, or preset-incompatible `Merge method`/`Merge subject`,
or an attributed PR title/phase), `merge-method-unavailable` (an `auto` query without usable
capability flags), `hub-unreachable` (the audit POST failed after the commit), `hub-rejected: <status> <hub error>`
(the hub answered and refused; re-running will not fix it, read the error). A `<field>-too-long (n > cap)`
refusal happens before any side effect; for `verify`/`build`, move long commands into a
package.json script.

A PR preset (`single-branch-pr`, `dual-branch-pr`) takes a DIFFERENT path from here: `merge` looks up the PR `pr open` recorded
for `<branch>`/`--sha` (refuses `pr-not-found` if none exists and none is found on GitHub
either), re-verifies its identity against the approval, runs the full checks on the pinned SHA, unless the reuse rule above applies
(in the build worktree for a feature branch, in a temporary detached checkout for a
`release/*` branch), then merges it on GitHub — never a local `git merge` at all. The
selected preset block's `Merge method` (`merge`/`squash`/`rebase`/`auto`, default `merge`)
and `Merge subject` (`default`/`pr-title`/`phase`, default `default`) decide the exact
`gh pr merge` argv: `auto` queries GitHub's capabilities once and prefers
merge, then squash, then rebase; `pr-title` (and `default` with squash) passes the latest
validated PR title verbatim, keeping any ` (#N)` suffix; squash always passes an explicit
empty `--body`; rebase carries neither `--subject` nor `--body`; `phase` passes the exact
validated `--phase` text. `release/*` promotions ignore both fields: always `--merge` with
the legacy generated subject. Refusals
specific to this path: `pr-not-found`, `pr-identity-mismatch`, `pr-head-moved`,
`pr-closed`, `pr-ambiguous`, `merge-policy-invalid` (malformed/duplicate/out-of-block
fields or an invalid title/phase attribution), `merge-method-unavailable` (auto could not
read usable capability flags, or none is enabled), `github-merge-refused` (GitHub itself refused the merge — a
required check missing, pending, or failing; its own message plus the informational
`gh pr checks <n>` output are printed), `merge-queue-required`, `mergeability-unknown`.

A `hub-unreachable` or `push-failed` refusal KEEPS the merge commit. Re-run the exact same
command, including the originally approved `--target`, to resume: jaxflow detects that the
target already carries the merge and skips straight to the audit and push. If policy
changed, restore the approved policy or obtain a NEW approval naming the new target.
A `hub-rejected: <status> <hub error>` on the merge audit also KEEPS the commit. For a 5xx
(a hub-side fault) the resume advice above still applies; for a 4xx / `{ok:false}` the hub
answered and refused, so re-running will not fix it — read the error.
A `<field>-too-long (n > cap)` refusal happens before any side effect; for `verify`/`build`,
move long commands into a package.json script.

## Check on a run

```
jaxflow status <run_id>   # unknown | running | dead | finished(ok|failed|cancelled)
jaxflow result <run_id>   # prints the report path + content once finished; a cancelled
                          # run instead prints `cancelled — <summary>` (no report)
jaxflow cancel <run_id>   # kills the session and posts a cancelled terminal row
jaxflow wait <run_id> [--timeout <seconds>]   # blocks until the completion line is
                          # available, then prints it and exits 0; on timeout prints the
                          # status hint. explicit fallback (e.g. from a brand-new
                          # conversation or when direct callbacks are unavailable).
```

Compatibility: these inspection commands and the other required-read commands (`status`, `result`,
`wait`, `cancel`, `checkpoint list/diff/restore`, `build --resume`, `review --diff`/`--since`,
`pr open`, `merge`, `release`) refuse a ledger below schema 21 with `ledger-not-migrated` and a
ledger newer than this binary with `unsupported-schema-version`, both exit 2 with the code on
stderr and no other output. Commands that need no ledger stay independent of it.

`result` refuses `run-not-finished` while the run has no terminal row (it is still running:
use `status` or `wait`) and `unknown-run` when no `run-started` row exists. `wait` refuses
`run-id-invalid` for a malformed id and `unknown-run` when no `run-started` row exists. It is read-only on the ledger and deletes only its own `.line` file; symlinked
callback and spool paths are ignored, never followed.

`result` refuses `report-path-mismatch` when the path the ledger recorded is not the exact
path this run's own dispatch would have written (a resolved-but-different string included),
and `report-missing` when that path is right but no file is there any more — the report is
gone for good, so re-running `result` will not bring it back (`git worktree remove` deletes
the worktree's gitignored `.local/` with it). `cancel` refuses `already-finished` on a run that has already terminated.

Every run also writes `<control repo>/.local/runs/<run_id>/child.log`: the child
runtime's own interleaved stdout+stderr (OpenCode, Codex) or stderr alone (Claude and
Antigravity — their stdout is the report itself), redacted once on close, capped at 40 MiB head + 10
MiB tail with a `[jaxflow: N bytes omitted]` marker in between for anything longer.
When a `run-finished` row's `contract_status` is `missing` or `invalid`, `status`
folds a classified `reason` — `provider-limit`, `crash`, `no-report`, or `unknown` —
into its one-line summary, and `result` prints that same `reason` plus the
`exit_code`, a `tail` excerpt, and the `child.log` path for EVERY such row, read
straight from the ledger, never by re-opening `child.log` — then behaves as always: a
`missing` row still ends in a `report-missing` refusal (its report.md never existed),
an `invalid` row's report.md contents follow the block. A run killed by `cancel`, or
one whose worker crashed before closing the file, leaves `child.log` partial and
**UNREDACTED** — treat it as sensitive before sharing or pasting its contents anywhere.

For any `diff` review (spec/plan reviews and builds never print this), both `status` and
`result` print a `chain:` block before anything else: one line per node from the full-range
root to this run, oldest first — `<run_id> <base_sha[:12]>..<head_sha[:12]> <verdict|running>
[since <predecessor>]` (`[since ...]` only on non-root lines). A `--diff` run with no
`--since` still prints a chain — just a single line, itself only. A broken or unreadable link
prints `chain: broken at <run_id> (<reason>)` instead of the block; a cycle prints
`chain: cycle at <run_id>`.

A finished run also delivers `[JAXFLOW] <kind> <run_id> finished — ... ` to this session
(`codex queue` for Codex, the native `asyncRewake` hook for Claude, or direct `agy
agentapi send-message` delivery (with automatic `.line` PreInvocation fallback when the
conversation UUID is preserved) for Antigravity), so `status`/`result`
are for checking BEFORE that line arrives, or when delivery is skipped.
A non-zero exit means refused —
the reason is usually a single kebab-case code on stderr (e.g. `path-outside-allowlist`), but
a few refusals inherited from the underlying engine are printed as plain English instead
(e.g. `reviewer handoff required`, `run path collision`).

## Checkpoints

Every `build` and `build --resume` takes an automatic worktree snapshot before the
builder starts, and every builder attempt (normal exit or SIGTERM/SIGHUP) takes one on
completion. Snapshots live under hidden Git refs `refs/jaxos/checkpoints/<root_run_id>/<seq>`
with trailers naming the stage (`pre`/`post`), attempt run, branch, base and HEAD. Each
attempt chain shares one numeric sequence under its root run id, so `--resume` attempts
append to the same chain.

`refs/jaxos/*` stays hidden from ordinary `git log`, `git branch -a`, and branch-only /
default `git push` (including `jaxflow pr open`); `git log --all`, `git push --mirror`,
and all-refs push refspecs include it by design. Checkpoints never move `HEAD`,
`refs/heads/<branch>`, or the real `.git/index`.

- `jaxflow checkpoint list <run_id>` — ordered chain with timestamp, stage, attempt run,
  and shortstat (`clean` when unchanged). Works with the root or any resumed run id;
  prints `no checkpoints for <run_id>` when empty.
- `jaxflow checkpoint diff <run_id> [from..to]` — defaults to the latest change window
  (or `<ckpt1>^..<ckpt1>` with a single checkpoint); accepts integer seqs or full refs
  under the same root run id.
- `jaxflow checkpoint restore <run_id> <commit-id>` — rolls the finished builder's
  worktree back through the loopback hub (`POST /api/workflow/checkpoints/restore`,
  audited in `mutations` as `checkpoint-restore`). The commit ID is the full 40-hex
  value printed by `list`: it must match exactly, with no prefixes, and only against
  that run's checkpoints. Restore refuses sequence numbers because they can be reused
  after a prune or cancel. It refuses while the run or any builder attempt on that
  branch is active, and preserves `HEAD`, `.local/`, `.jax-os/`, ignored files, and
  secret files absent from `HEAD`. A missing hub refuses `hub-unreachable` without
  touching the worktree.

Pruning is automatic: `jaxflow merge` (local and PR presets) prunes the merged branch's
refs, `jaxflow cancel` prunes the cancelled run's refs, a failed fresh dispatch or early
builder refusal prunes its own refs, and `workflow_poll` deletes refs older than 14 days
for inactive runs (hourly, best-effort, never for a run with a live ledger row or tmux
session).

## Never

- Never dispatch a review with `--spec`/`--plan` pointing outside `~/repos`.
- Never create a build's worktree yourself — `jaxflow build` reserves its own.
- Never poll `status` in a tight loop — dispatch, then wait for the callback line
  (delivered directly via `agy agentapi send-message` on Antigravity, with automatic
  `.line` `PreInvocation` drain when the conversation UUID is preserved).
- Never invoke `jaxos flow --run-worker` / `jaxflow --run-worker` directly; it is
  `jaxflow`'s own internal entry point for the background tmux session, not a
  user-facing verb.
