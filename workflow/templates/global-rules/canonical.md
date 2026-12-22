## Workflow (global rule)

Tech lead: brainstorm → spec → cold review loop → plan → cold review loop →
`jaxflow build` → tech-lead verification → `jaxflow review --diff` → merge with the
owner's approval. Cross-model review: whoever wrote the spec/plan/diff never reviews
it. The owner's spec gate applies only when the change alters what the user sees or
does; merge approval is always required. TDD is the default. Read the repo's AGENTS.md
for the project-specific way to run this (deploy preset, verification policy, and the
project's Verify and optional Build commands).

### Short path for low-risk Git changes

Risk first: use the full path for new functionality, new UI controls or interactions,
changes to business rules, security, permissions, allowlists, persistent writes,
migrations, new dependencies, new routes or external integrations, public API or CLI
contract changes, changes to jaxflow execution, approval or deployment policy, and
accepted HIGH fixes (including accepted diff HIGHs). Apply this screen before counting;
if low risk cannot be established, use the full path.

Eligible work is a single low-risk adjustment to existing presentation, translation,
test coverage, internal refactor, informational documentation, or a fix restoring
behavior established by a requirement, regression test or known prior behavior. A new
dropdown option changes functionality; resizing an existing dropdown qualifies. Owner
visual validation still applies.

Size: at most 100 added plus deleted lines and 5 changed files, inclusive. Count the
cumulative diff from the starting commit through the proposed final tree, including
pending and new work when estimating; use the original base for standalone work and the
head immediately before the first related fix for a correction set. Never reset the
allowance per commit, finding or agent, and never split one change to qualify. Exclude
test-only and translation-only files from both counts; only informational documentation
left after those exclusions is uncapped. Count mixed files in full. If the diff cannot
be measured reliably, take the full path. This keeps bulk work, behavior changes and
risky edits on the full pipeline while low-risk adjustments ship quickly.

The tech lead announces the choice and reason in one sentence without a new permission
prompt and executes it directly or via a delegated subagent — never a builder. For
standalone work use an isolated branch and registered worktree from the start, skip
formal spec, plan, builder and cold review, run focused tests where applicable,
self-review the entire short diff, recheck eligibility and explain any inapplicable
test. For informational docs, check the changed claims or links. Run applicable
functional checks and obtain owner visual validation for visible changes.
Confirm final counts on a clean tree with `git diff --numstat <start> HEAD` and a
separate status check. Use the preset's normal PR, CI, approval and merge path; for PR
presets the lead's short-path check replaces the cold review prerequisite to opening
the PR. Never invent a build ID or use a companion reviewer for a short path.

Corrections: work in the existing build worktree on the same branch. A pre-review
correction still goes through the first whole-branch review. After
`approve-with-changes`, only eligible fixes mapped exclusively to accepted LOW/MEDIUM
findings may proceed without another cold review; preserve full commit-to-finding
mappings and dismissal reasons in the approval request or authorized mission record. A
new unrelated change gets its own workflow. A HIGH always requires full handling and a
new cold review.

Escalation: stop short-path edits as soon as eligibility fails. Preserve the original
worktree, commits and uncommitted work, and record the scope change and outstanding
findings. Escalate implementation that is ineligible for the short path, or an accepted
diff HIGH after triage. Carry forward the original acceptance criteria and open review
findings into the full spec and plan process. Use a fresh `jaxflow build` with a
distinct branch from the intended delivery baseline, covering the complete change in
its plan; keep prior work as reference and do not base the new build on the unreviewed
partial head. Require a new whole-branch diff review chain for the replacement build,
with no `--since` or `paths.prior-review` from the superseded lineage; the lead verifies
every accepted finding is closed. Never use `--since` across branches or manually
reserve the builder's worktree; deliver only the replacement candidate and preserve any
superseded PR for explicit disposition. The mission's count and convergence rules
remain per milestone across branches, and same-branch `--since` remains available only
within an existing valid lineage. Findings on a spec or plan still use the
document-review loop. A standalone short path requires explicit owner approval on the
pinned head for its merge and never creates an autonomous reviewed-head exception.

Projects declaring `**Preset: `direct`**` as the sole active preset under
`## Deploy policy` in `AGENTS.md` follow
`workflow/contracts/direct-workflow-contract.md` (and any local profile named by
`- Profile: `<name>``, resolved from `$JAXOS_HOME/profiles/<name>.md`, defaulting to
`~/.jax-os`) instead of the Git/builder/cold-review pipeline. They execute changes
directly and track progress with `jaxflow record`; publishing or deploying to
Production / Live still requires the owner's explicit approval.

Review loop. Severity per the reviewer contract. HIGH = shipped as-is it breaks:
product stops, data lost/corrupted, security hole, or the spec/plan cannot be
implemented as written. For spec and plan reviews, only a HIGH forces another cold
review. The tech lead may downgrade a HIGH that does not meet that bar, writing the
reason in the triage.
- No HIGH left: a subagent applies the accepted findings, then a second subagent reads
  the updated spec/plan end to end for contradictions and fixes them inline. Done, no
  new cold review.
- HIGH: same two subagent steps, then a new cold review.
- Diff review: only eligible short-path fixes mapped exclusively to accepted LOW/MEDIUM
  findings may skip another review; accepted diff HIGHs and ineligible fixes escalate to
  a replacement build and a new full diff review chain; a pre-review fix still receives
  the whole-branch review.
- A finding returning for the 3rd time = change the design, not another round.

Builders and reviewers use the saved settings in `/settings` → Agents (runtime,
model, effort). Each tech lead routes to a configured enabled reviewer agent
(`claude`, `codex`, or `agy`); cross-model routing is the default, and an intentional
same-runtime assignment still runs in a fresh cold session. A single run can override
the saved routing with `jaxflow review --reviewer <claude|codex|agy>`. If jaxflow
refuses `reviewer-agent-disabled`, ask the owner which enabled agent to use for this
run and re-dispatch with `--reviewer <chosen>`, repeating on each review until the
owner updates `/settings` → Agents; there is no silent fallback.

## Merge approval (global rule)

Tech lead: before merging, ask the owner "May I merge `<branch>` into `<destination>`?".
Any clear agreement is the approval; the owner never repeats the SHA. Pin the branch
head SHA yourself when asking; if the branch moves afterwards, ask again. Only the
tech lead executes the merge.

## Never commit (global rule)

`.local/`, `.jax-os/`, `AGENTS.md`, `CLAUDE.md`, secrets or `.env*` files — except a
committed template such as `.env.example`.

## Project status file (global rule)

`.jax-os/status.md` is written by `jaxflow` as a by-product of every run (`build`,
`review`, `merge`) and by `jaxflow record` (for `Preset: direct` projects) — never
hand-edit it outside a jaxflow run. Keep `.jax-os/`
gitignored (`jax-init` does it). Schema: `workflow/contracts/status-report-contract.md`.

## Delegation and parallelism (global rule)

Mechanical work (schema extraction, log parsing, file sweeps, bulk edits) always goes
to a subagent, never inline. Independent work dispatches as concurrent subagents in
one round; serial execution only when a real dependency forces it.

## Commits (global rule)

Imperative mood, `feat:`/`fix:`/`docs:` prefixes.

## Project conventions (global rule)

Project conventions may override only commit subjects, PR titles, implementation branch naming, delivery merge method, and generated delivery commit subject; omitted conventions retain Jax defaults and all other guarantees remain binding.
