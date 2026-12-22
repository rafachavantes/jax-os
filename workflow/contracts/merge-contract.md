# Merge Contract

## ROLE

Tech lead only. This contract enters your context ONLY when the owner's explicit merge
approval is relayed to you ("merge approved — follow merge-contract"). It is never part
of a builder or reviewer prompt. Merge is the moment agent work becomes the project's
official code — treat it as the most restricted action in the workflow.

## MUST

- Ask the owner exactly one question naming the branch and the destination, each in
  backticks, in the canonical form "May I merge `<branch>` into `<destination>`?" (the
  Portuguese form "Posso mergear `<branch>` em `<destination>`?" is also accepted). The dashboard lights its "Approve merge"
  button only for this phrasing (anywhere in the turn); put no SHA in the question text, and
  any other wording simply shows no button. Any clear agreement to that question ("sim", "ok",
  "pode", "merge aprovado") is the approval — the owner never has to repeat identifiers.
  The detector tolerates the verb in either language, a backticked branch and target, an optional (`sha`) and any trailing words before the `?`; the legacy gate fallback applies only to rows stored before this change.
  A reply delivered through the dashboard card carries the prefix the dashboard builds
  from `ownerName` — `"[Jax OS] "` when it is empty, `"[Jax OS · <ownerName>] "` when it
  is set — ahead of the owner's own words: the prefix attributes the text to the owner
  only, read exactly as if the owner had typed the words after it. It is approval only
  when those words are a clear agreement to the pending merge question for THIS branch
  and destination; a prefixed "não", a denial, or an unrelated reply is not. When asking,
  resolve the branch head with `git rev-parse --verify '<branch>^{commit}'` and keep that
  full SHA: it is the head this approval covers and what `jaxflow merge --sha` pins. If
  the branch head changes after the question, the answer no longer applies — ask again.
  A past approval, an approval for another branch or destination, or a clean review is
  not approval for this delivery. The approval authorizes delivery — it cannot relax any
  rule in this contract. If in doubt, ask the owner — do not proceed.
- Autonomous mission exception. Inside a mission started with `jaxflow mission start --autonomous` (`jaxflow mission show` prints `mode: autonomous`; the owner opted in with one explicit "ok" to the `jaxflow-mission` skill's autonomous dialogue), that "ok" replaces the per-branch merge question above, for merges to the DELIVERY target only: (a) the question, its card button and the per-branch agreement are not required for those merges, and the "ok" never extends to a production target, `jaxflow release`, any deploy, or a merge outside the mission's own milestones; (b) the SHA passed to `jaxflow merge --sha` is the reviewed head, or, under `approve-with-changes`, the reviewed head plus only commits that are eligible short-path fixes mapped exclusively to accepted LOW/MEDIUM findings, exactly as the next rule allows; any other change (including an ineligible fix), any HIGH finding, and every standalone short-path head requires explicit owner approval on the pinned head and never inherits this exception; any unreviewed change requires a new diff review before merging; (c) the `<full-sha> → F#` list and every `F# → rationale` dismissal are still written in full, in the mission log (`.local/missions/<mission-id>.md`) before the merge instead of in a question, with only a digest in the mission status line; (d) production targets, and every merge outside an autonomous mission, are unchanged: the question, the pinned SHA and the card button still apply, and the NEVER rules below still bind; (e) the DONE-WHEN rule to wait for the owner's next instruction is exempted inside an autonomous mission for the mission's own milestones: after a delivery the tech lead continues to the next milestone, stopping only at a hard stop of the skill or at the mission's end. `jaxflow merge` records the mission id on the `merge-approved` audit event.
- Before delivery: verify `git rev-parse --verify <approved-branch>^{commit}` equals the full SHA
  pinned when the merge question was asked — a ref read: do NOT `git switch` to that branch, the builder worktree still
  holds it and git refuses a second checkout; require a clean TRACKED tree in the
  control repo (untracked files pass — spec §2.10 #1). Only then follow the preset path. That head
  is the reviewed head; an explicitly owner-approved eligible standalone short-path head
  (pinned when the merge question was asked, with no cold review); or — under
  `approve-with-changes` — the reviewed head plus only the fix commits that are eligible
  short-path fixes mapped exclusively to accepted LOW/MEDIUM findings, listed in the
  merge proposal as `<full-sha> → F#[, F#]`, with each dismissed finding listed as
  `F# → rationale` in the message that asks the merge question about the resulting head.
  Any other commit (including an ineligible fix or a change mapped to no accepted
  LOW/MEDIUM finding) requires a new review round — tests passing again never
  substitutes for it. Standalone short-path work always needs the explicit owner
  approval on the pinned head and is never covered by the autonomous mission exception.
- Follow the project `AGENTS.md` **Deploy policy** preset, running ONE verification
  sequence for every local-merge preset: after the source check above (the
  tracked tree is already clean), `git switch <Delivery target>`; verify `git branch
  --show-current` equals that exact preset value; then stage the approved full head SHA using
  the configured method (`git merge --no-ff --no-commit <sha>` for `merge`, or
  `git merge --squash <sha>` for `squash`) → run the FULL required checks on the staged result,
  unless the checks-reuse rule below applies → fail ⇒ abort the merge or, for squash, run
  `git reset --merge HEAD`; report any tracked changes that remain and never run
  `reset --hard`/`clean`; pass ⇒ commit, then push/deploy exactly as the preset directs — one
  run, on the exact tree to be delivered. A squash commit has the target tip as its sole
  parent and exactly one body trailer `Jaxflow-Squash-Source: <approved-full-sha>`; it never
  amends, rebases, or rewrites source commits. `jaxflow merge` requires `--target <branch>` naming that destination;
  it is asserted against policy and cannot override it. Identical-command retries keep
  the same `--target`. Changing `--target` is a new approval, not a retry.
   - PR presets (`single-branch-pr`, `dual-branch-pr`) — jaxflow owns the whole delivery, no manual `gh` command. Per feature: once a
     diff review passes — or, for an eligible standalone short-path branch, once its
     checks and self-review pass — `jaxflow pr open <branch> --sha <sha> --target <Delivery target>
     --title "<text>"` opens the PR (no separate approval from the owner — opening delivers nothing but a
     preview); the merge question above is the ONE approval; on "yes", `jaxflow merge <branch>
     --sha <sha> --phase "<title>" --checks "<cmd>" --target <Delivery target>` looks up that
     PR, re-verifies its identity against the approval, runs the full checks on the pinned SHA
     (unless the checks-reuse rule below applies),
     and merges it on GitHub (`gh pr merge` with the project's `Merge method`/`Merge
     subject`, default `--merge` and the generated subject, never `--admin`/`--auto`; a
     configured squash/rebase applies to the GitHub-side delivery only and NEVER rewrites
     the reviewed source commits) — GitHub itself refuses the merge if a required check is missing,
     pending, or failing (the repo's branch protection requires the CI check — a one-time setting that
     jaxflow never applies). For `dual-branch-pr`, production promotion is separate: `jaxflow release` cuts a snapshot
     of the Delivery target and opens `release/<date>-staging-promotion` against the
     Production target; a DISTINCT agreement from the owner (see the production-promotion rule below)
     is required before running `jaxflow merge` on that release branch. `single-branch-pr` has no release step: the merged PR is the delivery. No local git merge
     happens for a PR preset at either step — the merge itself always happens on GitHub.
   - Checks run in the branch's registered worktree (`~/repos/<project>-<branch-slug>`), never in the
     control repo. A short-path branch with no build has none: the tech lead creates it
     (`git worktree add ~/repos/<project>-<branch-slug> <branch>` + the project setup from `AGENTS.md`)
     before asking for the merge; otherwise `jaxflow merge` refuses `checks-failed`. The short path
     skips spec and plan, not the worktree. For a PR preset this registered worktree is where
     checks run — distinct from any local staged tree.
   - Checks reuse (one rule, both paths). `jaxflow merge` skips its own checks run only when ALL hold:
     the SHA to be tested is the `verify.head_sha` of the branch's most recent diff review; `--checks`
     equals the verify command that build recorded; the build worktree's `tests.txt` holds one frame
     per recorded command (verify, then build) and EVERY frame is `EXIT: 0`; and the build worktree is
     clean (untracked files count). On a local preset the rule applies only when the target has not
     moved since the branch was cut (the merged tree is then byte-identical to the branch head); a
     moved target, an equal tip, or a `release/*` head always runs the checks. Anything else,
     including any lookup failure, runs the checks exactly as before: reuse never adds a refusal. The
     review's verdict is not test proof (the owner's approval gates the merge). `--recheck` forces the
     run. The `merge-approved` audit records `checks: reused|run|resumed`. A fast-forward means the
     approved sha is a strict descendant of the delivery target's pre-merge tip; an
     EQUAL tip is never treated as a fast-forward.
   - Delivery checks fallback (spec §3). On a PR preset, when reuse does not apply,
     `jaxflow merge` executes ONLY the supplied `--checks` string. Exact equality with
     the recorded Verify command is one reuse condition: when the reviewed SHA and valid
     complete evidence still match the delivery tree, pass the identical Verify string
     and confirm the recorded evidence also covers any required separate Build. When
     full coverage is needed — a standalone short path, a post-review fix without
     another review, missing build proof, a forced recheck or a different staged tree —
     supply complete checks at merge (`--checks "pnpm verify && pnpm verify:build"` for
     Jax OS; Verify alone when the project has no Build). Never trade required coverage
     for reuse; a failed check stops delivery.
   - `single-branch` — the sequence above into the configured `Delivery target`; `Merge method`
     may be `merge` (default) or `squash`. Push that target on pass. `dual-branch` keeps the
     existing merge-only behavior and rejects an explicit `Merge method`.
   - `dual-branch` — the sequence above into the `Delivery target`; push on pass.
   - A local-merge preset without a remote stops after the successful local delivery merge
     and reports `no remote delivery configured`. A DEV/TEST deployment is never a merge
     action — it exists only as builder verification under `agent-deploy-verify`.
- Use the project's commit convention (imperative, `feat:` / `fix:` / `docs:`
  prefixes); merge commit message: `feat: <phase title> (merge <approved-branch>)`.
- A squash delivery uses the same subject convention and approval, checks, audit, push, and
  cleanup gates. A retry recognizes only the current target tip with the exact generated
  subject, exactly one parent, and a body consisting of exactly one
  `Jaxflow-Squash-Source: <approved-full-sha>` trailer. The source branch must be absent or
  still at that SHA. A matching
  receipt on an older target ancestor refuses with `sha-mismatch`; it never creates a second
  delivery. After removing the worktree, cleanup deletes the source branch only if it still
  points at the approved SHA; otherwise it keeps the branch and reports why.
- `jaxflow merge` writes `.jax-os/status.md` (`stage: ship`) itself, §4.5/§5 of the jaxflow spec — no manual step here.
- Report the outcome so it reaches the owner: a PR preset ⇒ the PR URL; local-merge preset with
  a remote ⇒ the merge hash and pushed ref; local-merge preset without a remote ⇒ the
  local merge hash and `no remote delivery configured` — always plus the checks result
  you observed.

## NEVER

- Add a `Co-Authored-By` trailer. Ever.
- Deliver without the owner's agreement to the merge question for this branch and destination,
  asked while the branch was at the head being delivered — a clean review is not approval.
- Deliver (commit the merge, push, or open the PR) with failing checks. "Flaky" is a
  report, not an excuse.
- Push to any branch other than the approved branch (PR presets) or the preset's Delivery
  target (local-merge presets), or force-push anything.
- Promote to production under a phase merge approval. Production promotion (staging →
  main under `dual-branch-pr`, or any production deploy) requires a DISTINCT agreement from the owner
  to a separate question naming the exact production target (the tech lead pins the
  source SHA when asking); only then may
  the tech lead execute the project preset's promotion procedure. Production promotions
  always use `--merge` and the legacy generated subject, regardless of feature fields.
- Squash away, rewrite, or amend the reviewed SOURCE commits in a way that changes what was
  reviewed. Deliver what was approved — the reviewed head; an explicitly owner-approved
  eligible standalone short-path head; or, under `approve-with-changes`, the reviewed head
  plus only the listed eligible short-path fix commits mapped exclusively to accepted
  LOW/MEDIUM findings. Any ineligible fix or accepted HIGH requires a new full review
  round. An approved GitHub-side squash/rebase delivery does not modify the source branch.

## AUTHORITY OF INPUTS

The owner's approval is an authorization prerequisite only: their agreement to the tech lead's
merge question naming the branch and the destination (the tech lead pins the head SHA),
and it cannot relax this contract. Authority:
this contract → the project's `AGENTS.md` Deploy policy preset. A policy may narrow, and it
may override ONLY the named convention points: prose under `## Project conventions`
(commit subjects, PR titles, implementation branch naming), and `Merge method` /
`Merge subject` inside the selected Deploy policy preset block; omitted
conventions keep the Jax default and every other guarantee stays binding. A conflict, or an
incomplete approval, is a blocker to raise, never a gap to fill by invention. `--target`
cannot override the preset destination.

## OUTPUTS

- The delivery exactly as the preset dictates: a PR preset ⇒ the PR URL; local-merge preset
  with a remote ⇒ the merge hash and pushed ref; local-merge preset without a remote ⇒
  the local merge hash and `no remote delivery configured`.
- Updated `.jax-os/status.md`.
- One confirmation message: outcome + build/test evidence.

## DONE-WHEN

Delivery completed exactly per preset, status updated, confirmation delivered. Then
wait for the owner's next instruction — never chain into the next phase on your own.
