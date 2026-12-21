# Agent Settings Contract

Cross-language schema for `~/.jax-os/agent-settings.json` (schema_version 2, with a
backwards-compatible read of schema_version 1 and no read-time rewrite). Go and TypeScript
(`internal/agentsettings/` and `src/lib/agent-settings.ts`) must accept and reject the
same bytes; shared fixtures under `workflow/fixtures/` lock both languages together.
Part 2's UI writer is the only production publisher; this runtime batch is a consumer.

## File

- Production path: `~/.jax-os/agent-settings.json`. Readers may take a path for tests;
  there is no public `--settings` flag.
- Cap 128 KiB. Valid UTF-8. Regular file, owning uid, mode `0600`.
- No symlink on the file or any parent. Reads never create the file.
- Only ENOENT is uninitialized (legacy dispatch continues). Permissions, symlinks,
  non-files, oversized input, malformed JSON, unknown versions, and schema defects
  are named refusals — never silent defaults.

## Refusal codes

| Code | When |
| --- | --- |
| `agent-settings-uninitialized` | Managed builder flags before the file exists |
| `agent-settings-malformed` | JSON/schema/UTF-8/duplicate-key/non-finite/unknown-version defects |
| `agent-settings-too-large` | More than 128 KiB |
| `agent-settings-symlink` | File or parent is a symlink |
| `agent-settings-permissions` | Wrong owner or mode other than `0600` |
| `agent-settings-not-file` | Exists but is not a regular file |
| `agent-settings-override` | Builder name/model/effort override after activation |
| `agent-settings-source-changed` | Native `opencode.json`/`opencode.jsonc` bytes no longer match `source_revisions`, or a POST body does not match the OpenCode-on/off request shape |
| `agent-profile-conflict` | Saved profile disagrees with effective native alias/model/variant/routing |
| `reviewer-invalid` | `--reviewer` is not `claude`, `codex`, or `agy` |
| `reviewer-agent-disabled` | Requested or configured reviewer runtime is switched off in `/settings` -> General |
| `no-reviewer-agent` | None of Claude Code, Codex, or Antigravity is switched on |
| `reviewer-effort-invalid` | Reviewer CLI effort not in the resolved executor's set |
| `reviewer-model-invalid` | Reviewer CLI model fails the model grammar |

Errors are these codes only. Never interpolate raw settings, env values, or SDK options.

## Document

Snake_case keys in both languages. Exact root keys, no extras. v2 writes:

```
schema_version, revision, reviewers, reviewer_routing, builders, source_revisions
```

- `schema_version` is the strict integer `2` on write; readers also accept strict
  integer `1` (reject bool/float/`1.0`/`2.0`/`1e0` and other versions). Readers never
  rewrite the file: v1 stays v1 on disk until an explicit `/settings` save upgrades it to
  v2. v1 documents must use exact v1 keys (`reviewer_routing` and `reviewers.agy` are
  rejected) and a non-null `builders` object; they decode in memory with
  `reviewers.agy = {model: "gemini-4-neon", effort: "high"}` and
  `reviewer_routing = {claude: "codex", codex: "claude", agy: "codex"}`, retaining
  `schema_version: 1`. Reconcile, provider-only mutations, `RepublishSettings`, and
  `PublishOpenCodeCandidateUnderLock` preserve v1 on disk once the file is v1; only an
  explicit `action: "save"` upgrades to v2.
- `revision` is 32 lowercase hex, generated anew by the writer.
- Duplicate JSON keys, `NaN`, `Infinity`, and `-Infinity` are malformed.

### Reviewers

Keyed by reviewer **executor** (`claude`, `codex`, `agy`), never the caller. In v2 all
three executors are required; each value is exactly `{model, effort}`.

`reviewer_routing` has exact keys `claude`, `codex`, `agy`; each value is one of
`"claude"`, `"codex"`, or `"agy"`, selecting the enabled reviewer runtime for that tech
lead. Same-runtime routing (`claude` -> `claude`) is an intentional cold session, never a
fallback label. On an uninitialized or v1 install, `DefaultReviewerRouting(agents)` picks
the first enabled runtime in each lead's cross-model preference order (`claude`:
`codex, agy, claude`; `codex`: `claude, agy, codex`; `agy`: `codex, claude, agy`),
falling back to the first preference when none is enabled.

`jaxflow review --reviewer <claude|codex|agy>` overrides routing for one run. A disabled
configured or requested runtime refuses `reviewer-agent-disabled` with the enabled
reviewers listed; an unknown value refuses `reviewer-invalid`. There is no silent
fallback. CLI `--model`/`--effort` replace only that field; the other still comes from the
resolved executor and saved `reviewers.<runtime>`. With the file absent, bootstrap
defaults apply.

Reviewer effort cannot be null.

| Executor | Default model / effort | Allowed efforts |
| --- | --- | --- |
| Codex | `gpt-5.6-luna` / `xhigh` | `minimal`, `low`, `medium`, `high`, `xhigh` |
| Claude | `sonnet` / `xhigh` | `low`, `medium`, `high`, `xhigh`, `max` |
| Antigravity (`agy`) | `gemini-4-neon` / `high` | `low`, `medium`, `high`, `xhigh` |

### Builders

In `schema_version: 2`, `builders` is either `null` (OpenCode off / no builders
configured yet) or an object with both `default` and `fallback`. In v1 it must be a
non-null object. When OpenCode is off (`agents.opencode == false`), `POST` preview/save
takes a pure reviewers-only path: it reads/writes only `agent-settings.json`, never
touches OpenCode files or catalogs, preserves existing `builders` and `source_revisions`
verbatim (or writes `builders: null` and absent source revisions on first activation),
and refuses request-shape mismatches (`builders` present while OpenCode is off, or
missing/`null` while OpenCode is on) with `agent-settings-source-changed`. Each builder
profile is exactly:

```
connection, model, effort, credential, routing
```

No `adapter`, `base_url`, `model_config`, or other copies of native config.

- `connection`: `[A-Za-z0-9][A-Za-z0-9_-]{0,63}`
- `model`: nonempty, ≤256 UTF-8 bytes, no whitespace/control, no leading dash; non-ASCII allowed
- `effort`: `[A-Za-z0-9._-]{1,64}` or `null` for a non-reasoning model
- After activation, selection is always runtime `opencode-builder` plus profile
  `default` or `fallback`. `--fallback` selects Fallback. Legacy builder names and
  builder `--model`/`--effort` refuse `agent-settings-override`.

### Credential

Exactly `{"kind":"native"}` or `{"kind":"env","env":"..."}`.

`env` is `JAX_PROVIDER_[A-Z0-9_]+_API_KEY` or a verified native provider API-key
name (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `XAI_API_KEY`,
`DEEPSEEK_API_KEY`, `GOOGLE_GENERATIVE_AI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`,
`MISTRAL_API_KEY`, `TOGETHER_API_KEY`, `CEREBRAS_API_KEY`, `COHERE_API_KEY`,
`FIREWORKS_API_KEY`, `PERPLEXITY_API_KEY`). Never `PATH`, `HOME`, webhook tokens, or
arbitrary selectors. Native credentials stay native; do not read
them into this document. The named env var's actual value lives in `$JAXOS_HOME/.env`,
never in this file.

### Routing

`null` (non-OpenRouter, checked against effective config at launch) or an object
whose required keys are `sort` (`price`) and `allow_fallbacks` (boolean). Optional:
`preferred_min_throughput`, `preferred_max_latency`, `max_price`, `only`, `ignore`,
`quantizations`. Reject `order`, `models`, and any other key. Empty optional controls
are omitted.

- A percentile object has exactly one of `p50`/`p75`/`p90`/`p99` → positive finite number
- `max_price` uses only `prompt`/`completion` → nonnegative finite USD-per-million
- `only`/`ignore`: ≤128 unique IDs, each ≤256 chars, no whitespace/control, no overlap
- `quantizations`: a non-empty array of unique strings, each one of `int4`, `int8`,
  `fp4`, `mxfp4`, `nvfp4`, `fp6`, `fp8`, `mxfp8`, `fp16`, `bf16`, `fp32`, `unknown`
  (OpenRouter's `provider.quantizations` wire order). Only providers reporting one of
  the allowed levels are eligible; absent means no filter.

### Source revisions

Exact keys `opencode.json` and `opencode.jsonc` (filenames, never paths). Each value
is `absent` or a 64-hex SHA-256 of the complete source bytes. Stale-source token, not
a credential hash. Never expose source bytes.

## Writer activation (Part 2)

The `/settings` → Agents UI is the only production publisher. Hold
`~/.jax-os/agent-settings.lock` (`LOCK_EX|LOCK_NB`, no-follow, owner-only) only
while revalidating and committing. Stage/validate first, write the two native aliases
(`jaxflow-builder-default`, `jaxflow-builder-fallback`), publish this document last.
If settings and projection revisions disagree, refuse launch until reconciliation.

Never bootstrap this file from a test, migration, probe, page read, or convenience
command; fixtures use throwaway roots. Provider/model edits before the first reviewed
`/settings` → Agents save leave the file absent. Native-credential saves need no host provisioning.
A `{"kind":"env","env":<NAME>}` binding reads its value from `$JAXOS_HOME/.env`;
replacing a shared secret affects every connection that uses it, including consumers
outside Jax.

The reviewers-only path is also first activation when `agents.opencode == false`: it
writes only `agent-settings.json` and leaves OpenCode files untouched.

Partial first activation (`activation-pending`) leaves managed aliases without
authority — reconcile or repair; projected native state is not published. Stale
editor/source revisions refuse `agent-settings-source-changed`; re-read and
explicitly save or reconcile. No automatic cross-profile fallback, historical
replay, or silent transport downgrade.

Until this file exists, `--fallback` and `--resume` refuse
`agent-settings-uninitialized` and so does any other build: there is no factory builder
model and no legacy `--builder`/`--model` path. After it exists, Default/Fallback are the authority. Runtime never creates the file.

### Supported transports

Writer, schema, and alias coverage in `internal/agentsettings/` covers the three supported adapters below: OpenAI-compatible (`TestSaveConnectionPreservesJSONCComments` and `TestSaveSettingsPublishesAliasesAndSanitizesSnapshot` in `internal/agentsettings/mutate_test.go`), xAI (`TestSaveModelInheritsCatalogAndPrefersNativeOverride` in `internal/agentsettings/remediation_test.go`), and OpenRouter (`TestRejectedSaveLeavesFilesUntouched` in `internal/agentsettings/remediation_test.go` and `TestDecodeAgentSettingsStrict` in `internal/agentsettings/schema_test.go`):

| Adapter | npm | Effort on the wire | Routing |
| --- | --- | --- | --- |
| OpenRouter | `@openrouter/ai-sdk-provider` | nested `reasoning.effort` | price-only object |
| xAI | `@ai-sdk/xai` | `reasoningEffort` | `null` |
| OpenAI-compatible | `@ai-sdk/openai-compatible` | `reasoningEffort`, or none (`null`) | `null` |

Unknown adapters/effort templates stay visible as `unsupported-transport` and cannot
activate. Endpoint comparison uses a 30-minute observation window; missing metrics
stay null and never loosen a saved routing draft.

### OpenRouter endpoint comparison

The endpoint route (`/api/opencode-providers/endpoints`) only compares an
`openrouter` connection whose model is configured on that connection. It resolves
the selected connection's own credential — native through the private
`read-credential` reader (never a guessed vendor env name), or an
`{"kind":"env","env":<NAME>}` binding through the same protected path — and sends
no key to any other fetch. OAuth-only connections and connections without a usable
credential are `unavailable`, never a probe of a foreign key. The cache is keyed by
connection, model and non-secret credential identity/revision (the source revision
for native, the hash of the env value for an env binding); it is invalidated on the
next credential registration/replacement, so a rotated key does not reuse stale
endpoint data. Metadata reads stay bounded and
never write a credential.

The `/settings` → Agents preview renders the returned before/after profile bindings and affected
source files, not just a success flag. Before the first settings activation, an
explicit preview acknowledgement unlocks the activation save; an unchanged draft on
uninitialized settings can then be activated, while an unchanged initialized
settings save remains a no-op.

## Launch, credentials, resume

Fresh managed builds use Default unless `--fallback`. Resume is
`jaxflow build --resume <run_id> [--fallback]`: only the profile NAME is reused;
model/effort/routing/credential resolve again at child start from current settings
and current native OpenCode config. No historical replay, per-run alias, or automatic
cross-profile retry.

`{"kind":"native"}` leaves credentials in OpenCode; jaxflow does not look them up.
An `{"kind":"env","env":<NAME>}` binding injects only the named key, read from
`$JAXOS_HOME/.env`, into the sealed child env. Parent env is unchanged. Keys never
appear in argv, logs, manifests, reports, or callbacks.

Conflicting effective config is refused, not repaired. Resume keeps retained
tracked/untracked work, prior reports, and the original diff base; a checkpoint
mismatch refuses rather than reset/clean/stash. New run id, report, and callback.

`status`/`result` label persisted `launch_selection` as **resolved selection**
(real model; effort or `n/a`). That record is observation only: it is not proof
`os/exec` started a child, and it is never the next attempt's runtime input.
