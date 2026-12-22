# Installing Jax OS

Agent-executable end to end: every step is a command or a clearly marked
manual edit, and the last step (`jaxflow doctor`) tells you whether the result
is wired up.

## Prerequisites

- Linux with systemd user services (`jaxos setup` installs a user unit).
- Go ≥ 1.26 — the version pinned by `go.mod`.
- Node and pnpm per `.nvmrc`, `package.json`'s `engines`, and
  `packageManager` — use those pins, not a version from an old blog post.
- `tmux`, `git`, and `rg` on `PATH`.
- Agent CLIs: at least one of `claude`/`codex`/`opencode`/`agy` for the dashboard. `jaxflow build` needs `opencode`; `jaxflow review` needs `claude` or `codex`; Antigravity (`agy`) is supported as a tech lead with hooks and `jaxflow wait` completion.

## Pre-built binary (recommended)

The release pipeline publishes static `jaxos-linux-amd64` / `jaxos-linux-arm64`
binaries plus `checksums.txt` for every `v*` tag. On Linux, the hardened 1-liner
downloads `scripts/install.sh`, verifies it, and runs it (SHA-256 verified
install into `${HOME}/.local/bin`, `0755`):

```sh
(tmp=$(mktemp) && trap 'rm -f "$tmp"' EXIT && trap 'exit 130' INT && trap 'exit 143' TERM && code=$(curl -q -g -sS --proto '=https' --tlsv1.2 --max-redirs 0 -w '%{http_code}' https://raw.githubusercontent.com/rafachavantes/jax-os/main/scripts/install.sh -o "$tmp") && [ "$code" = "200" ] && sh "$tmp")
jaxos setup
```

Pin a specific tag with `JAXOS_VERSION=v0.2.0 sh install.sh` (or export it before
the 1-liner); the installer refuses to downgrade an existing newer install
unless the version is pinned explicitly.

Manual GitHub Release download with exact single-asset verification (fails if
the checksum entry is missing or duplicated):

```bash
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  cd "$tmp"
  curl -q -g -fsS --proto '=https' --tlsv1.2 -L https://github.com/rafachavantes/jax-os/releases/latest/download/jaxos-linux-amd64 -o jaxos-linux-amd64
  curl -q -g -fsS --proto '=https' --tlsv1.2 -L https://github.com/rafachavantes/jax-os/releases/latest/download/checksums.txt -o checksums.txt
  expected=$(awk '$2=="jaxos-linux-amd64"{c++; print} END{exit(c!=1)}' checksums.txt)
  printf '%s\n' "$expected" | sha256sum -c -
  mkdir -p ~/.local/bin
  install -m 0755 jaxos-linux-amd64 ~/.local/bin/jaxos
)
```

## Upgrading

`jaxos update` fetches the latest GitHub Release, verifies its SHA-256, atomically
swaps the running binary, re-syncs the embedded workflow skills with the newly
installed binary, and restarts `jaxos.service` only when it is active:

```text
jaxos update [--check] [--no-restart] [--force] [--home <dir>] [--json]
```

- `--check` — compare installed vs. latest without downloading or writing.
- `--no-restart` — never restart `jaxos.service`.
- `--force` — reinstall the same version or overwrite a local `dev` build; never downgrades.
- `--home <dir>` — override `$JAXOS_HOME` for the post-install skill sync.
- `--json` — machine-readable envelope.

The same command powers the read-only `/settings` → General "App updates" panel,
the Sidebar update badge, and `jaxflow doctor` advisories. `jaxos setup
--sync-skills` re-copies only the embedded workflow skills (the 3 skill trees in
`~/.claude`, `~/.codex`, `~/.agents`) and is safe to run at any time.

## Clone

```bash
export JAXOS_REPO="$HOME/repos/jax-os"   # default clone path; change it if you like
mkdir -p "$(dirname "$JAXOS_REPO")"
git clone https://github.com/rafachavantes/jax-os.git "$JAXOS_REPO"
cd "$JAXOS_REPO"
pnpm install --frozen-lockfile
```

Every later step that needs the checkout refers to `$JAXOS_REPO` — keep it
exported in the same shell, or re-export the same value.

## Build and install the binary

The SPA is embedded into a single Go binary:

```bash
pnpm build:web:embed
mkdir -p ~/.local/bin
CGO_ENABLED=0 go build -tags embedweb -o ~/.local/bin/jaxos ./cmd/jaxos
```

`~/.local/bin` must be on `PATH` for the `jaxos`, `jaxflow`, `jaxflow-hook`
and `jax-init` names to resolve: if `command -v jaxos` fails, add
`export PATH="$HOME/.local/bin:$PATH"` to your shell rc file and re-source it.

## Install the service, hooks and skills

```bash
jaxos setup
```

`jaxos setup` is the installer. Running it interactively opens a 4-step TUI
(**Scan → Workspace → Agents & Integrations → Confirm & Install**) that writes
`~/.config/systemd/user/jaxos.service` (`--port <port>` and
`Environment="PORT=<port>"`, default `3100`), merges the harness hook entries,
copies the workflow skills into the harness skill directories, creates the
`~/.local/bin` shims, and auto-exits with a completion card and Doctor summary.
The interactive TUI has **zero API-key or URL prompts** — secrets and runtime
URLs are configured in `$JAXOS_HOME/.env` (or headless `--config`), and
providers/integrations are managed later in `/settings` (and `/tools` → Agents).
Never hand-link skills with `ln -sfn`; re-run `jaxos setup` instead.

Headless and inspection flags for `jaxos setup`:

- `--check` — read-only preflight audit (no files modified)
- `--non-interactive`, `--yes` — skip the interactive TUI prompts
- `--config <path>` — apply declarative settings and optional env entries from a config file
- `--dry-run` — preview planned changes without writing
- `--home <dir>` — override `$JAXOS_HOME` (default `~/.jax-os`)
- `--json` — machine-readable output

To uninstall:

```bash
jaxos uninstall
```

`jaxos uninstall` supports `--yes`, `--non-interactive`, `--purge`, `--dry-run`,
`--home`, and `--json`. It removes the systemd unit, `~/.local/bin` shims,
copied skills, and **only** Jax OS's own hook entries (creating a backup first
before editing harness configs). `$JAXOS_HOME` (database, settings, `.env`) is
preserved by default unless `--purge` is passed.

To run the server in the foreground instead of the service:

```bash
jaxos serve            # default 127.0.0.1:3101
jaxos serve --port 3100
```

The server binds `127.0.0.1` only — never `0.0.0.0`.

## Secrets & runtime settings

`$JAXOS_HOME` is where the app keeps its own state; it defaults to `~/.jax-os`
and is only overridden if you export it.

`jaxos serve` and `jaxos.service` read **two sources only**, highest first:

1. the process environment (shell exports or systemd `Environment=` lines);
2. `$JAXOS_HOME/.env` (default `~/.jax-os/.env`) — a regular file owned by the
   user with mode `0600`, skipped if missing, symlinked, wrong owner or wrong
   mode.

Neither `.env.local` nor `~/.hermes/.env` is read.

**Secrets (6)** — create `$JAXOS_HOME/.env` (default `~/.jax-os/.env`), fill
in what you actually use, and lock it down:

```bash
mkdir -p ~/.jax-os
touch ~/.jax-os/.env
chmod 600 ~/.jax-os/.env
```

If you exported a custom `$JAXOS_HOME`, use that directory instead of
`~/.jax-os` in these commands (and in the table's `$JAXOS_HOME/.env`).

| Key | Purpose | Gates in `/settings` |
|---|---|---|
| `LINEAR_API_KEY` | Linear reads and writeback | `linear` |
| `OPENCODE_GO_API_KEY` | OpenCode GO usage token | `agents.opencode` |
| `NOTIFICATION_WEBHOOK_URL` | HMAC-signed notification target | `webhook` |
| `NOTIFICATION_WEBHOOK_SECRET` | Signing secret for that webhook | `webhook` |
| `TYPESAFE_API` | TypeSafe (Jev) key for the message classifier | `classifier` |
| `OPENROUTER_API_KEY_BUILDER` | API key for the classifier's fallback endpoint (OpenRouter unless `CLASSIFIER_FALLBACK_URL` points elsewhere) | `classifier` |

- **Boot-preloaded** (`LINEAR_API_KEY`, `OPENCODE_GO_API_KEY`, `TYPESAFE_API`,
  `TTYD_RO_URL`, `TTYD_RW_URL`): a non-empty process env value wins over
  `$JAXOS_HOME/.env`, while an empty process env value falls back to
  `$JAXOS_HOME/.env`. Loaded once at boot — restart `jaxos.service` after
  editing.
- **Hot-read per call** (`NOTIFICATION_WEBHOOK_URL`,
  `NOTIFICATION_WEBHOOK_SECRET`, `OPENROUTER_API_KEY_BUILDER`, `TYPESAFE_API`,
  `TTYD_RO_URL`, plus the optional `CLASSIFIER_FALLBACK_URL` /
  `CLASSIFIER_FALLBACK_MODEL`): an explicitly present process env value (even
  `""`) wins; otherwise `$JAXOS_HOME/.env` is read fresh on every call.

**Runtime settings (3)** — not secrets:

- `PORT` — never read from `$JAXOS_HOME/.env`. Precedence: `--port` flag >
  process env `PORT` > default `3101`. `jaxos setup` writes the port (default
  `3100`) into `jaxos.service`; for a manual `jaxos serve`, pass `--port` or
  export `PORT` in the shell.
- `TTYD_RO_URL` / `TTYD_RW_URL` — the ttyd listener addresses for the tmux
  viewer. Both are boot-preloaded (`TTYD_RO_URL` is also hot-read per call by
  the workflow poll worker). The interactive 4-step `jaxos setup` TUI has no
  API-key or URL prompts; set these in `$JAXOS_HOME/.env` (mode `0600`), the
  process environment, or headless `jaxos setup --config`, and manage settings
  and providers later in `/settings` (and `/tools` → Agents).

The complete key set, for a quick copy:

```text
<!-- env-keys:start -->
LINEAR_API_KEY
OPENCODE_GO_API_KEY
NOTIFICATION_WEBHOOK_URL
NOTIFICATION_WEBHOOK_SECRET
TYPESAFE_API
OPENROUTER_API_KEY_BUILDER
TTYD_RO_URL
TTYD_RW_URL
PORT
<!-- env-keys:end -->
```

### Data egress

Every integration is off by default; **off means zero reads and zero calls**.
One row per integration that ever leaves the box:

| Integration | Egress |
|---|---|
| `classifier` | Message tails / review-finding text / build-failure excerpts → TypeSafe (Jev); on a Jev failure → the configurable fallback endpoint (OpenRouter by default) |
| `webhook` | The configured URL, HMAC-signed payload, wherever the owner points it |
| `agents.*` | Read-only native OAuth files; no outbound call beyond the provider's own usage endpoint |
| `linear` / `github` | The named provider's own API, credentials from `$JAXOS_HOME/.env` or `gh auth` |

### ttyd, two worked examples

1. **Local browser.** ttyd bound to `127.0.0.1`,
   `TTYD_RO_URL=http://127.0.0.1:7681` — browser and server are the same
   machine, so loopback is the whole protection.
2. **Trusted remote.** `tailscale serve` (or an equivalent private tunnel)
   exposing ttyd to a browser on another device. Loopback bind plus Fetch
   Metadata is **not** authentication once a proxy is in front of it: whatever
   reaches the tunnel reaches ttyd's read-write endpoint too. The tunnel
   itself — Tailscale ACLs, a reverse-proxy auth layer — is the only real
   gate, and BOTH the RO and RW listeners need it, not just the one you
   remember to check. See [`SECURITY.md`](SECURITY.md) for the trust model.

## Local frontend development

`pnpm dev` serves the Vite frontend at **`http://127.0.0.1:5173`** and proxies
`/api` to `http://127.0.0.1:3101` by default (a separate dev Go backend). To
target an installed `jaxos.service` on port `3100` instead, run:

```bash
JAXOS_API_URL=http://127.0.0.1:3100 pnpm dev
```

The browser still opens `http://127.0.0.1:5173`.

## Settings

With the app running, open `/settings` → General and set `ownerName`, `locale`,
`reposRoot`, `vaultPath`, and `monitoredUnits`. Leave every integration off
until the secret it needs exists in `$JAXOS_HOME/.env`.

Then open `/settings` → Agents and pick the builder models. Jax OS ships none:
choose a connection and a model for both the Default and the Fallback profile and
save. Until then `jaxflow build` refuses with `agent-settings-uninitialized`.

The `classifier` integration is optional and stays off unless you enable it. It
sends the tail of an agent's last message to TypeSafe (Jev) to label the turn
done / needs input / blocked / waiting, using `TYPESAFE_API`. If the Jev call
fails it falls back to an OpenAI-compatible endpoint with
`OPENROUTER_API_KEY_BUILDER`; without that key the turn is simply left unclassified.
The fallback defaults to OpenRouter's chat-completions URL and model
`deepseek/deepseek-v4-flash-0731`; to use another provider or model, set
`CLASSIFIER_FALLBACK_URL` (`https://`, or loopback `http://`) and/or
`CLASSIFIER_FALLBACK_MODEL` in `$JAXOS_HOME/.env` or the process environment
(they are plain settings, not secrets, and are not listed in `.env.example`).

## Global rules

Open `/settings` → Jax Rules. On first run the canonical slot is seeded from
`workflow/templates/global-rules/canonical.md` plus, if you already had a
`CLAUDE.md`/`AGENTS.md` at `$CLAUDE_CONFIG_DIR/CLAUDE.md` /
`$CODEX_HOME/AGENTS.md` (or `~/.claude/CLAUDE.md` / `~/.codex/AGENTS.md` when
those variables are unset), an "imported" block holding that content
as-is, apart from the same whitespace normalization every rule edit gets. The
Claude/Codex/opencode/Antigravity (`agy`, from
`workflow/templates/global-rules/agy.md`) exception slots are seeded from the
matching starter files in the same directory. Nothing is written to
`~/.claude/CLAUDE.md`, `~/.codex/AGENTS.md`, `~/.config/opencode/AGENTS.md`, or
`~/.gemini/config/AGENTS.md` until you review each slot in the tab and click
Apply.

### Project conventions amendment

`jax-init` asks a project for its commit/PR/branch conventions and records them in that
project's `AGENTS.md`. Defaults keep working unchanged. Before writing nondefault
conventions, the skill checks for this exact amendment in the current tech lead's
effective instructions and every enabled managed destination, normalizing only line
endings and paragraph wrapping:

```text
Project conventions may override only commit subjects, PR titles, implementation branch naming, delivery merge method, and generated delivery commit subject; omitted conventions retain Jax defaults and all other guarantees remain binding.
```

The former wording, `PR merge method`, remains valid for previously supported
nondefault conventions. Local squash requires the expanded wording above in every
enabled instruction destination. Existing personal canonical rules are not replaced
by starter-template updates: save the amendment and apply it to the enabled agents.

Apply it through `/settings` -> Jax Rules (canonical edit, or an exception slot for an
enabled destination) and keep the existing default values. `INSTALL` and the skill's
fixture/manual transcript checks exercise the dialogue, never the installer's real
instruction files: nothing here edits `~/.claude/CLAUDE.md`, `~/.codex/AGENTS.md`,
`~/.config/opencode/AGENTS.md`, `~/.gemini/config/AGENTS.md`, or the Jax Rules
database automatically.

### Delivery merge method

For main-only projects without PRs, choose `single-branch` and set this line inside
its selected Deploy policy block in the project's `AGENTS.md`:

```markdown
- Merge method: `squash`
```

Omission or `merge` retains the existing merge commit. Squash creates one delivery
commit, preserving the reviewed source commits and the same approval, checks, audit,
and push gates. `jax-init` asks for this choice; its CLI has no separate merge-method
flag. PR presets retain `merge`/`squash`/`rebase`/`auto`; other local presets cannot
set this field. See `jaxflow merge --help`, `jax-init --help`, and
`workflow/contracts/merge-contract.md` for the delivery and retry rules.

### Direct preset and local project profiles

Projects that execute changes directly in an external platform, or that cannot use a
Git builder pipeline, initialize with the `direct` preset instead:

```text
jax-init --preset direct [--no-git] [--profile <name>] --path <path> --name "<name>" \
  --stack other --threat-model <mode>
```

Reusable local project profiles live at `$JAXOS_HOME/profiles/<name>.md` (default
`~/.jax-os/profiles/<name>.md`); `<name>` must match `[a-z0-9]+(?:-[a-z0-9]+)*`
(1–64 chars). `jax-init` validates the profile's regular-file and symlink containment
but never writes the project's `AGENTS.md`: complete the guidance there with a
`## Deploy policy` declaring `**Preset: `direct`**` (and optionally
`- Profile: `<name>``), which the `jax-init` skill does on its Step 4. Record progress and
verification evidence with `jaxflow record` (see `workflow/contracts/direct-workflow-contract.md`).

Apply the updated global-rule wording on existing installations through `/settings` →
Jax Rules (explicit, audited, backup-first); the installer only seeds missing slots on
boot.

### Git commit hook

`jax-init` installs its `commit-msg` hook in the repository's native Git metadata
(shared by linked worktrees). It never creates `.githooks/` and never writes
`core.hooksPath`; an existing hook route or a hook supplied by a Git template is
preserved and reported instead.

### Updating existing installations (verification and short-path rules)

Existing populated `rule_docs` rows are preserved on startup (`internal/db/startup.go`):
boot seeding fills missing slots only, and skill sync copies only the embedded workflow
skills (`internal/setup/apply.go`). Neither propagates changed global rules. Run this
operator checklist separately
under the usual approval rules — no live sync, deploy or service restart is implied by
a code change:

1. **Roll out the approved binary** (rebuild/install per the repo, or the approved
   `jaxos update` / `jaxos setup` path). Keep it separate from the repository change.
2. **Sync embedded skills** with the new binary (`jaxos setup --sync-skills`, or the
   automatic post-update sync).
3. **Compare and apply only the changed rule sections** in `/settings` → Jax Rules
   (explicit, audited, backup-first). Preserve custom sections and previously
   imported/customized instructions; do not replace a populated slot wholesale.
4. **Verify every enabled destination** (`~/.claude/CLAUDE.md`, `~/.codex/AGENTS.md`,
   `~/.config/opencode/AGENTS.md`, `~/.gemini/config/AGENTS.md`, and any other enabled
   managed destination) shows the updated canonical Workflow and runtime guidance.
   The binary installed in step 1 contains the updated role contracts.
5. **Reconcile Jax OS's own local project guidance outside Git**: update command
   references to `pnpm verify` / `pnpm verify:build`, the old short-path size
   thresholds and the PR ordering (short-path branches open a PR after checks and
   self-review). Never commit local instructions or edit managed blocks directly.
6. **For other repositories**, follow each owner's own instructions: add that
   project's Verify command under Commands, adopt the low-risk short-path policy only
   where the owner agrees, and leave unowned projects intact.
7. **Document the rollout result** — what was synced/applied, which destinations were
   verified, and any remaining acceptance gaps — in the project handoff or PR.

## Verification

With the app running (service or `jaxos serve`):

```bash
jaxflow doctor
```

It is read-only, prints one line per check, and exits 0 iff every required
check passes. An integration-gated check (for example `cli:gh`) is required
only while that integration is on, so a fresh install with every integration
off is expected to pass with those checks showing as not required. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) for the local check commands, and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for how the pieces fit
together.
