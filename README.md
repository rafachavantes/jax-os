# Jax OS

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="public/brand/logo-dark.svg">
    <img alt="Jax OS" src="public/brand/logo-light.svg" width="320">
  </picture>
</p>

<h3 align="center">The governed cockpit for 24/7 autonomous coding agents on your devbox.</h3>

<p align="center">
  Run Claude Code, Codex, OpenCode and Antigravity around the clock without babysitting terminals. Every spec, plan and diff passes a cold review by the other model, tests re-run independently in isolated worktrees, and nothing merges without your logged approval — from a laptop or a phone.
</p>

<p align="center">
  <a href="https://github.com/rafachavantes/jax-os/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/rafachavantes/jax-os/actions/workflows/ci.yml/badge.svg?event=pull_request"></a>
  <a href="https://github.com/rafachavantes/jax-os/releases"><img alt="Release" src="https://img.shields.io/github/v/release/rafachavantes/jax-os"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/rafachavantes/jax-os"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/mission-control-dark.png">
    <img alt="Jax OS Mission Control: active projects with pipeline stages, running agents, and merges waiting for owner approval" src="docs/screenshots/mission-control-light.png" width="900">
  </picture>
</p>

---

## Why Jax OS

Coding agents are fast until you try to run several of them unattended across real repositories. Left alone, an agent grades its own homework, claims tests passed when they did not, and leaves you juggling terminal windows to figure out what is stuck and what actually needs a human decision.

Jax OS turns a dedicated Linux devbox into a **governed 24/7 engineering cockpit**:

- **Autonomous missions, under control.** Declare a multi-phase objective (`jaxflow mission`) with milestones and walk away. Agents keep building on your devbox around the clock while Mission Control surfaces only what needs your input (`needs-you`, `stuck`, `working`, `idle`).
- **Cross-model cold reviews.** Whoever writes a spec, plan or diff never reviews it. A Claude-written document is reviewed cold by Codex (and vice versa), with Antigravity (`agy`) supported as tech lead. `HIGH` findings block delivery automatically ([`workflow/contracts/`](workflow/contracts/)).
- **"Stopped" is not "done."** `jaxflow build` reserves an isolated git worktree, enforces a file whitelist on the builder, and re-runs your own `--verify` command independently before recording success.
- **Hard guardrails & logged merge gate.** Reads are the default; external mutations happen only on an explicit owner trigger and are written to a local SQLite audit log. `jaxflow merge` pins the exact approved commit SHA and runs only after you say yes ([`merge-contract.md`](workflow/contracts/merge-contract.md)).
- **Your subscriptions, zero token resale.** Drive the agent CLIs you already authenticate with locally — Claude Code, Codex, OpenCode and Antigravity — with unified quota meters and native token/cost analytics.
- **Built to run 24/7 on a modest VPS.** One **41 MB** static Go binary with an embedded React SPA (`~2 ms` startup, `~112 MB` RAM), pure-Go SQLite, zero Node or Python in production, loopback-only listeners, and zero telemetry ([`SECURITY.md`](SECURITY.md)).

---

## How the governed pipeline works

```text
┌───────────────┐   ┌─────────────────┐   ┌──────────────────┐   ┌──────────────────┐   ┌────────────────┐
│ mission/spec  │──▶│  cold review    │──▶│  isolated build  │──▶│   verify + diff  │──▶│ approved merge │
└───────────────┘   └─────────────────┘   └──────────────────┘   └──────────────────┘   └────────────────┘
  you + tech lead     jaxflow review        jaxflow build          re-run --verify +      jaxflow merge
                      (opposite model)      (git worktree +        cold diff review       (pinned SHA +
                                             file whitelist)                               audit log)
```

1. **Plan with guardrails:** Specs and implementation plans go through a cold review by the opposite model runtime before a builder ever touches code.
2. **Build in isolation:** `jaxflow build` reserves its own git worktree, hands the plan to an OpenCode builder profile (Default or Fallback), and verifies the result itself with your `--verify` and `--build` commands.
3. **Approve from anywhere:** Review status, pending questions, and ready-to-ship branches from your desktop or phone. Approve a merge with one explicit confirmation; every decision is audited locally.

Projects whose work lives in an external platform, or that execute directly without a Git builder pipeline, can use the `direct` deploy preset instead: `jax-init --preset direct [--no-git] [--profile <name>]` bootstraps the project, reusable local project profiles live in `$JAXOS_HOME/profiles/` (defaulting to `~/.jax-os/profiles/`), execution follows [`direct-workflow-contract.md`](workflow/contracts/direct-workflow-contract.md), and progress is tracked honestly with `jaxflow record`. Publishing or deploying to Production/Live still requires explicit owner approval.

---

## Inside the cockpit

- **Mission Control:** Multi-project board driven by git state and live agent hooks — active mission progress, inbox strip for pending questions/approvals, PR status, and one-tap merge gates.
- **Token Intelligence:** Live 5-hour and weekly subscription quota rings alongside historical token and cost analytics across Claude Code, Codex, OpenCode and Antigravity.
- **Server Health & Diagnostics:** Real-time and 90-day CPU, memory, disk, systemd unit, and Docker telemetry for your devbox — plus `jaxflow doctor` for environment checks.
- **Multi-Repo File Explorer:** Self-hosted Monaco Editor (zero external CDN), ripgrep search, QuickOpen, and strict server-side allowlist enforcement.
- **Live Terminal Mosaic & Audited Control:** Watch multiple running agent sessions side by side in read-only mode, with explicit audited Take Control / Release Control when you want to step in.
- **Cross-Agent Governance:** Canonical global rules synced across harnesses with per-agent exception slots, plus unified MCP server, skill, plugin and hook inventory.

<p align="center">
  <img alt="Token Intelligence: usage and cost per model over time" src="docs/screenshots/tokens-dark.png" width="440">
  <img alt="Server Health: CPU, memory, disk and service status" src="docs/screenshots/health-dark.png" width="440">
  <img alt="Mission Control on a phone" src="docs/screenshots/mobile-mission-control-dark.png" width="180">
</p>

Light theme: [Mission Control](docs/screenshots/mission-control-light.png), [Tokens](docs/screenshots/tokens-light.png), [Health](docs/screenshots/health-light.png), [mobile](docs/screenshots/mobile-mission-control-light.png).

---

## Agent support matrix

| Runtime | Mission Control & hooks | `jaxflow build` | `jaxflow review` |
|---|---|---|---|
| **Claude Code** | yes (hooks + `asyncRewake` callbacks) | no | yes |
| **Codex** | yes (hooks + `codex queue` callbacks) | no | yes |
| **OpenCode** | usage meter & provider routing | yes (Default & Fallback builder profiles) | no |
| **Antigravity (`agy`)** | yes (tech lead, hooks, `jaxflow wait`, Gemini quota meter) | no | no |

Each agent has its own switch in `/settings`. One agent is enough for the cockpit; full `build` + cross-model `review` uses OpenCode plus Claude Code or Codex.

**Builder profiles:** Jax OS ships no hardcoded builder model. Before your first `jaxflow build`, open `/settings` → Agents, connect an OpenCode provider, and save your Default and Fallback profiles.

**Message classifier (optional, off by default):** Enable the `classifier` integration to classify ambiguous agent stops (finished, question, blocked, waiting) using a configured classifier endpoint with an OpenAI-compatible fallback. See [`INSTALL.md`](INSTALL.md#secrets--runtime-settings).

---

## Quick start

Install the pre-built Linux binary (`amd64`/`arm64`) with the hardened 1-liner, then run setup and keep it current with `jaxos update`:

```sh
(tmp=$(mktemp) && trap 'rm -f "$tmp"' EXIT && trap 'exit 130' INT && trap 'exit 143' TERM && code=$(curl -q -g -sS --proto '=https' --tlsv1.2 --max-redirs 0 -w '%{http_code}' https://raw.githubusercontent.com/rafachavantes/jax-os/main/scripts/install.sh -o "$tmp") && [ "$code" = "200" ] && sh "$tmp")
jaxos setup
jaxos update --check   # compare installed vs. latest; `jaxos update` applies it
```

Prefer building from source? Jax OS compiles its web UI, workflow contracts, hooks and skills into a single static Go binary — no Node or Python runtime required in production:

```bash
git clone https://github.com/rafachavantes/jax-os.git
cd jax-os
pnpm install --frozen-lockfile
pnpm build:web:embed
CGO_ENABLED=0 go build -tags embedweb -o ./jaxos ./cmd/jaxos
./jaxos setup
```

`jaxos setup` launches a 4-step interactive TUI (**Scan → Workspace → Agents & Integrations → Confirm & Install**) with zero API-key or URL prompts. It installs the `jaxos.service` systemd user unit, wires agent hooks, copies embedded workflow skills, creates the CLI shims (`jaxflow`, `jaxflow-hook`, `jax-init`), and finishes with a Doctor summary. Run `jaxos uninstall` (`--purge` to also remove state) at any time.

Verify the full wiring with:

```bash
jaxflow doctor
```

Requirements: Linux with systemd user services, Go 1.26+, Node/pnpm (build time only, pinned in `.nvmrc` and `package.json`), `tmux`, `git`, `rg`, and at least one supported agent CLI. See [`INSTALL.md`](INSTALL.md) for the step-by-step walkthrough.

**Offline workflow-state repair:** `jaxos rebuild-workflow [--home DIR]` recomputes only the derived `workflow_run_state` and `workflow_session_state` projections from retained workflow events, claims and registrations. It is owner-managed offline maintenance: stop the service and pause running builds first, and take a fresh backup of `jaxos.db` before running it. The command requires exclusive access to an existing schema-21 database and refuses to run while the service or another writer holds the database, when the schema version is unsupported, or when the database is missing. Rebuilding derived state does not restore a full backup: it repairs stale or corrupted projections without touching original events, claims, registrations or audit history, while recovering lost or damaged source records requires restoring that backup with the prior binary.

**Antigravity live subagent count (opt-in):** Antigravity (`agy`) can report its running subagents to Mission Control. Wrap your current `statusLine.command` in the existing settings JSON object, keep the other options, and shell-quote the previous command:

```json
{"statusLine": {"command": "exec jaxflow-hook agy-statusline -- '<previous command>'", "stack_with_default": true}}
```

Keep `stack_with_default` so the built-in display stays visible. With no previous command, use `exec jaxflow-hook agy-statusline` and omit `--` and its argument. The wrapper passes the command's stdin, stdout, stderr and exit status through unchanged and posts a best-effort native count for the live `agy` producer; the card keeps the count while that process is alive, even through a quiet wait. To trial it in isolation, copy your settings to a temporary file and start a fresh CLI in a tmux pane with `agy --settings <file>`. To opt out, restore the original command/settings and reopen the shell agent.

---

## Core vs. integrations

Everything runs locally on your host. Integrations stay off by default and perform zero calls until enabled in `/settings`:

- **Core (no external accounts):** `jaxos` binary, Mission Control, `jaxflow` orchestration CLI, Files (Monaco), Server Health, Token usage, Jax Rules, and Inventory.
- **Opt-in integrations:** Linear (board & writeback), GitHub (`gh` PRs & status), `ttyd` (live terminal view), notification webhook (AFK alerts), turn classifier, and notes vault.

---

## Trust model

Jax OS is built for **one owner on one trusted host**: loopback bind (`127.0.0.1`) everywhere, local SQLite state, server-side path canonicalization for file access, and no public or multi-tenant deployment. Expose remotely only through a private tunnel or authenticated reverse proxy (such as Tailscale Serve). See [`SECURITY.md`](SECURITY.md) for scope and reporting.

---

## Documentation

| Document | What it covers |
|---|---|
| [**INSTALL.md**](INSTALL.md) | Step-by-step installation, secrets, and `jaxflow doctor` |
| [**docs/ARCHITECTURE.md**](docs/ARCHITECTURE.md) | Runtime architecture, collector boundaries, and system invariants |
| [**SECURITY.md**](SECURITY.md) | Trust model, threat scope, and vulnerability reporting |
| [**CHANGELOG.md**](CHANGELOG.md) | Release history |
| [**CONTRIBUTING.md**](CONTRIBUTING.md) | Local checks and review workflow |
| [**CODE_OF_CONDUCT.md**](CODE_OF_CONDUCT.md) | Community guidelines |
| [**docs/brand.md**](docs/brand.md) | Logo, mark, and typography |
| [**workflow/contracts/**](workflow/contracts/) | Role contracts enforced by `jaxflow` runs |

---

## Acknowledgements

Built with Claude Code, Codex, OpenCode, and Antigravity. The display font is [Orbitron](https://github.com/google/fonts/tree/main/ofl/orbitron) under the SIL Open Font License (`src/fonts/OFL.txt`).

## License

MIT — see [`LICENSE`](LICENSE).
