# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Single-binary **Go 1.26** backend (`-tags embedweb`) with pure-Go SQLite (`modernc.org/sqlite`) and in-process background workers (`jaxos serve --workers`).
- **Vite 8 / React 19 / React Router 7 / `use-intl`** SPA with Tailwind v4 and self-hosted Monaco ESM workers, embedded directly into the Go binary.
- Interactive 4-step **`jaxos setup`** TUI (Scan → Workspace → Agents & Integrations → Confirm & Install) with zero API-key/URL prompts, plus headless flags (`--non-interactive`, `--yes`, `--config`, `--dry-run`, `--check`, `--home`, `--json`).
- **`jaxos uninstall`** with backup-first removal of only Jax OS hook entries and state preservation by default (`--purge` to remove `$JAXOS_HOME`).
- **Antigravity (`agy`)** support: tech lead role, hook events, `jaxflow wait` reactive completion, Global Rules slot (`~/.gemini/config/AGENTS.md`), and Gemini quota meter.
- Embedded workflow contracts, skills, and hooks bundled directly in the `jaxos` binary.

### Changed

- Client preferences (`jax-os.theme`, `jax-os.locale`, `jax-os.sidebar`) use `localStorage` with a cookie fallback applied pre-mount, replacing SSR cookie rendering.
- CI checks updated to validate Go formatting (`gofmt`), `go vet`, `golangci-lint`, `govulncheck`, race tests, and the embedded single-binary build alongside static TypeScript/Vitest checks.

### Removed

- Next.js runtime, TypeScript backend server, and legacy Python workflow scripts (`scripts/`).

## [0.1.0] - 2026-10-09

First public release.

- Cockpit pages: Mission Control, Tokens, Health, Files, Kanban, tmux viewer and Settings, with a dark and a light theme and a mobile layout.
- `jaxflow` CLI: `review` (spec, plan or diff, always by the opposite runtime), `build` (own worktree, `--verify` re-run), `merge`, `status`, `result`, `cancel` and `doctor`.
- Agent hooks and skills for Claude Code and Codex; OpenCode as the builder runtime (`workflow/`).
- Every integration is off until switched on in Settings; a fresh install needs no external account.
- Loopback-only: every listener binds `127.0.0.1`; state lives in one local SQLite file; the UI polls, no websockets.
- Documentation: `README.md`, `INSTALL.md`, `docs/ARCHITECTURE.md`, `SECURITY.md`, `CONTRIBUTING.md`.
- Self-hosted Orbitron display font and the Relay/Axis brand assets.

[Unreleased]: https://github.com/rafachavantes/jax-os/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/rafachavantes/jax-os/releases/tag/v0.1.0
