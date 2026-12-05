package setup

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/charmbracelet/huh"
)

func (m *TUI) identityForm() *huh.Form {
	owner := huh.NewInput().
		Title("Owner name").
		Description("Shown in the cockpit header").
		Value(&m.cfg.OwnerName)

	locale := huh.NewSelect[string]().
		Title("Locale").
		Description("Interface language for the dashboard").
		Options(
			huh.NewOption("pt-BR", "pt-BR"),
			huh.NewOption("en-US", "en-US"),
		).
		Value(&m.cfg.Locale)

	repos := huh.NewInput().
		Title("Repos root").
		Description("Directory containing your git repositories").
		Value(&m.cfg.ReposRoot)

	vault := huh.NewInput().
		Title("Vault path (optional)").
		Description("Obsidian vault or notes folder browsable in /files — leave blank to skip.").
		Value(&m.cfg.VaultPath)

	port := huh.NewInput().
		Title("Loopback port").
		Description("Local HTTP port on 127.0.0.1 (default 3100)").
		Value(&m.portText).
		Validate(func(raw string) error {
			value, err := strconv.Atoi(strings.TrimSpace(raw))
			if err != nil || value < 1 || value > 65535 {
				return fmt.Errorf("port must be between 1 and 65535")
			}
			return nil
		})

	return huh.NewForm(huh.NewGroup(owner, locale, repos, vault, port)).
		WithTheme(jaxosHuhTheme(m.theme.noColor)).
		WithShowHelp(false).
		WithWidth(cardOuterWidth(m.width))
}

func (m *TUI) agentsForm() *huh.Form {
	agents := huh.NewMultiSelect[string]().
		Title("Coding agents").
		Description("Select the AI CLIs installed on this host").
		Options(
			huh.NewOption("Claude Code — Anthropic CLI", "claude"),
			huh.NewOption("Codex — OpenAI CLI", "codex"),
			huh.NewOption("OpenCode — Open-source builder runtime", "opencode"),
			huh.NewOption("Antigravity (agy) — Google Gemini CLI", "agy"),
		).
		Value(&m.cfg.Agents)

	integrations := huh.NewMultiSelect[string]().
		Title("Integrations").
		Description("Enable the capabilities you want in Jax OS").
		Options(
			huh.NewOption("GitHub — PR status, CI checks & workflow merges", "github"),
			huh.NewOption("Linear — Kanban board sync & issue tracking", "linear"),
			huh.NewOption("Webhook — Stop/finish alerts to Hermes or Telegram", "webhook"),
			huh.NewOption("Classifier — Detect when an agent stalls waiting for input", "classifier"),
			huh.NewOption("ttyd — Interactive browser terminal tab (/tmux)", "ttyd"),
			huh.NewOption("Vault — Read & edit notes folder in /files", "vault"),
		).
		Value(&m.cfg.Integrations)

	return huh.NewForm(huh.NewGroup(agents, integrations)).
		WithTheme(jaxosHuhTheme(m.theme.noColor)).
		WithShowHelp(false).
		WithWidth(cardOuterWidth(m.width))
}

func (m *TUI) collectIdentity() error {
	value, err := strconv.Atoi(strings.TrimSpace(m.portText))
	if err != nil || value < 1 || value > 65535 {
		return fmt.Errorf("setup: port must be between 1 and 65535")
	}
	next := m.cfg
	next.Port = value
	if err := next.Normalize(m.opts); err != nil {
		return err
	}
	m.cfg = next
	return nil
}

func (m *TUI) collectAgents() error {
	next := m.cfg
	if err := next.Normalize(m.opts); err != nil {
		return err
	}
	m.cfg = next
	return nil
}
