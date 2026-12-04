package setup

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/charmbracelet/huh"
)

func (m *TUI) identityForm() *huh.Form {
	repos := huh.NewInput().Title("Repos root").Value(&m.cfg.ReposRoot)
	vault := huh.NewInput().Title("Vault path (optional)").Value(&m.cfg.VaultPath)
	port := huh.NewInput().Title("Loopback port").Value(&m.portText).Validate(func(raw string) error {
		value, err := strconv.Atoi(strings.TrimSpace(raw))
		if err != nil || value < 1 || value > 65535 {
			return fmt.Errorf("port must be between 1 and 65535")
		}
		return nil
	})
	locale := huh.NewSelect[string]().Title("Locale").
		Options(huh.NewOption("pt-BR", "pt-BR"), huh.NewOption("en-US", "en-US")).
		Value(&m.cfg.Locale)
	owner := huh.NewInput().Title("Owner name").Value(&m.cfg.OwnerName)
	return huh.NewForm(huh.NewGroup(owner, locale, repos, vault, port).Title("Identity & Workspace"))
}

func (m *TUI) agentsForm() *huh.Form {
	agents := huh.NewMultiSelect[string]().Title("Coding agents").
		Options(huh.NewOption("Claude Code", "claude"), huh.NewOption("Codex", "codex"), huh.NewOption("OpenCode", "opencode"), huh.NewOption("Antigravity", "agy")).
		Value(&m.cfg.Agents)
	integrations := huh.NewMultiSelect[string]().Title("Integrations").
		Options(huh.NewOption("GitHub", "github"), huh.NewOption("Linear", "linear"), huh.NewOption("Webhook", "webhook"), huh.NewOption("Classifier", "classifier"), huh.NewOption("ttyd", "ttyd"), huh.NewOption("Vault", "vault")).
		Value(&m.cfg.Integrations)
	groups := []*huh.Group{
		huh.NewGroup(agents, integrations).Title("Agents, Integrations & Secrets"),
		m.secretGroup("OPENCODE_GO_API_KEY", "OpenCode Go API key", func() bool {
			return !containsValue(m.cfg.Agents, "opencode")
		}),
		m.secretGroup("LINEAR_API_KEY", "Linear API key", func() bool {
			return !containsValue(m.cfg.Integrations, "linear")
		}),
		m.secretGroup("NOTIFICATION_WEBHOOK_URL", "Notification webhook URL", func() bool {
			return !containsValue(m.cfg.Integrations, "webhook")
		}),
		m.secretGroup("NOTIFICATION_WEBHOOK_SECRET", "Notification webhook secret", func() bool {
			return !containsValue(m.cfg.Integrations, "webhook")
		}),
		m.secretGroup("TTYD_RO_URL", "ttyd read-only URL", func() bool {
			return !containsValue(m.cfg.Integrations, "ttyd")
		}),
		m.secretGroup("TTYD_RW_URL", "ttyd read-write URL", func() bool {
			return !containsValue(m.cfg.Integrations, "ttyd")
		}),
		m.secretGroup("TYPESAFE_API", "Typesafe classifier key", func() bool {
			return !containsValue(m.cfg.Integrations, "classifier")
		}),
		m.secretGroup("OPENROUTER_API_KEY_BUILDER", "OpenRouter builder key", func() bool {
			return !containsValue(m.cfg.Integrations, "classifier")
		}),
	}
	return huh.NewForm(groups...)
}

func (m *TUI) secretGroup(key, title string, hide func() bool) *huh.Group {
	input := huh.NewInput().Title(title).EchoMode(huh.EchoModePassword).Value(m.secretValues[key]).
		Description("Leave blank to keep the current .env value.")
	return huh.NewGroup(input).WithHideFunc(hide)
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
	secrets := make(map[string]string, len(SecretKeys))
	for _, key := range SecretKeys {
		if value := *m.secretValues[key]; value != "" {
			secrets[key] = value
		}
	}
	next.Secrets = secrets
	if err := next.Normalize(m.opts); err != nil {
		return err
	}
	m.cfg = next
	return nil
}
