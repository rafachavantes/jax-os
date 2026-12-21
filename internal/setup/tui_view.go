package setup

import (
	"fmt"
	"strings"

	"github.com/charmbracelet/lipgloss"
)

func (m *TUI) View() string {
	var sections []string
	sections = append(sections, m.theme.renderBanner(m.width))
	sections = append(sections, m.theme.renderStepRail(m.step, m.applied))

	switch m.step {
	case 0:
		sections = append(sections, m.renderScanView())
	case 1:
		sections = append(sections, m.renderWorkspaceView())
	case 2:
		sections = append(sections, m.renderIntegrationsView())
	case 3:
		sections = append(sections, m.renderConfirmView())
	case 4:
		sections = append(sections, m.renderInstallView())
	}
	return strings.Join(sections, "\n\n") + "\n"
}

func (m *TUI) renderScanView() string {
	inner := cardInnerWidth(m.width)
	contentWidth := inner - 2

	byName := make(map[string]Check, len(m.preflight.Checks))
	for _, check := range m.preflight.Checks {
		byName[check.Name] = check
	}

	badge := func(status CheckStatus, text string) string {
		switch status {
		case StatusPass:
			return m.theme.pass.Render("✓ ") + m.theme.body.Render(text)
		case StatusWarn:
			return m.theme.warn.Render("! ") + m.theme.warn.Render(text)
		case StatusFail:
			return m.theme.fail.Render("✗ ") + m.theme.fail.Render(text)
		default:
			return m.theme.muted.Render("? " + text)
		}
	}

	// System row
	var sysItems []string
	if c, ok := byName["os"]; ok {
		label := c.Detail
		if label == "" {
			label = "linux"
		}
		sysItems = append(sysItems, badge(c.Status, label))
	}
	if c, ok := byName["systemd-user"]; ok {
		sysItems = append(sysItems, badge(c.Status, "systemd"))
	}
	if c, ok := byName["linger"]; ok {
		sysItems = append(sysItems, badge(c.Status, "linger"))
	}
	if c, ok := byName["port"]; ok {
		portLabel := fmt.Sprintf(":%d available", m.cfg.Port)
		if c.Status == StatusFail {
			portLabel = fmt.Sprintf(":%d in use", m.cfg.Port)
		} else if m.preflight.ExistingJaxOS {
			portLabel = fmt.Sprintf(":%d existing Jax OS", m.cfg.Port)
		}
		sysItems = append(sysItems, badge(c.Status, portLabel))
	}

	// CLI tools row
	var cliItems []string
	for _, name := range []string{"git", "tmux", "rg"} {
		if c, ok := byName["cli:"+name]; ok {
			cliItems = append(cliItems, badge(c.Status, name))
		}
	}
	if c, ok := byName["tool:gh"]; ok {
		cliItems = append(cliItems, badge(c.Status, "gh"))
	}

	// AI Agents row
	var agentItems []string
	for _, name := range AgentNames {
		if c, ok := byName["agent:"+name]; ok {
			label := name
			if c.Status == StatusPass {
				if ver := compactVersion(c.Detail); ver != "" {
					label = name + " " + ver
				}
			}
			agentItems = append(agentItems, badge(c.Status, label))
		}
	}

	// Optional row
	var optItems []string
	if c, ok := byName["tool:tailscale"]; ok {
		label := "tailscale"
		if c.Status == StatusPass && m.preflight.TailnetHost != "" {
			label = "tailscale (" + m.preflight.TailnetHost + ")"
		}
		optItems = append(optItems, badge(c.Status, label))
	}
	if c, ok := byName["tool:ttyd"]; ok {
		optItems = append(optItems, badge(c.Status, "ttyd"))
	}
	if c, ok := byName["legacy-timers"]; ok && c.Status == StatusWarn {
		optItems = append(optItems, badge(c.Status, "legacy timers"))
	}

	// Install mode row
	modeText := m.theme.sageSoft.Render("Fresh install")
	if c, ok := byName["existing-install"]; ok && strings.HasPrefix(c.Detail, "existing:") {
		modeText = m.theme.brandSoft.Render("Upgrade existing install")
	} else if m.preflight.ExistingJaxOS {
		modeText = m.theme.brandSoft.Render("Upgrade existing install")
	}

	rows := []string{
		m.formatScanRow("System", sysItems, contentWidth),
		m.formatScanRow("CLI tools", cliItems, contentWidth),
		m.formatScanRow("AI Agents", agentItems, contentWidth),
		m.formatScanRow("Optional", optItems, contentWidth),
		m.formatKeyVal("Install mode", modeText),
	}

	parts := []string{
		m.theme.card.Width(inner).Render(strings.Join(rows, "\n")),
	}

	hardFailures := m.preflight.HardPrereqFailures()
	portFail, hasPortFail := m.preflight.PortFailure()
	if len(hardFailures) > 0 || hasPortFail {
		var alertLines []string
		if len(hardFailures) > 0 {
			alertLines = append(alertLines, m.theme.fail.Render("✗ Required prerequisites failed"))
		} else {
			alertLines = append(alertLines, m.theme.warn.Render("! Loopback port unavailable"))
		}
		for _, f := range hardFailures {
			alertLines = append(alertLines, m.theme.status(f))
		}
		if hasPortFail {
			alertLines = append(alertLines, m.theme.status(portFail))
		}
		if len(hardFailures) > 0 {
			alertLines = append(alertLines, m.theme.muted.Render("Fix them and re-run, or press 'o' to override and proceed anyway."))
			parts = append(parts, m.theme.failCard.Width(inner).Render(strings.Join(alertLines, "\n")))
		} else {
			alertLines = append(alertLines, m.theme.muted.Render("Press enter to pick another loopback port in the next step."))
			parts = append(parts, m.theme.warnCard.Width(inner).Render(strings.Join(alertLines, "\n")))
		}
	}

	if len(hardFailures) > 0 {
		parts = append(parts, m.theme.renderHelp("o", "override prereqs", "esc", "quit"))
	} else {
		parts = append(parts, m.theme.renderHelp("enter", "continue", "esc", "quit"))
	}
	return strings.Join(parts, "\n\n")
}

func (m *TUI) formatKeyVal(label, value string) string {
	return m.theme.label.Render(fmt.Sprintf("%-13s", label)) + value
}

func (m *TUI) formatScanRow(label string, items []string, contentWidth int) string {
	const labelWidth = 13
	prefix := m.theme.label.Render(fmt.Sprintf("%-*s", labelWidth, label))
	if len(items) == 0 {
		return prefix + m.theme.dim.Render("—")
	}
	sep := m.theme.dim.Render("  ·  ")
	sepWidth := lipgloss.Width(sep)
	avail := contentWidth - labelWidth
	if avail < 20 {
		avail = 20
	}

	var lines []string
	current := ""
	currentWidth := 0
	for _, item := range items {
		itemWidth := lipgloss.Width(item)
		if current == "" {
			current = item
			currentWidth = itemWidth
			continue
		}
		if currentWidth+sepWidth+itemWidth <= avail {
			current += sep + item
			currentWidth += sepWidth + itemWidth
		} else {
			lines = append(lines, current)
			current = item
			currentWidth = itemWidth
		}
	}
	if current != "" {
		lines = append(lines, current)
	}

	indent := strings.Repeat(" ", labelWidth)
	for i := range lines {
		if i == 0 {
			lines[i] = prefix + lines[i]
		} else {
			lines[i] = indent + lines[i]
		}
	}
	return strings.Join(lines, "\n")
}

func (m *TUI) renderWorkspaceView() string {
	parts := []string{
		m.form.View(),
	}
	if m.applyErr != nil {
		parts = append(parts, m.theme.failCard.Width(cardInnerWidth(m.width)).Render(m.theme.fail.Render("✗ "+m.applyErr.Error())))
	}
	parts = append(parts, m.theme.renderHelp("enter", "next", "esc", "quit"))
	return strings.Join(parts, "\n\n")
}

func (m *TUI) renderIntegrationsView() string {
	parts := []string{
		m.form.View(),
		" " + m.theme.muted.Render("API keys, webhooks & ttyd URLs are configured later in /settings and /tools → Agents."),
	}
	if m.applyErr != nil {
		parts = append(parts, m.theme.failCard.Width(cardInnerWidth(m.width)).Render(m.theme.fail.Render("✗ "+m.applyErr.Error())))
	}
	parts = append(parts, m.theme.renderHelp("space", "toggle", "enter", "continue", "esc", "quit"))
	return strings.Join(parts, "\n\n")
}

func (m *TUI) renderConfirmView() string {
	inner := cardInnerWidth(m.width)

	toggleSpecs := [4]struct {
		name   string
		detail string
	}{
		{"CLI shims", "~/.local/bin/{jaxflow, jaxflow-hook, jax-init}"},
		{"Harness hooks", "Claude, Codex & AGY (backup saved first)"},
		{"Agent skills", "3 skills across claude, codex & agents"},
		{"Systemd unit", fmt.Sprintf("jaxos.service on 127.0.0.1:%d", m.cfg.Port)},
	}

	toggleRows := make([]string, 0, len(toggleSpecs))
	for i, spec := range toggleSpecs {
		key := m.theme.key.Render(fmt.Sprintf("[%d]", i+1))
		if m.toggles[i] {
			check := m.theme.pass.Render("✓")
			name := m.theme.title.Render(fmt.Sprintf("%-14s", spec.name))
			detail := m.theme.muted.Render(spec.detail)
			toggleRows = append(toggleRows, fmt.Sprintf("%s %s %s %s", key, check, name, detail))
		} else {
			check := m.theme.dim.Render("○")
			name := m.theme.dim.Render(fmt.Sprintf("%-14s", spec.name))
			detail := m.theme.dim.Render(spec.detail)
			toggleRows = append(toggleRows, fmt.Sprintf("%s %s %s %s", key, check, name, detail))
		}
	}

	statePath := shortenHome(m.opts.JaxosHome, m.opts.UserHome)
	workspaceText := m.cfg.ReposRoot
	if m.cfg.VaultPath != "" {
		workspaceText += "\n" + strings.Repeat(" ", 13) + m.theme.muted.Render("Vault: ") + m.cfg.VaultPath
	}

	var enabledWiring []string
	shortNames := [4]string{"CLI shims", "Harness hooks", "Agent skills", "Systemd"}
	for i, name := range shortNames {
		if m.toggles[i] {
			enabledWiring = append(enabledWiring, name)
		}
	}
	wiringText := m.theme.dim.Render("State & settings only")
	if len(enabledWiring) > 0 {
		wiringText = m.theme.body.Render(strings.Join(enabledWiring, " · "))
	}

	summaryRows := []string{
		m.formatKeyVal("State", m.theme.body.Render(statePath)+" "+m.theme.muted.Render("(database + settings.json)")),
		m.formatKeyVal("Workspace", m.theme.body.Render(workspaceText)),
		m.formatKeyVal("Wiring", wiringText),
		m.theme.muted.Render("Run jaxos setup --dry-run for the full file-by-file audit plan."),
	}

	parts := []string{
		m.theme.card.Width(inner).Render(strings.Join(toggleRows, "\n")),
		m.theme.card.Width(inner).Render(strings.Join(summaryRows, "\n")),
	}
	if m.applyErr != nil {
		parts = append(parts, m.theme.failCard.Width(inner).Render(m.theme.fail.Render("✗ "+m.applyErr.Error())))
	}
	parts = append(parts, m.theme.renderHelp("1-4", "toggle", "enter", "install", "esc", "back"))
	return strings.Join(parts, "\n\n")
}

func (m *TUI) renderInstallView() string {
	inner := cardInnerWidth(m.width)
	frame := brailleFrames[m.spinnerFrame%len(brailleFrames)]

	rows := make([]string, 0, len(m.stages))
	for _, stage := range m.stages {
		switch stage.status {
		case "running":
			text := stage.detail
			if text == "" {
				text = stage.label
			}
			rows = append(rows, m.theme.spinner.Render(frame)+" "+m.theme.title.Render(text+"…"))
		case "done":
			line := m.theme.pass.Render("✓") + " " + m.theme.body.Render(stage.label)
			if stage.detail != "" {
				line += "  " + m.theme.muted.Render(stage.detail)
			}
			rows = append(rows, line)
		case "skipped":
			rows = append(rows, m.theme.dim.Render("─ "+stage.label+"  skipped"))
		case "error":
			line := m.theme.fail.Render("✗ " + stage.label)
			if stage.detail != "" {
				line += "  " + m.theme.fail.Render(stage.detail)
			}
			rows = append(rows, line)
		default:
			rows = append(rows, m.theme.dim.Render("○ "+stage.label))
		}
	}

	return m.theme.card.Width(inner).Render(strings.Join(rows, "\n"))
}

// RenderCompletionCard renders the post-install summary card printed directly
// to stdout after Bubble Tea exits.
func (m *TUI) RenderCompletionCard() string {
	inner := cardInnerWidth(m.width)

	if m.applyErr != nil {
		lines := []string{
			m.theme.fail.Render("✗ SETUP FAILED"),
			"",
			m.theme.body.Render(m.applyErr.Error()),
			"",
			m.theme.muted.Render("Fix the issue above and re-run jaxos setup (or jaxos setup --check)."),
		}
		return m.theme.failCard.Width(inner).Render(strings.Join(lines, "\n"))
	}

	localURL := fmt.Sprintf("http://127.0.0.1:%d", m.cfg.Port)
	serviceValue := m.theme.body.Render("running on ") + m.theme.info.Render(localURL)
	if !m.cfg.InstallSystemd {
		serviceValue = m.theme.info.Render(localURL) + " " + m.theme.muted.Render("(systemd skipped)")
	}

	var tailscaleLines []string
	if m.doctor.TailnetHost != "" {
		tailscaleLines = append(tailscaleLines, m.formatKeyVal("Tailscale", m.theme.info.Render(m.doctor.ConnectURL)))
		if m.doctor.ServeCommand != "" {
			tailscaleLines = append(tailscaleLines, strings.Repeat(" ", 13)+m.theme.muted.Render(m.doctor.ServeCommand))
		}
	} else {
		tailscaleLines = append(tailscaleLines, m.formatKeyVal("Tailscale", m.theme.muted.Render("not detected")))
		if m.doctor.ServeCommand != "" {
			tailscaleLines = append(tailscaleLines, strings.Repeat(" ", 13)+m.theme.dim.Render(m.doctor.ServeCommand))
		}
	}

	summary, failed := parseDoctorSummary(m.doctor.Lines)
	healthStyle := m.theme.pass
	if len(failed) > 0 || m.doctor.ExitCode != 0 {
		healthStyle = m.theme.warn
	}
	healthLines := []string{
		m.formatKeyVal("Health", healthStyle.Render("Doctor: "+summary)),
	}
	for _, line := range failed {
		healthLines = append(healthLines, strings.Repeat(" ", 13)+m.theme.warn.Render("✗ "+line))
	}

	lines := []string{
		m.theme.pass.Render("✓ ") + m.theme.title.Render("JAX OS INSTALLED"),
		"",
		m.formatKeyVal("Service", serviceValue),
	}
	lines = append(lines, tailscaleLines...)
	lines = append(lines, healthLines...)
	lines = append(lines,
		"",
		m.formatKeyVal("Next step", m.theme.body.Render("Open the URL above to configure API keys in /settings and models in /tools → Agents.")),
		m.formatKeyVal("Tip", m.theme.muted.Render("Manage with: jaxos setup --check · jaxos uninstall")),
	)

	return m.theme.successCard.Width(inner).Render(strings.Join(lines, "\n"))
}

func compactVersion(detail string) string {
	match := semverShortRe.FindStringSubmatch(detail)
	if len(match) < 2 {
		return ""
	}
	return match[1]
}

func shortenHome(path, userHome string) string {
	if userHome == "" {
		return path
	}
	cleanHome := strings.TrimRight(userHome, "/")
	if path == cleanHome {
		return "~"
	}
	if strings.HasPrefix(path, cleanHome+"/") {
		return "~" + path[len(cleanHome):]
	}
	return path
}

func parseDoctorSummary(lines []string) (string, []string) {
	summary := ""
	var failed []string
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		if strings.HasSuffix(trimmed, "checks passed") {
			summary = trimmed
			continue
		}
		if strings.Contains(trimmed, " missing") {
			failed = append(failed, trimmed)
		}
	}
	if summary == "" {
		if len(failed) == 0 && len(lines) > 0 {
			summary = fmt.Sprintf("%d/%d checks passed", len(lines), len(lines))
		} else {
			summary = "checks unavailable"
		}
	}
	return summary, failed
}
