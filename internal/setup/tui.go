package setup

import (
	"context"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/huh"
	"github.com/charmbracelet/lipgloss"
)

var (
	brailleFrames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}
	semverShortRe = regexp.MustCompile(`\bv?(\d+\.\d+)(?:\.\d+)?\b`)
)

type spinnerTickMsg time.Time

type progressMsg struct {
	stage  string
	status string
	detail string
}

type applyMsg struct {
	plan   *Plan
	doctor DoctorCard
	err    error
}

type installStage struct {
	id     string
	label  string
	status string // "pending", "running", "done", "skipped", "error"
	detail string
}

// TUI is the streamlined interactive Bubble Tea / Huh installation wizard.
type TUI struct {
	opts      Options
	cfg       Config
	preflight Preflight
	theme     theme

	step int
	form *huh.Form

	portText  string
	toggles   [4]bool
	planLines []string

	spinnerFrame int
	stages       []installStage
	progressCh   chan tea.Msg

	applying bool
	applied  bool
	canceled bool
	plan     *Plan
	doctor   DoctorCard
	applyErr error
	width    int
	height   int
}

// NewTUI builds the wizard model and runs the read-only preflight.
func NewTUI(opts Options, cfg Config) *TUI {
	if opts.Now == nil {
		opts.Now = time.Now
	}
	model := &TUI{
		opts:  opts,
		cfg:   cfg,
		theme: newTheme(opts.IsTTY),
	}
	if err := model.cfg.Normalize(opts); err != nil {
		model.applyErr = err
	}
	model.preflight = RunPreflight(context.Background(), opts, model.cfg)
	model.portText = strconv.Itoa(model.cfg.Port)
	model.toggles = [4]bool{
		model.cfg.InstallShims,
		model.cfg.InstallHooks,
		model.cfg.InstallSkills,
		model.cfg.InstallSystemd,
	}
	model.stages = model.initialStages()
	return model
}

// RunWizard executes the interactive program and prints the final completion
// card directly to opts.Stdout so it persists in terminal scrollback.
func RunWizard(opts Options, cfg Config) (int, error) {
	model := NewTUI(opts, cfg)
	options := []tea.ProgramOption{tea.WithOutput(opts.Stdout)}
	if opts.Stdin != nil {
		options = append(options, tea.WithInput(opts.Stdin))
	}
	program := tea.NewProgram(model, options...)
	if _, err := program.Run(); err != nil {
		return 1, err
	}
	if model.canceled {
		return 0, nil
	}
	if opts.Stdout != nil {
		_, _ = fmt.Fprintln(opts.Stdout, model.RenderCompletionCard())
	}
	if model.applyErr != nil {
		return 1, model.applyErr
	}
	return 0, nil
}

func (m *TUI) Init() tea.Cmd {
	return nil
}

func (m *TUI) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		if m.form != nil {
			m.form = m.form.WithWidth(cardOuterWidth(m.width))
		}
		return m, nil

	case spinnerTickMsg:
		if !m.applying {
			return m, nil
		}
		m.spinnerFrame = (m.spinnerFrame + 1) % len(brailleFrames)
		return m, m.spinnerTickCmd()

	case progressMsg:
		m.recordStage(msg.stage, msg.status, msg.detail)
		if m.applying && m.progressCh != nil {
			return m, waitProgressCmd(m.progressCh)
		}
		return m, nil

	case applyMsg:
		m.applying = false
		m.applied = msg.err == nil
		m.applyErr = msg.err
		m.plan = msg.plan
		m.doctor = msg.doctor
		m.progressCh = nil
		m.finalizeStages(msg.err)
		return m, tea.Quit

	case tea.KeyMsg:
		if msg.Type == tea.KeyCtrlC {
			if m.applying {
				return m, nil
			}
			m.canceled = true
			return m, tea.Quit
		}
		if msg.Type == tea.KeyEsc {
			if m.applying {
				return m, nil
			}
			if m.step == 3 {
				m.applyErr = nil
				return m, m.enterStep(2)
			}
			m.canceled = true
			return m, tea.Quit
		}
		switch m.step {
		case 0:
			if len(m.preflight.HardPrereqFailures()) > 0 {
				if msg.String() == "o" || msg.String() == "O" {
					m.opts.OverrideFailedPrereqs = true
					return m, m.enterStep(1)
				}
				return m, nil
			}
			if msg.Type == tea.KeyEnter {
				return m, m.enterStep(1)
			}
			return m, nil

		case 1, 2:
			return m.updateForm(msg)

		case 3:
			return m.updateWiring(msg)

		case 4:
			return m, nil
		}
		return m, nil
	}

	if (m.step == 1 || m.step == 2) && m.form != nil {
		return m.updateForm(msg)
	}
	return m, nil
}

func (m *TUI) updateForm(msg tea.Msg) (tea.Model, tea.Cmd) {
	if m.form == nil {
		return m, nil
	}
	updated, cmd := m.form.Update(msg)
	if form, ok := updated.(*huh.Form); ok {
		m.form = form
	}
	switch m.form.State {
	case huh.StateAborted:
		m.canceled = true
		return m, tea.Quit
	case huh.StateCompleted:
		if m.step == 1 {
			if err := m.collectIdentity(); err != nil {
				m.applyErr = err
				m.form = m.identityForm()
				_ = m.form.GetFocusedField().Focus()
				return m, m.form.Init()
			}
			m.applyErr = nil
			return m, m.enterStep(2)
		}
		if err := m.collectAgents(); err != nil {
			m.applyErr = err
			m.form = m.agentsForm()
			_ = m.form.GetFocusedField().Focus()
			return m, m.form.Init()
		}
		m.applyErr = nil
		return m, m.enterStep(3)
	}
	return m, cmd
}

func (m *TUI) enterStep(step int) tea.Cmd {
	m.step = step
	m.form = nil
	switch step {
	case 1:
		m.form = m.identityForm()
		_ = m.form.GetFocusedField().Focus()
		return m.form.Init()
	case 2:
		m.form = m.agentsForm()
		_ = m.form.GetFocusedField().Focus()
		return m.form.Init()
	case 3:
		m.rebuildPlan()
		return nil
	case 4:
		m.applying = true
		m.applied = false
		m.applyErr = nil
		m.spinnerFrame = 0
		m.stages = m.initialStages()
		ch := make(chan tea.Msg, 32)
		m.progressCh = ch
		return tea.Batch(m.spinnerTickCmd(), m.startInstallCmd(ch))
	}
	return nil
}

func (m *TUI) updateWiring(msg tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch msg.String() {
	case "1", "2", "3", "4":
		index := int(msg.String()[0] - '1')
		m.toggles[index] = !m.toggles[index]
		m.rebuildPlan()
		return m, nil
	case "enter":
		return m, m.enterStep(4)
	}
	return m, nil
}

func (m *TUI) rebuildPlan() {
	m.cfg.InstallShims = m.toggles[0]
	m.cfg.InstallHooks = m.toggles[1]
	m.cfg.InstallSkills = m.toggles[2]
	m.cfg.InstallSystemd = m.toggles[3]
	if err := m.cfg.Normalize(m.opts); err != nil {
		m.applyErr = err
		m.planLines = []string{"plan unavailable: " + err.Error()}
		return
	}
	plan := &Plan{DryRun: true}
	if err := Apply(context.Background(), plan, m.opts, m.cfg); err != nil {
		m.applyErr = err
		m.planLines = []string{"plan unavailable: " + err.Error()}
		return
	}
	m.applyErr = nil
	m.planLines = plan.Lines()
}

func (m *TUI) initialStages() []installStage {
	stageState := func(enabled bool) string {
		if enabled {
			return "pending"
		}
		return "skipped"
	}
	return []installStage{
		{id: "state", label: "State & settings", status: "pending"},
		{id: "skills", label: "Agent skills", status: stageState(m.cfg.InstallSkills)},
		{id: "shims", label: "CLI shims", status: stageState(m.cfg.InstallShims)},
		{id: "hooks", label: "Harness hooks", status: stageState(m.cfg.InstallHooks)},
		{id: "systemd", label: "Systemd unit", status: stageState(m.cfg.InstallSystemd)},
		{id: "doctor", label: "Health checks", status: "pending"},
	}
}

func (m *TUI) recordStage(id, status, detail string) {
	for i := range m.stages {
		if m.stages[i].id == id {
			m.stages[i].status = status
			m.stages[i].detail = detail
			return
		}
	}
}

func (m *TUI) finalizeStages(err error) {
	for i := range m.stages {
		if m.stages[i].status == "running" {
			if err != nil {
				m.stages[i].status = "error"
				if m.stages[i].detail == "" {
					m.stages[i].detail = err.Error()
				}
			} else {
				m.stages[i].status = "done"
			}
		}
	}
}

func (m *TUI) spinnerTickCmd() tea.Cmd {
	return tea.Tick(80*time.Millisecond, func(t time.Time) tea.Msg {
		return spinnerTickMsg(t)
	})
}

func waitProgressCmd(ch <-chan tea.Msg) tea.Cmd {
	return func() tea.Msg {
		msg, ok := <-ch
		if !ok {
			return nil
		}
		return msg
	}
}

func (m *TUI) startInstallCmd(ch chan tea.Msg) tea.Cmd {
	opts := m.opts
	cfg := m.cfg
	return func() tea.Msg {
		go func() {
			defer close(ch)
			userCB := opts.OnProgress
			runOpts := opts
			runOpts.OnProgress = func(stage, status, detail string) {
				if userCB != nil {
					userCB(stage, status, detail)
				}
				ch <- progressMsg{stage: stage, status: status, detail: detail}
			}
			plan := &Plan{}
			if err := Apply(context.Background(), plan, runOpts, cfg); err != nil {
				ch <- applyMsg{err: err}
				return
			}
			ch <- progressMsg{stage: "doctor", status: "running", detail: "Running health checks"}
			preflight := RunPreflight(context.Background(), opts, cfg)
			doctor := BuildDoctor(opts, cfg, preflight)
			summary, _ := parseDoctorSummary(doctor.Lines)
			ch <- progressMsg{stage: "doctor", status: "done", detail: summary}
			ch <- applyMsg{plan: plan, doctor: doctor}
		}()
		msg, ok := <-ch
		if !ok {
			return nil
		}
		return msg
	}
}

// applyCmd runs Apply + BuildDoctor synchronously and returns applyMsg.
func (m *TUI) applyCmd() tea.Cmd {
	opts := m.opts
	cfg := m.cfg
	return func() tea.Msg {
		plan := &Plan{}
		if err := Apply(context.Background(), plan, opts, cfg); err != nil {
			return applyMsg{err: err}
		}
		preflight := RunPreflight(context.Background(), opts, cfg)
		return applyMsg{plan: plan, doctor: BuildDoctor(opts, cfg, preflight)}
	}
}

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
