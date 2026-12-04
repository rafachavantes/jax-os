package setup

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/huh"
)

const totalSteps = 5

type applyMsg struct {
	plan   *Plan
	doctor DoctorCard
	err    error
}

// TUI is the five-step Bubble Tea / Huh installation wizard.
type TUI struct {
	opts      Options
	cfg       Config
	preflight Preflight
	theme     theme

	step int
	form *huh.Form

	portText     string
	secretValues map[string]*string
	toggles      [4]bool
	planLines    []string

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
	model.secretValues = map[string]*string{}
	for _, key := range SecretKeys {
		value := model.cfg.Secrets[key]
		model.secretValues[key] = &value
	}
	model.toggles = [4]bool{
		model.cfg.InstallShims,
		model.cfg.InstallHooks,
		model.cfg.InstallSkills,
		model.cfg.InstallSystemd,
	}
	return model
}

// RunWizard executes the interactive program.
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
		return m, nil
	case applyMsg:
		m.applying = false
		m.applied = msg.err == nil
		m.applyErr = msg.err
		m.plan = msg.plan
		m.doctor = msg.doctor
		return m, nil
	case tea.KeyMsg:
		if msg.Type == tea.KeyEsc || msg.Type == tea.KeyCtrlC {
			if m.applying {
				return m, nil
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
		case 3:
			return m.updateWiring(msg)
		case 4:
			if m.applying {
				return m, nil
			}
			if msg.Type == tea.KeyEnter || msg.String() == "q" {
				return m, tea.Quit
			}
		}
		return m, nil
	}
	if m.step == 1 || m.step == 2 {
		updated, cmd := m.form.Update(msg)
		if form, ok := updated.(*huh.Form); ok {
			m.form = form
		}
		return m, cmd
	}
	return m, nil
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
		return m.applyCmd()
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
	var lines []string
	lines = append(lines, m.theme.brand.Render("JAX OS SETUP"))
	lines = append(lines, m.theme.muted.Render(fmt.Sprintf("Step %d/%d", m.step+1, totalSteps)))
	switch m.step {
	case 0:
		lines = append(lines, m.theme.title.Render("Welcome & Preflight"))
		for _, check := range m.preflight.Checks {
			lines = append(lines, m.theme.status(check))
		}
		if failures := m.preflight.HardPrereqFailures(); len(failures) > 0 {
			names := make([]string, 0, len(failures))
			for _, failure := range failures {
				names = append(names, failure.Name)
			}
			lines = append(lines, m.theme.fail.Render("Required prerequisites failed ("+strings.Join(names, ", ")+"). Fix them and re-run, or press 'o' to override and proceed anyway."))
			lines = append(lines, m.help("o override & continue · esc cancel"))
		} else {
			lines = append(lines, m.help("enter continue · esc cancel"))
		}
	case 1:
		lines = append(lines, m.theme.title.Render("Identity & Workspace"))
		lines = append(lines, m.form.View())
		if m.applyErr != nil {
			lines = append(lines, m.theme.fail.Render(m.applyErr.Error()))
		}
		lines = append(lines, m.help("enter next · esc cancel"))
	case 2:
		lines = append(lines, m.theme.title.Render("Agents, Integrations & Secrets"))
		lines = append(lines, m.form.View())
		if m.applyErr != nil {
			lines = append(lines, m.theme.fail.Render(m.applyErr.Error()))
		}
		lines = append(lines, m.help("space select · enter next · esc cancel"))
	case 3:
		lines = append(lines, m.theme.title.Render("Wiring Selection & Review Plan"))
		labels := []string{"CLI shims (~/.local/bin)", "Harness hooks (backup-first)", "Skills (claude/codex/agents)", "systemd unit (jaxos.service)"}
		for index, label := range labels {
			state := "off"
			if m.toggles[index] {
				state = "on"
			}
			lines = append(lines, fmt.Sprintf("[%d] %s: %s", index+1, label, state))
		}
		lines = append(lines, m.theme.label.Render("Review plan (secrets redacted):"))
		lines = append(lines, m.planLines...)
		if m.applyErr != nil {
			lines = append(lines, m.theme.fail.Render(m.applyErr.Error()))
		}
		lines = append(lines, m.help("1-4 toggle · enter apply · esc cancel"))
	case 4:
		lines = append(lines, m.theme.title.Render("Apply, Health & Tailscale"))
		if m.applying {
			lines = append(lines, m.theme.muted.Render("applying…"))
			break
		}
		if m.applyErr != nil {
			lines = append(lines, m.theme.fail.Render("apply failed: "+m.applyErr.Error()))
			lines = append(lines, m.help("q quit"))
			break
		}
		if m.applied && m.plan != nil {
			lines = append(lines, m.theme.label.Render("Applied plan (secrets redacted):"))
			lines = append(lines, m.plan.Lines()...)
			lines = append(lines, m.theme.label.Render("Doctor:"))
			lines = append(lines, m.doctor.Lines...)
			lines = append(lines, m.theme.label.Render("Tailscale connect card:"))
			lines = append(lines, m.doctor.ServeCommand)
			lines = append(lines, m.doctor.ConnectURL)
		}
		lines = append(lines, m.help("q quit"))
	}
	return strings.Join(lines, "\n")
}

func (m *TUI) help(text string) string {
	return m.theme.muted.Render(text)
}
