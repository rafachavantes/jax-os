package setup

import (
	"context"
	"fmt"
	"regexp"
	"strconv"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/huh"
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
