package setup

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/huh"
)

func tuiConfig(t *testing.T, opts Options) Config {
	t.Helper()
	cfg := DefaultConfig(opts.UserHome)
	cfg.Agents = []string{"claude"}
	cfg.Integrations = []string{"linear"}
	cfg.Secrets = map[string]string{"LINEAR_API_KEY": "tui-secret-value-1234"}
	return cfg
}

func TestTUIBannerAndStepRail(t *testing.T) {
	opts := applyOptions(t)
	model := NewTUI(opts, tuiConfig(t, opts))
	view := model.View()

	// Unclipped 5-row JAX geometric banner + OS + subtitle.
	for _, row := range jaxBannerRows {
		if !strings.Contains(view, row) {
			t.Fatalf("banner missing unclipped row %q:\n%s", row, view)
		}
	}
	for _, want := range []string{
		"OS",
		"Self-hosted agent cockpit",
		"spec",
		"review",
		"build",
		"merge",
		"● Scan",
		"○ Workspace",
		"○ Integrations",
		"○ Install",
	} {
		if !strings.Contains(view, want) {
			t.Fatalf("banner/rail missing %q:\n%s", want, view)
		}
	}

	// Step rail advances cleanly across steps.
	model.enterStep(1)
	if v := model.View(); !strings.Contains(v, "✓ Scan") || !strings.Contains(v, "● Workspace") {
		t.Fatalf("step 1 rail incorrect:\n%s", v)
	}
	model.enterStep(2)
	if v := model.View(); !strings.Contains(v, "✓ Workspace") || !strings.Contains(v, "● Integrations") {
		t.Fatalf("step 2 rail incorrect:\n%s", v)
	}
	model.enterStep(3)
	if v := model.View(); !strings.Contains(v, "✓ Integrations") || !strings.Contains(v, "● Install") {
		t.Fatalf("step 3 rail incorrect:\n%s", v)
	}
}

func TestTUIRendersCompactScanAndAllSteps(t *testing.T) {
	opts := applyOptions(t)
	model := NewTUI(opts, tuiConfig(t, opts))

	// Step 0: compact scan card.
	view0 := model.View()
	for _, want := range []string{"System", "CLI tools", "AI Agents", "Optional", "Install mode", "Fresh install", "enter", "continue"} {
		if !strings.Contains(view0, want) {
			t.Fatalf("step 0 view missing %q:\n%s", want, view0)
		}
	}

	// Step 1: Workspace form with clear Vault description.
	model.enterStep(1)
	view1 := model.View()
	for _, want := range []string{
		"Owner name",
		"Shown in the cockpit header",
		"Repos root",
		"Directory containing your git repositories",
		"Vault path (optional)",
		"Obsidian vault or notes folder browsable in /files — leave blank to skip.",
		"Loopback port",
		"Local HTTP port on 127.0.0.1 (default 3100)",
	} {
		if !strings.Contains(view1, want) {
			t.Fatalf("step 1 view missing %q:\n%s", want, view1)
		}
	}

	// Step 2: Agents & Integrations form with all 6 descriptions and ZERO secret prompts.
	model.enterStep(2)
	view2 := model.View()
	for _, want := range []string{
		"Claude Code — Anthropic CLI",
		"Codex — OpenAI CLI",
		"OpenCode — Open-source builder runtime",
		"Antigravity (agy) — Google Gemini CLI",
		"GitHub — PR status, CI checks & workflow merges",
		"Linear — Kanban board sync & issue tracking",
		"Webhook — Stop/finish alerts to Hermes or Telegram",
		"Classifier — Detect when an agent stalls waiting for input",
		"ttyd — Interactive browser terminal tab (/tmux)",
		"Vault — Read & edit notes folder in /files",
		"API keys, webhooks & ttyd URLs are configured later in /settings and /tools → Agents.",
	} {
		if !strings.Contains(view2, want) {
			t.Fatalf("step 2 view missing %q:\n%s", want, view2)
		}
	}
	for _, forbidden := range []string{
		"OPENCODE_GO_API_KEY",
		"LINEAR_API_KEY",
		"NOTIFICATION_WEBHOOK_URL",
		"NOTIFICATION_WEBHOOK_SECRET",
		"TTYD_RO_URL",
		"TTYD_RW_URL",
		"TYPESAFE_API",
		"OPENROUTER_API_KEY_BUILDER",
		"OpenCode Go API key",
		"Linear API key",
		"Notification webhook URL",
		"ttyd read-only URL",
		"ttyd read-write URL",
		"Typesafe classifier key",
		"OpenRouter builder key",
	} {
		if strings.Contains(view2, forbidden) {
			t.Fatalf("step 2 view must not contain secret prompt %q:\n%s", forbidden, view2)
		}
	}

	// Step 3: 4 toggles + concise 4-line human summary (NO would-* dump).
	model.enterStep(3)
	view3 := model.View()
	for _, want := range []string{
		"[1]", "CLI shims", "~/.local/bin/{jaxflow, jaxflow-hook, jax-init}",
		"[2]", "Harness hooks", "Claude, Codex & AGY (backup saved first)",
		"[3]", "Agent skills", "3 skills across claude, codex & agents",
		"[4]", "Systemd unit", "jaxos.service on 127.0.0.1:3100",
		"State", "Workspace", "Wiring",
		"jaxos setup --dry-run",
	} {
		if !strings.Contains(view3, want) {
			t.Fatalf("step 3 view missing %q:\n%s", want, view3)
		}
	}
	for _, forbidden := range []string{"would-database", "would-skill", "would-shim", "would-settings"} {
		if strings.Contains(view3, forbidden) {
			t.Fatalf("step 3 view must not dump raw dry-run plan line %q:\n%s", forbidden, view3)
		}
	}

	// Toggling [1] updates wiring cleanly, and Esc returns to Step 2.
	updated, _ := model.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'1'}})
	model = updated.(*TUI)
	if model.toggles[0] || model.cfg.InstallShims {
		t.Fatalf("pressing 1 did not toggle CLI shims off")
	}
	updated, _ = model.Update(tea.KeyMsg{Type: tea.KeyEsc})
	model = updated.(*TUI)
	if model.step != 2 || model.canceled {
		t.Fatalf("esc on step 3 should go back to step 2 without canceling: step=%d canceled=%v", model.step, model.canceled)
	}
}

func TestTUIEnterAdvancesFromWelcome(t *testing.T) {
	opts := applyOptions(t)
	model := NewTUI(opts, tuiConfig(t, opts))
	updated, _ := model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	next, ok := updated.(*TUI)
	if !ok || next.step != 1 || next.form == nil {
		t.Fatalf("enter did not open the workspace form: step=%d", next.step)
	}
}

func TestTUICancelBeforeApplyWritesNothing(t *testing.T) {
	for _, tc := range []struct {
		name string
		step int
		key  tea.KeyMsg
	}{
		{name: "esc on scan", step: 0, key: tea.KeyMsg{Type: tea.KeyEsc}},
		{name: "ctrl+c on confirm", step: 3, key: tea.KeyMsg{Type: tea.KeyCtrlC}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := applyOptions(t)
			model := NewTUI(opts, tuiConfig(t, opts))
			if tc.step != 0 {
				model.enterStep(tc.step)
			}
			updated, cmd := model.Update(tc.key)
			final := updated.(*TUI)
			if !final.canceled || cmd == nil {
				t.Fatalf("%s did not cancel the wizard", tc.name)
			}
			if _, ok := cmd().(tea.QuitMsg); !ok {
				t.Fatalf("%s did not return tea.Quit", tc.name)
			}
			if _, err := os.Lstat(opts.JaxosHome); !os.IsNotExist(err) {
				t.Fatalf("cancel wrote the home: %v", err)
			}
			for _, path := range []string{
				filepath.Join(opts.UserHome, ".claude"),
				filepath.Join(opts.UserHome, ".local"),
				filepath.Join(opts.UserHome, ".config"),
			} {
				if _, err := os.Lstat(path); !os.IsNotExist(err) {
					t.Fatalf("cancel wrote %s: %v", path, err)
				}
			}
		})
	}
}

func TestTUIViewsAndCompletionNeverLeakSecretValues(t *testing.T) {
	opts := applyOptions(t)
	cfg := tuiConfig(t, opts)
	secret := "tui-secret-value-1234"
	model := NewTUI(opts, cfg)
	views := []string{model.View()}
	for _, step := range []int{1, 2, 3} {
		model.enterStep(step)
		views = append(views, model.View())
	}
	model.step = 4
	views = append(views, model.View(), model.RenderCompletionCard())
	for i, view := range views {
		if strings.Contains(view, secret) {
			t.Fatalf("view %d leaked the secret:\n%s", i, view)
		}
	}
}

func TestTUIExpandsAndValidatesEditedWorkspacePaths(t *testing.T) {
	opts := applyOptions(t)
	model := NewTUI(opts, tuiConfig(t, opts))
	model.enterStep(1)

	// Invalid edit in Step 1 stays on Step 1 and renders the error inline.
	model.cfg.ReposRoot = "~/bad\nrepos"
	model.form.State = huh.StateCompleted
	updated, _ := model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	model = updated.(*TUI)
	if model.step != 1 {
		t.Fatalf("invalid Step 1 edit advanced to step %d", model.step)
	}
	if model.applyErr == nil || !strings.Contains(model.View(), "control characters") {
		t.Fatalf("expected inline validation error, err=%v view:\n%s", model.applyErr, model.View())
	}

	// Valid tilde edits normalize to absolute paths and flow into Step 3 summary.
	model.cfg.ReposRoot = "~/my-repos"
	model.cfg.VaultPath = "~/obsidian-vault"
	model.form.State = huh.StateCompleted
	updated, _ = model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	model = updated.(*TUI)
	if model.step != 2 {
		t.Fatalf("valid Step 1 edit did not advance to step 2: step=%d err=%v", model.step, model.applyErr)
	}

	wantRepos := filepath.Join(opts.UserHome, "my-repos")
	wantVault := filepath.Join(opts.UserHome, "obsidian-vault")
	if model.cfg.ReposRoot != wantRepos {
		t.Fatalf("ReposRoot = %q, want %q", model.cfg.ReposRoot, wantRepos)
	}
	if model.cfg.VaultPath != wantVault {
		t.Fatalf("VaultPath = %q, want %q", model.cfg.VaultPath, wantVault)
	}
	if !containsValue(model.cfg.Integrations, "vault") {
		t.Fatalf("vault integration not enabled after editing vaultPath: %v", model.cfg.Integrations)
	}

	// Advance through Step 2 to Step 3 summary.
	model.form.State = huh.StateCompleted
	updated, _ = model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	model = updated.(*TUI)
	if model.step != 3 {
		t.Fatalf("Step 2 did not advance to confirm step: step=%d err=%v", model.step, model.applyErr)
	}
	planText := strings.Join(model.planLines, "\n")
	if !strings.Contains(planText, wantRepos) || !strings.Contains(planText, wantVault) {
		t.Fatalf("Step 3 plan missing expanded paths:\nwant %q and %q\ngot:\n%s", wantRepos, wantVault, planText)
	}
	view := model.View()
	unwrapped := unwrapCardLines(view)
	if !strings.Contains(unwrapped, wantRepos) || !strings.Contains(unwrapped, wantVault) {
		t.Fatalf("Step 3 summary missing expanded workspace/vault:\nwant %q and %q\ngot:\n%s", wantRepos, wantVault, view)
	}
	if strings.Contains(view, "~/my-repos") || strings.Contains(view, "~/obsidian-vault") {
		t.Fatalf("Step 3 summary leaked unexpanded tilde path:\n%s", view)
	}
}

func TestTUIGatesFailedHardPrerequisitesWithExplicitOverride(t *testing.T) {
	opts := testOptions(t)
	bin := filepath.Join(opts.UserHome, "bin")
	for _, name := range []string{"git", "tmux", "claude"} {
		makeExecutable(t, filepath.Join(bin, name))
	}
	opts.PathEnv = bin
	makeExecutable(t, filepath.Join(opts.UserHome, "jaxos"))

	model := NewTUI(opts, tuiConfig(t, opts))
	if view := model.View(); !strings.Contains(view, "press 'o' to override") || !strings.Contains(view, "cli:rg") {
		t.Fatalf("expected failed prerequisite override hint in view:\n%s", view)
	}

	// Ordinary Enter must NOT advance past a failed hard prerequisite.
	updated, _ := model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	model = updated.(*TUI)
	if model.step != 0 || model.opts.OverrideFailedPrereqs {
		t.Fatalf("enter bypassed failed hard prerequisite: step=%d override=%v", model.step, model.opts.OverrideFailedPrereqs)
	}

	// Explicit override ('o') advances and lets Apply proceed.
	updated, _ = model.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'o'}})
	model = updated.(*TUI)
	if model.step != 1 || model.form == nil || !model.opts.OverrideFailedPrereqs {
		t.Fatalf("explicit override did not advance: step=%d override=%v", model.step, model.opts.OverrideFailedPrereqs)
	}
	msg := model.applyCmd()()
	done, ok := msg.(applyMsg)
	if !ok || done.err != nil {
		t.Fatalf("apply with explicit override failed: %+v", msg)
	}
}

func TestTUIStep4LiveProgressAutoExitsAndRendersCompletionCard(t *testing.T) {
	opts := applyOptions(t)
	var seenStages []string
	opts.OnProgress = func(stage, status, detail string) {
		if status == "done" {
			seenStages = append(seenStages, stage)
		}
	}
	model := NewTUI(opts, tuiConfig(t, opts))
	model.enterStep(3)
	model.enterStep(4)

	// Drive the live channel-based install command until applyMsg arrives.
	ch := model.progressCh
	cmd := model.startInstallCmd(ch)
	var quitCmd tea.Cmd
	for steps := 0; steps < 64 && cmd != nil; steps++ {
		msg := cmd()
		if msg == nil {
			break
		}
		if _, isApply := msg.(applyMsg); isApply {
			updated, nextCmd := model.Update(msg)
			model = updated.(*TUI)
			quitCmd = nextCmd
			break
		}
		updated, nextCmd := model.Update(msg)
		model = updated.(*TUI)
		cmd = nextCmd
	}

	if !model.applied || model.applying || model.applyErr != nil {
		t.Fatalf("step 4 did not complete cleanly: applied=%v applying=%v err=%v", model.applied, model.applying, model.applyErr)
	}
	if quitCmd == nil {
		t.Fatal("step 4 did not return tea.Quit on completion")
	}
	if _, ok := quitCmd().(tea.QuitMsg); !ok {
		t.Fatalf("step 4 returned non-Quit cmd on completion")
	}

	// Verify OnProgress emitted all 5 Apply stages.
	gotStages := strings.Join(seenStages, ",")
	for _, want := range []string{"state", "skills", "shims", "hooks", "systemd"} {
		if !strings.Contains(gotStages, want) {
			t.Fatalf("OnProgress missing stage %q (got %q)", want, gotStages)
		}
	}

	// Verify live view shows checkmarks and never asks for "q quit".
	installView := model.View()
	if strings.Contains(installView, "q quit") {
		t.Fatalf("step 4 view must not show a q quit trap:\n%s", installView)
	}

	// Verify Completion Card on success (with Tailnet host + failing doctor line).
	model.doctor = DoctorCard{
		TailnetHost:  "box.tailnet.ts.net",
		ConnectURL:   "https://box.tailnet.ts.net:8443",
		ServeCommand: "tailscale serve --bg --https=8443 http://127.0.0.1:3100",
		Lines: []string{
			"wrapper:jaxflow ok",
			"api:reachable missing — start jaxos",
			"1/2 checks passed",
		},
		ExitCode: 1,
	}
	card := model.RenderCompletionCard()
	for _, want := range []string{
		"✓", "JAX OS INSTALLED",
		"running on http://127.0.0.1:3100",
		"https://box.tailnet.ts.net:8443",
		"tailscale serve --bg --https=8443 http://127.0.0.1:3100",
		"Doctor: 1/2 checks passed",
		"api:reachable missing",
		"/settings",
		"/tools → Agents",
		"jaxos setup --check",
		"jaxos uninstall",
	} {
		if !strings.Contains(card, want) {
			t.Fatalf("success completion card missing %q:\n%s", want, card)
		}
	}

	// Verify Completion Card on failure.
	model.applyErr = errors.New("boom: permission denied")
	failCard := model.RenderCompletionCard()
	for _, want := range []string{"✗ SETUP FAILED", "boom: permission denied"} {
		if !strings.Contains(failCard, want) {
			t.Fatalf("failure completion card missing %q:\n%s", want, failCard)
		}
	}
}

func TestApplyDryRunDoesNotEmitProgress(t *testing.T) {
	opts := applyOptions(t)
	called := 0
	opts.OnProgress = func(stage, status, detail string) {
		called++
	}
	cfg := tuiConfig(t, opts)
	if err := cfg.Normalize(opts); err != nil {
		t.Fatal(err)
	}
	plan := &Plan{DryRun: true}
	if err := Apply(context.Background(), plan, opts, cfg); err != nil {
		t.Fatal(err)
	}
	if called != 0 {
		t.Fatalf("dry-run Apply emitted %d progress callbacks, want 0", called)
	}
}

func TestJaxosHuhThemeBuildsColorAndNoColor(t *testing.T) {
	if got := jaxosHuhTheme(false); got == nil {
		t.Fatal("jaxosHuhTheme(false) returned nil")
	}
	if got := jaxosHuhTheme(true); got == nil {
		t.Fatal("jaxosHuhTheme(true) returned nil")
	}
}

func TestTUIFormCompletionTransitionsOnAsyncHuhMessages(t *testing.T) {
	opts := applyOptions(t)
	model := NewTUI(opts, tuiConfig(t, opts))

	// Execute only immediate tea.Cmds (huh nextField/nextGroup messages); ignore
	// slow timer cmds such as cursor.Blink so the test finishes in milliseconds.
	runImmediate := func(cmd tea.Cmd) tea.Msg {
		if cmd == nil {
			return nil
		}
		done := make(chan tea.Msg, 1)
		go func() { done <- cmd() }()
		select {
		case msg := <-done:
			return msg
		case <-time.After(25 * time.Millisecond):
			return nil
		}
	}
	pump := func(cmd tea.Cmd) {
		queue := []tea.Cmd{cmd}
		for steps := 0; len(queue) > 0 && steps < 32; steps++ {
			cur := queue[0]
			queue = queue[1:]
			msg := runImmediate(cur)
			if msg == nil {
				continue
			}
			if batch, ok := msg.(tea.BatchMsg); ok {
				queue = append(queue, batch...)
				continue
			}
			updated, next := model.Update(msg)
			model = updated.(*TUI)
			if next != nil {
				queue = append(queue, next)
			}
		}
	}

	// Step 0 -> Step 1 (Workspace).
	updated, cmd := model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	model = updated.(*TUI)
	pump(cmd)
	if model.step != 1 {
		t.Fatalf("expected step 1 after scan enter, got %d", model.step)
	}

	// Press Enter through all 5 Workspace fields; huh completes asynchronously via nextGroupMsg.
	for i := 0; i < 5; i++ {
		updated, cmd = model.Update(tea.KeyMsg{Type: tea.KeyEnter})
		model = updated.(*TUI)
		pump(cmd)
	}
	if model.step != 2 {
		t.Fatalf("expected step 2 (Integrations) after completing Workspace form, got step=%d view:\n%s", model.step, model.View())
	}
	if !strings.Contains(model.View(), "Coding agents") {
		t.Fatalf("step 2 view did not render Coding agents form:\n%s", model.View())
	}

	// Press Enter through both Step 2 multi-selects; should transition to Step 3 (Confirm & Install).
	for i := 0; i < 2; i++ {
		updated, cmd = model.Update(tea.KeyMsg{Type: tea.KeyEnter})
		model = updated.(*TUI)
		pump(cmd)
	}
	if model.step != 3 {
		t.Fatalf("expected step 3 (Confirm & Install) after completing Integrations form, got step=%d view:\n%s", model.step, model.View())
	}
	if !strings.Contains(model.View(), "enter install") {
		t.Fatalf("step 3 view did not render Confirm & Install card:\n%s", model.View())
	}
}

func unwrapCardLines(view string) string {
	var b strings.Builder
	for _, line := range strings.Split(view, "\n") {
		line = strings.TrimSpace(line)
		line = strings.TrimPrefix(line, "│")
		line = strings.TrimSuffix(line, "│")
		b.WriteString(strings.TrimSpace(line))
	}
	return b.String()
}
