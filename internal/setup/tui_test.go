package setup

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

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

func TestTUIRendersAllSteps(t *testing.T) {
	opts := applyOptions(t)
	model := NewTUI(opts, tuiConfig(t, opts))
	if view := model.View(); !strings.Contains(view, "Welcome & Preflight") {
		t.Fatalf("step 1 view:\n%s", view)
	}
	model.enterStep(1)
	if view := model.View(); !strings.Contains(view, "Identity & Workspace") {
		t.Fatalf("step 2 view:\n%s", view)
	}
	model.enterStep(2)
	if view := model.View(); !strings.Contains(view, "Agents, Integrations & Secrets") {
		t.Fatalf("step 3 view:\n%s", view)
	}
	model.enterStep(3)
	view := model.View()
	if !strings.Contains(view, "Wiring Selection & Review Plan") || !strings.Contains(view, "Review plan") {
		t.Fatalf("step 4 view:\n%s", view)
	}
	model.step = 4
	view = model.View()
	if !strings.Contains(view, "Apply, Health & Tailscale") {
		t.Fatalf("step 5 view:\n%s", view)
	}
}

func TestTUIEnterAdvancesFromWelcome(t *testing.T) {
	opts := applyOptions(t)
	model := NewTUI(opts, tuiConfig(t, opts))
	updated, _ := model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	next, ok := updated.(*TUI)
	if !ok || next.step != 1 || next.form == nil {
		t.Fatalf("enter did not open the identity form: step=%d", next.step)
	}
}

func TestTUICancelBeforeApplyWritesNothing(t *testing.T) {
	opts := applyOptions(t)
	model := NewTUI(opts, tuiConfig(t, opts))
	model.enterStep(3)
	updated, cmd := model.Update(tea.KeyMsg{Type: tea.KeyEsc})
	final := updated.(*TUI)
	if !final.canceled || cmd == nil {
		t.Fatal("esc did not cancel the wizard")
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
}

func TestTUIViewsNeverLeakSecretValues(t *testing.T) {
	opts := applyOptions(t)
	cfg := tuiConfig(t, opts)
	secret := "tui-secret-value-1234"
	model := NewTUI(opts, cfg)
	model.enterStep(3)
	views := []string{model.View()}
	model.step = 4
	views = append(views, model.View())
	for _, view := range views {
		if strings.Contains(view, secret) {
			t.Fatalf("view leaked the secret:\n%s", view)
		}
	}
}

func TestTUIExpandsAndValidatesEditedWorkspacePaths(t *testing.T) {
	opts := applyOptions(t)
	model := NewTUI(opts, tuiConfig(t, opts))
	model.enterStep(1)

	// Invalid edit in Step 2 stays on Step 2 and renders the error inline.
	model.cfg.ReposRoot = "~/bad\nrepos"
	model.form.State = huh.StateCompleted
	updated, _ := model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	model = updated.(*TUI)
	if model.step != 1 {
		t.Fatalf("invalid Step 2 edit advanced to step %d", model.step)
	}
	if model.applyErr == nil || !strings.Contains(model.View(), "control characters") {
		t.Fatalf("expected inline validation error, err=%v view:\n%s", model.applyErr, model.View())
	}

	// Valid tilde edits normalize to absolute paths and flow into Step 4 review plan.
	model.cfg.ReposRoot = "~/my-repos"
	model.cfg.VaultPath = "~/obsidian-vault"
	model.form.State = huh.StateCompleted
	updated, _ = model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	model = updated.(*TUI)
	if model.step != 2 {
		t.Fatalf("valid Step 2 edit did not advance to step 2: step=%d err=%v", model.step, model.applyErr)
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

	// Advance through Step 3 to Step 4 review plan.
	model.form.State = huh.StateCompleted
	updated, _ = model.Update(tea.KeyMsg{Type: tea.KeyEnter})
	model = updated.(*TUI)
	if model.step != 3 {
		t.Fatalf("Step 3 did not advance to review plan: step=%d err=%v", model.step, model.applyErr)
	}
	planText := strings.Join(model.planLines, "\n")
	if !strings.Contains(planText, wantRepos) || !strings.Contains(planText, wantVault) {
		t.Fatalf("Step 4 review plan missing expanded paths:\nwant %q and %q\ngot:\n%s", wantRepos, wantVault, planText)
	}
	if strings.Contains(planText, "~/my-repos") || strings.Contains(planText, "~/obsidian-vault") {
		t.Fatalf("Step 4 review plan leaked unexpanded tilde path:\n%s", planText)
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
