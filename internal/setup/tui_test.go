package setup

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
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
