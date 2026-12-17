package setup

import (
	"testing"

	"github.com/charmbracelet/lipgloss"
)

func TestCommandStyles(t *testing.T) {
	cases := []struct {
		name        string
		interactive bool
		noColor     string
		term        string
		explicit    bool
	}{
		{"non-interactive", false, "", "xterm", false},
		{"NO_COLOR set", true, "0", "xterm", false},
		{"dumb terminal", true, "", "dumb", false},
		{"interactive color", true, "", "xterm", true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("NO_COLOR", tc.noColor)
			t.Setenv("TERM", tc.term)

			if got := newTheme(tc.interactive).noColor; got != !tc.explicit {
				t.Fatalf("newTheme(%v).noColor = %v, want %v", tc.interactive, got, !tc.explicit)
			}

			styles := NewCommandStyles(tc.interactive)
			if got := styles.Card.GetBorderStyle(); got != lipgloss.RoundedBorder() {
				t.Fatalf("Card border = %#v, want rounded border", got)
			}
			if top, right, bottom, left := styles.Card.GetPadding(); top != 1 || right != 2 || bottom != 1 || left != 2 {
				t.Fatalf("Card padding = (%d, %d, %d, %d), want (1, 2, 1, 2)", top, right, bottom, left)
			}

			for _, weight := range []struct {
				name  string
				style lipgloss.Style
				bold  bool
			}{
				{"title", styles.Title, true},
				{"warning", styles.Warning, true},
				{"accent", styles.Accent, true},
				{"ink", styles.Ink, false},
				{"muted", styles.Muted, false},
			} {
				if got := weight.style.GetBold(); got != weight.bold {
					t.Fatalf("%s bold = %v, want %v", weight.name, got, weight.bold)
				}
			}

			assertForeground := func(name string, got, colored lipgloss.TerminalColor) {
				t.Helper()
				want := lipgloss.TerminalColor(lipgloss.NoColor{})
				if tc.explicit {
					want = colored
				}
				if got != want {
					t.Fatalf("%s foreground = %v, want %v", name, got, want)
				}
			}
			assertForeground("card border", styles.Card.GetBorderTopForeground(), colorCoral500)
			assertForeground("title", styles.Title.GetForeground(), colorCoral500)
			assertForeground("ink", styles.Ink.GetForeground(), colorInk)
			assertForeground("muted", styles.Muted.GetForeground(), colorMuted)
			assertForeground("warning", styles.Warning.GetForeground(), colorWarning)
			assertForeground("accent", styles.Accent.GetForeground(), colorCoral500)
		})
	}
}
