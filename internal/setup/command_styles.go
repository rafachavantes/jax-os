package setup

import (
	"os"

	"github.com/charmbracelet/lipgloss"
)

func plainTerminal(interactive bool) bool {
	return !interactive || os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb"
}

// CommandStyles holds the shared terminal card styles for CLI commands.
type CommandStyles struct {
	Card    lipgloss.Style
	Title   lipgloss.Style
	Ink     lipgloss.Style
	Muted   lipgloss.Style
	Warning lipgloss.Style
	Accent  lipgloss.Style
}

// NewCommandStyles builds the card styles and reevaluates the terminal
// environment on every call.
func NewCommandStyles(interactive bool) CommandStyles {
	card := lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).Padding(1, 2)
	if plainTerminal(interactive) {
		plain := lipgloss.NewStyle()
		bold := lipgloss.NewStyle().Bold(true)
		return CommandStyles{
			Card:    card,
			Title:   bold,
			Ink:     plain,
			Muted:   plain,
			Warning: bold,
			Accent:  bold,
		}
	}
	titleAccent := lipgloss.NewStyle().Bold(true).Foreground(colorCoral500)
	return CommandStyles{
		Card:    card.BorderForeground(colorCoral500),
		Title:   titleAccent,
		Ink:     lipgloss.NewStyle().Foreground(colorInk),
		Muted:   lipgloss.NewStyle().Foreground(colorMuted),
		Warning: lipgloss.NewStyle().Bold(true).Foreground(colorWarning),
		Accent:  titleAccent,
	}
}
