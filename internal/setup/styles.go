package setup

import (
	"os"

	"github.com/charmbracelet/lipgloss"
)

type theme struct {
	title  lipgloss.Style
	label  lipgloss.Style
	muted  lipgloss.Style
	brand  lipgloss.Style
	pass   lipgloss.Style
	warn   lipgloss.Style
	fail   lipgloss.Style
	border lipgloss.Style
}

func newTheme(interactive bool) theme {
	if !interactive || os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb" {
		plain := lipgloss.NewStyle()
		bold := lipgloss.NewStyle().Bold(true)
		return theme{title: bold, label: bold, muted: plain, brand: bold, pass: plain, warn: plain, fail: bold, border: plain}
	}
	return theme{
		title:  lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("230")),
		label:  lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("223")),
		muted:  lipgloss.NewStyle().Foreground(lipgloss.Color("244")),
		brand:  lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("214")),
		pass:   lipgloss.NewStyle().Foreground(lipgloss.Color("35")),
		warn:   lipgloss.NewStyle().Foreground(lipgloss.Color("214")),
		fail:   lipgloss.NewStyle().Foreground(lipgloss.Color("196")),
		border: lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(lipgloss.Color("238")),
	}
}

func (t theme) status(check Check) string {
	marker := "[?]"
	style := t.muted
	switch check.Status {
	case StatusPass:
		marker = "[ok]"
		style = t.pass
	case StatusWarn:
		marker = "[!]"
		style = t.warn
	case StatusFail:
		marker = "[x]"
		style = t.fail
	}
	line := marker + " " + check.Name
	if check.Detail != "" {
		line += " — " + check.Detail
	}
	if check.Status != StatusPass && check.Hint != "" {
		line += " (" + check.Hint + ")"
	}
	return style.Render(line)
}
