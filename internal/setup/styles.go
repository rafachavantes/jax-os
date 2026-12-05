package setup

import (
	"os"
	"strings"

	"github.com/charmbracelet/huh"
	"github.com/charmbracelet/lipgloss"
)

// Exact Jax OS Design System tokens.
var (
	colorCoral400     = lipgloss.Color("#EC8A6F")
	colorCoral500     = lipgloss.Color("#E46C54")
	colorCoral600     = lipgloss.Color("#C8543D")
	colorCoralSoft    = lipgloss.Color("#F0A88E")
	colorSage500      = lipgloss.Color("#6C906C")
	colorSage300      = lipgloss.Color("#A6BCA6")
	colorInk          = lipgloss.Color("#F7F1EA")
	colorBodyInk      = lipgloss.Color("#C9BCAF")
	colorMuted        = lipgloss.Color("#8A7B6F")
	colorDim          = lipgloss.Color("#6E5E52")
	colorBorder       = lipgloss.Color("#3B302A")
	colorBorderStrong = lipgloss.Color("#4E4138")
	colorSurface      = lipgloss.Color("#1E1915")
	colorSuccess      = lipgloss.Color("#6FA36A")
	colorWarning      = lipgloss.Color("#E0A458")
	colorDanger       = lipgloss.Color("#D85B45")
	colorInfo         = lipgloss.Color("#6B97B8")
)

var (
	jaxBannerRows = [5]string{
		"      ██  █████  ██   ██",
		"      ██ ██   ██  ██ ██ ",
		"      ██ ███████   ███  ",
		"██    ██ ██   ██  ██ ██ ",
		" ██████  ██   ██ ██   ██",
	}
	stepRailLabels = [4]string{"Scan", "Workspace", "Integrations", "Install"}
)

type theme struct {
	noColor bool

	title       lipgloss.Style
	body        lipgloss.Style
	label       lipgloss.Style
	muted       lipgloss.Style
	dim         lipgloss.Style
	brand       lipgloss.Style
	brandSoft   lipgloss.Style
	sage        lipgloss.Style
	sageSoft    lipgloss.Style
	pass        lipgloss.Style
	warn        lipgloss.Style
	fail        lipgloss.Style
	info        lipgloss.Style
	spinner     lipgloss.Style
	key         lipgloss.Style
	card        lipgloss.Style
	bannerCard  lipgloss.Style
	warnCard    lipgloss.Style
	failCard    lipgloss.Style
	successCard lipgloss.Style
	gradient    [5]lipgloss.Style
}

func newTheme(interactive bool) theme {
	noColor := !interactive || os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb"
	if noColor {
		plain := lipgloss.NewStyle()
		bold := lipgloss.NewStyle().Bold(true)
		box := lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).Padding(0, 1)
		return theme{
			noColor:     true,
			title:       bold,
			body:        plain,
			label:       bold,
			muted:       plain,
			dim:         plain,
			brand:       bold,
			brandSoft:   plain,
			sage:        plain,
			sageSoft:    plain,
			pass:        plain,
			warn:        plain,
			fail:        bold,
			info:        plain,
			spinner:     bold,
			key:         bold,
			card:        box,
			bannerCard:  box,
			warnCard:    box,
			failCard:    box,
			successCard: box,
			gradient:    [5]lipgloss.Style{bold, bold, bold, bold, bold},
		}
	}

	baseCard := lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).Padding(0, 1)
	return theme{
		noColor:     false,
		title:       lipgloss.NewStyle().Bold(true).Foreground(colorInk),
		body:        lipgloss.NewStyle().Foreground(colorBodyInk),
		label:       lipgloss.NewStyle().Bold(true).Foreground(colorCoralSoft),
		muted:       lipgloss.NewStyle().Foreground(colorMuted),
		dim:         lipgloss.NewStyle().Foreground(colorDim),
		brand:       lipgloss.NewStyle().Bold(true).Foreground(colorCoral500),
		brandSoft:   lipgloss.NewStyle().Foreground(colorCoralSoft),
		sage:        lipgloss.NewStyle().Foreground(colorSage500),
		sageSoft:    lipgloss.NewStyle().Foreground(colorSage300),
		pass:        lipgloss.NewStyle().Foreground(colorSuccess),
		warn:        lipgloss.NewStyle().Foreground(colorWarning),
		fail:        lipgloss.NewStyle().Bold(true).Foreground(colorDanger),
		info:        lipgloss.NewStyle().Foreground(colorInfo),
		spinner:     lipgloss.NewStyle().Bold(true).Foreground(colorCoral500),
		key:         lipgloss.NewStyle().Bold(true).Foreground(colorCoralSoft),
		card:        baseCard.BorderForeground(colorBorder),
		bannerCard:  baseCard.BorderForeground(colorBorderStrong),
		warnCard:    baseCard.BorderForeground(colorWarning),
		failCard:    baseCard.BorderForeground(colorDanger),
		successCard: baseCard.BorderForeground(colorSuccess),
		gradient: [5]lipgloss.Style{
			lipgloss.NewStyle().Bold(true).Foreground(colorCoral600),
			lipgloss.NewStyle().Bold(true).Foreground(colorCoral500),
			lipgloss.NewStyle().Bold(true).Foreground(colorCoral400),
			lipgloss.NewStyle().Bold(true).Foreground(colorCoralSoft),
			lipgloss.NewStyle().Bold(true).Foreground(colorWarning),
		},
	}
}

// jaxosHuhTheme builds a custom huh.Theme using only Jax OS terracotta, sage,
// and warm-stone tokens — never Charm's default purple/pink palette.
func jaxosHuhTheme(noColor bool) *huh.Theme {
	t := huh.ThemeBase()
	if noColor {
		t.Focused.SelectSelector = lipgloss.NewStyle().SetString("> ")
		t.Focused.MultiSelectSelector = lipgloss.NewStyle().SetString("> ")
		t.Focused.SelectedPrefix = lipgloss.NewStyle().SetString("[x] ")
		t.Focused.UnselectedPrefix = lipgloss.NewStyle().SetString("[ ] ")
		t.Blurred.SelectSelector = lipgloss.NewStyle().SetString("  ")
		t.Blurred.MultiSelectSelector = lipgloss.NewStyle().SetString("  ")
		t.Blurred.SelectedPrefix = lipgloss.NewStyle().SetString("[x] ")
		t.Blurred.UnselectedPrefix = lipgloss.NewStyle().SetString("[ ] ")
		return t
	}

	t.Form.Base = lipgloss.NewStyle()
	t.Group.Title = lipgloss.NewStyle().Foreground(colorInk).Bold(true)
	t.Group.Description = lipgloss.NewStyle().Foreground(colorMuted)
	t.FieldSeparator = lipgloss.NewStyle().SetString("\n")

	t.Focused.Base = lipgloss.NewStyle().
		PaddingLeft(1).
		BorderStyle(lipgloss.ThickBorder()).
		BorderLeft(true).
		BorderForeground(colorCoral500)
	t.Focused.Card = t.Focused.Base
	t.Focused.Title = lipgloss.NewStyle().Foreground(colorInk).Bold(true)
	t.Focused.NoteTitle = lipgloss.NewStyle().Foreground(colorCoral500).Bold(true).MarginBottom(1)
	t.Focused.Description = lipgloss.NewStyle().Foreground(colorMuted)
	t.Focused.ErrorIndicator = lipgloss.NewStyle().Foreground(colorDanger).SetString(" *")
	t.Focused.ErrorMessage = lipgloss.NewStyle().Foreground(colorDanger)

	t.Focused.SelectSelector = lipgloss.NewStyle().Foreground(colorCoral500).SetString("▸ ")
	t.Focused.Option = lipgloss.NewStyle().Foreground(colorBodyInk)
	t.Focused.NextIndicator = lipgloss.NewStyle().Foreground(colorCoralSoft).MarginLeft(1).SetString("→")
	t.Focused.PrevIndicator = lipgloss.NewStyle().Foreground(colorCoralSoft).MarginRight(1).SetString("←")

	t.Focused.MultiSelectSelector = lipgloss.NewStyle().Foreground(colorCoral500).SetString("▸ ")
	t.Focused.SelectedOption = lipgloss.NewStyle().Foreground(colorInk).Bold(true)
	t.Focused.SelectedPrefix = lipgloss.NewStyle().Foreground(colorSuccess).SetString("✓ ")
	t.Focused.UnselectedOption = lipgloss.NewStyle().Foreground(colorBodyInk)
	t.Focused.UnselectedPrefix = lipgloss.NewStyle().Foreground(colorDim).SetString("○ ")

	t.Focused.TextInput.Cursor = lipgloss.NewStyle().Foreground(colorCoral500)
	t.Focused.TextInput.CursorText = lipgloss.NewStyle().Foreground(colorInk)
	t.Focused.TextInput.Placeholder = lipgloss.NewStyle().Foreground(colorDim)
	t.Focused.TextInput.Prompt = lipgloss.NewStyle().Foreground(colorCoral500)
	t.Focused.TextInput.Text = lipgloss.NewStyle().Foreground(colorInk)

	t.Focused.FocusedButton = lipgloss.NewStyle().
		Foreground(colorSurface).
		Background(colorCoral500).
		Bold(true).
		Padding(0, 2).
		MarginRight(1)
	t.Focused.BlurredButton = lipgloss.NewStyle().
		Foreground(colorBodyInk).
		Background(colorBorder).
		Padding(0, 2).
		MarginRight(1)
	t.Focused.Next = t.Focused.FocusedButton

	t.Blurred = t.Focused
	t.Blurred.Base = lipgloss.NewStyle().
		PaddingLeft(1).
		BorderStyle(lipgloss.NormalBorder()).
		BorderLeft(true).
		BorderForeground(colorBorder)
	t.Blurred.Card = t.Blurred.Base
	t.Blurred.Title = lipgloss.NewStyle().Foreground(colorBodyInk)
	t.Blurred.Description = lipgloss.NewStyle().Foreground(colorDim)
	t.Blurred.SelectSelector = lipgloss.NewStyle().SetString("  ")
	t.Blurred.MultiSelectSelector = lipgloss.NewStyle().SetString("  ")
	t.Blurred.TextInput.Prompt = lipgloss.NewStyle().Foreground(colorDim)
	t.Blurred.TextInput.Text = lipgloss.NewStyle().Foreground(colorMuted)
	t.Blurred.NextIndicator = lipgloss.NewStyle()
	t.Blurred.PrevIndicator = lipgloss.NewStyle()

	t.Help.ShortKey = lipgloss.NewStyle().Foreground(colorCoralSoft)
	t.Help.ShortDesc = lipgloss.NewStyle().Foreground(colorMuted)
	t.Help.ShortSeparator = lipgloss.NewStyle().Foreground(colorDim)
	t.Help.Ellipsis = lipgloss.NewStyle().Foreground(colorDim)
	t.Help.FullKey = lipgloss.NewStyle().Foreground(colorCoralSoft)
	t.Help.FullDesc = lipgloss.NewStyle().Foreground(colorMuted)
	t.Help.FullSeparator = lipgloss.NewStyle().Foreground(colorDim)

	return t
}

func cardOuterWidth(termWidth int) int {
	if termWidth <= 0 {
		return 76
	}
	w := termWidth - 2
	if w > 78 {
		return 78
	}
	if w < 44 {
		if termWidth > 20 {
			return termWidth
		}
		return 44
	}
	return w
}

func cardInnerWidth(termWidth int) int {
	// Lip Gloss Width includes padding and excludes the 2 border columns.
	w := cardOuterWidth(termWidth) - 2
	if w < 24 {
		return 24
	}
	return w
}

func (t theme) renderBanner(termWidth int) string {
	inner := cardInnerWidth(termWidth)
	contentWidth := inner - 2 // Padding(0, 1) takes 2 cols.

	// Fall back to a crisp compact banner only on very narrow terminals so the
	// geometric JAX block is never clipped or wrapped mid-glyph.
	if termWidth > 0 && contentWidth < 62 {
		line1 := t.brand.Render("JAX ▪ ") + t.title.Render("OS")
		line2 := t.body.Render("Self-hosted agent cockpit")
		line3 := t.muted.Render("spec ─▶ review ─▶ build ─▶ merge")
		return t.bannerCard.Width(inner).Render(strings.Join([]string{line1, line2, line3}, "\n"))
	}

	arrow := t.brandSoft.Render("─▶")
	right := [5]string{
		"   " + t.brand.Render("▪") + "  " + t.title.Render("OS"),
		"      " + t.body.Render("Self-hosted agent cockpit"),
		"      " + t.muted.Render("spec ") + arrow + t.muted.Render(" review ") + arrow + t.muted.Render(" build ") + arrow + t.muted.Render(" merge"),
		"",
		"",
	}
	rows := make([]string, 5)
	for i := range jaxBannerRows {
		rows[i] = t.gradient[i].Render(jaxBannerRows[i]) + right[i]
	}
	return t.bannerCard.Width(inner).Render(strings.Join(rows, "\n"))
}

func (t theme) renderStepRail(step int, allDone bool) string {
	active := step
	if active < 0 {
		active = 0
	}
	if active > len(stepRailLabels)-1 {
		active = len(stepRailLabels) - 1
	}

	var b strings.Builder
	for i, name := range stepRailLabels {
		if i > 0 {
			if allDone || i-1 < active {
				b.WriteString(t.sage.Render(" ── "))
			} else {
				b.WriteString(t.dim.Render(" ── "))
			}
		}
		switch {
		case allDone || i < active:
			b.WriteString(t.pass.Render("✓ " + name))
		case i == active:
			b.WriteString(t.brand.Render("● " + name))
		default:
			b.WriteString(t.dim.Render("○ " + name))
		}
	}
	return " " + b.String()
}

func (t theme) renderHelp(pairs ...string) string {
	sep := t.dim.Render("  ·  ")
	parts := make([]string, 0, len(pairs)/2)
	for i := 0; i+1 < len(pairs); i += 2 {
		parts = append(parts, t.key.Render(pairs[i])+" "+t.muted.Render(pairs[i+1]))
	}
	return " " + strings.Join(parts, sep)
}

func (t theme) status(check Check) string {
	marker := "?"
	style := t.muted
	switch check.Status {
	case StatusPass:
		marker = "✓"
		style = t.pass
	case StatusWarn:
		marker = "!"
		style = t.warn
	case StatusFail:
		marker = "✗"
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
