package flow

import (
	"errors"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

var presetLineRe = regexp.MustCompile(`(?m)^\*\*Preset: ` + "`" + `([a-z0-9]+(?:-[a-z0-9]+)*)` + "`" + `\*\*`)

var mergeDirectiveRe = regexp.MustCompile(`^[ \t]*[-*+][ \t]+Merge (method|subject):(.*)$`)

var mergeDirectiveValueRe = regexp.MustCompile("^[ \\t]*`([A-Za-z][A-Za-z-]*)`[ \\t]*$")

var targetStopRe = regexp.MustCompile(`(?m)^[ \t]*(?:[-*+][ \t]+|#{1,6}[ \t]+|\*\*Preset:)`)

var targetTokenRe = regexp.MustCompile("`([a-z0-9][a-z0-9/_-]*)`")

const directPreset = "direct"

var localPresets = []string{"single-branch", "dual-branch"}
var prPresets = []string{"single-branch-pr", "dual-branch-pr"}
var releasePresets = []string{"dual-branch-pr"}

var mergeMethodValues = []string{"merge", "squash", "rebase", "auto"}
var mergeSubjectValues = []string{"default", "pr-title", "phase"}

func containsString(list []string, value string) bool {
	for _, item := range list {
		if item == value {
			return true
		}
	}
	return false
}

type presetDetails struct {
	Name  string
	Block string
	Start int
	End   int
	Text  string
}

func readSafeAgentsPolicy(e *Env, root string) (string, bool, error) {
	text, found, err := core.ReadSafeAgentsPolicy(root, e.AllowlistRoot)
	if err != nil {
		if errors.Is(err, core.ErrPolicyOutsideAllowlist) {
			return "", false, Refuse("path-outside-allowlist")
		}
		return "", false, Refuse("preset-unknown", "hint: "+filepath.Join(root, "AGENTS.md")+" could not be read safely")
	}
	return text, found, nil
}

// requireGitRepoAndPreset resolves the repository root and refuses projects
// whose AGENTS.md declares the `direct` preset.
func requireGitRepoAndPreset(e *Env, cwd string, strict bool) (string, error) {
	repo, err := requireToplevel(e, cwd, strict)
	if err == nil {
		if !Contained(repo, e.AllowlistRoot) {
			return "", Refuse("path-outside-allowlist")
		}
		owner, resolved := controlOwner(e, repo)
		if !resolved || !Contained(owner, e.AllowlistRoot) {
			return "", Refuse("path-outside-allowlist")
		}
		text, found, readErr := readSafeAgentsPolicy(e, owner)
		if readErr != nil {
			return "", readErr
		}
		if found {
			presets := core.ActiveDeployPolicyPresets(text)
			if len(presets) == 1 && presets[0] == directPreset {
				return "", Refuse("preset-not-git", "hint: project uses Preset: direct; execute directly and track with jaxflow record")
			}
			if len(presets) > 1 {
				return "", Refuse("preset-unknown")
			}
		}
		return repo, nil
	}
	if r, ok := asRefusal(err); ok && r.Code == "not-a-git-toplevel" {
		canonical := ResolveLoose(cwd)
		if Contained(canonical, e.AllowlistRoot) {
			text, found, readErr := readSafeAgentsPolicy(e, canonical)
			if readErr != nil {
				return "", readErr
			}
			if found && core.IsActiveDirectPreset(text) {
				return "", Refuse("preset-not-git", "hint: project uses Preset: direct; execute directly and track with jaxflow record")
			}
		}
	}
	return "", err
}

func presetBlockDetails(e *Env, repo string) (presetDetails, error) {
	body, found, err := readSafeAgentsPolicy(e, repo)
	if err != nil {
		return presetDetails{}, err
	}
	if !found {
		return presetDetails{}, nil
	}
	matches := presetLineRe.FindAllStringSubmatchIndex(body, -1)
	var maskedAt map[int]core.MaskedLine
	active := matches[:0]
	for _, m := range matches {
		if body[m[2]:m[3]] == directPreset {
			if maskedAt == nil {
				maskedLines := core.MaskedPolicyLines(body)
				maskedAt = make(map[int]core.MaskedLine, len(maskedLines))
				for _, ml := range maskedLines {
					maskedAt[ml.Offset] = ml
				}
			}
			ml, ok := maskedAt[m[0]]
			if !ok || !ml.Active || !presetLineRe.MatchString(ml.Line) {
				continue
			}
		}
		active = append(active, m)
	}
	matches = active
	if len(matches) == 0 {
		return presetDetails{Text: body}, nil
	}
	if len(matches) > 1 {
		return presetDetails{}, Refuse("preset-unknown")
	}
	m := matches[0]
	name := body[m[2]:m[3]]
	start := m[0]
	tail := body[start+1:]
	boundary := regexp.MustCompile(`(?m)^\*\*Preset: |^## `).FindStringIndex(tail)
	end := len(body)
	if boundary != nil {
		end = start + 1 + boundary[0]
	}
	return presetDetails{Name: name, Block: body[start:end], Start: start, End: end, Text: body}, nil
}

type maskedLine struct {
	offset int
	line   string
	active bool
}

func maskedPolicyLines(text string) []maskedLine {
	var out []maskedLine
	fence := ""
	inComment := false
	offset := 0
	remaining := text
	for len(remaining) > 0 {
		var raw string
		if idx := strings.IndexByte(remaining, '\n'); idx >= 0 {
			raw = remaining[:idx+1]
			remaining = remaining[idx+1:]
		} else {
			raw = remaining
			remaining = ""
		}
		line := strings.TrimRight(raw, "\r\n")
		stripped := strings.TrimSpace(line)
		active := true
		switch {
		case inComment:
			active = false
			if strings.Contains(line, "-->") {
				inComment = false
			}
		case fence != "":
			active = false
			if strings.HasPrefix(stripped, fence) {
				fence = ""
			}
		case strings.HasPrefix(stripped, "```") || strings.HasPrefix(stripped, "~~~"):
			active = false
			fence = stripped[:3]
		case strings.HasPrefix(stripped, ">"):
			active = false
		default:
			if opened := strings.Index(line, "<!--"); opened >= 0 && !strings.Contains(line[opened+4:], "-->") {
				inComment = true
			}
		}
		out = append(out, maskedLine{offset: offset, line: line, active: active})
		offset += len(raw)
	}
	return out
}

type policyDirective struct {
	offset    int
	key       string
	remainder string
	line      string
}

func policyDirectives(text string) []policyDirective {
	var found []policyDirective
	for _, masked := range maskedPolicyLines(text) {
		if !masked.active {
			continue
		}
		if m := mergeDirectiveRe.FindStringSubmatch(masked.line); m != nil {
			found = append(found, policyDirective{offset: masked.offset, key: m[1], remainder: m[2], line: masked.line})
		}
	}
	return found
}

func policyInvalid(detail string) *Refusal {
	return Refuse("merge-policy-invalid", "hint: "+detail)
}

// mergeConventions returns (method, subject) from the selected preset block.
func mergeConventions(e *Env, repo string) (string, string, error) {
	details, err := presetBlockDetails(e, repo)
	if err != nil {
		return "", "", err
	}
	directives := policyDirectives(details.Text)
	for _, directive := range directives {
		if details.Name == "" || directive.offset < details.Start || directive.offset >= details.End {
			return "", "", policyInvalid("`Merge " + directive.key + "` is outside the selected Deploy policy preset block; move it inside the chosen preset block")
		}
	}
	seen := map[string]bool{}
	values := map[string]string{}
	for _, directive := range directives {
		if seen[directive.key] {
			return "", "", policyInvalid("duplicate `Merge " + directive.key + "` line")
		}
		seen[directive.key] = true
		m := mergeDirectiveValueRe.FindStringSubmatch(directive.remainder)
		if m == nil {
			return "", "", policyInvalid("`Merge " + directive.key + "` must be exactly one backtick-quoted value")
		}
		values[directive.key] = m[1]
	}
	method := values["method"]
	if method == "" {
		method = "merge"
	}
	subject := values["subject"]
	if subject == "" {
		subject = "default"
	}
	if !containsString(mergeMethodValues, method) {
		return "", "", policyInvalid("unknown `Merge method` value `" + bound(method, 40) + "`; valid values: " + strings.Join(mergeMethodValues, ", "))
	}
	if !containsString(mergeSubjectValues, subject) {
		return "", "", policyInvalid("unknown `Merge subject` value `" + bound(subject, 40) + "`; valid values: " + strings.Join(mergeSubjectValues, ", "))
	}
	if containsString(localPresets, details.Name) {
		if details.Name == "single-branch" && method != "merge" && method != "squash" {
			return "", "", policyInvalid("`single-branch` supports only `merge` or `squash`")
		}
		if details.Name != "single-branch" && values["method"] != "" {
			return "", "", policyInvalid("local-merge presets cannot configure `Merge method`")
		}
		if subject == "pr-title" {
			return "", "", policyInvalid("`Merge subject: pr-title` is invalid for local-merge presets")
		}
	} else if containsString(prPresets, details.Name) {
		if method == "auto" && subject == "phase" {
			return "", "", policyInvalid("`auto` cannot be combined with `Merge subject: phase`")
		}
		if method == "rebase" && (subject == "pr-title" || subject == "phase") {
			return "", "", policyInvalid("`rebase` cannot be combined with `Merge subject: " + subject + "`")
		}
	}
	return method, subject, nil
}

func directiveTarget(block, phrase string) (string, bool) {
	position := strings.Index(block, phrase)
	if position < 0 {
		return "", false
	}
	tail := block[position+len(phrase):]
	span := tail
	if stop := targetStopRe.FindStringIndex(tail); stop != nil {
		span = tail[:stop[0]]
	}
	m := targetTokenRe.FindStringSubmatch(span)
	if m == nil {
		return "", false
	}
	return m[1], true
}

func defaultBranch(e *Env, repo string) string {
	origin := e.run([]string{"git", "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"}, repo)
	if origin.Code == 0 {
		if value := strings.TrimSpace(origin.Stdout); value != "" {
			parts := strings.Split(value, "/")
			return parts[len(parts)-1]
		}
	}
	for _, name := range []string{"main", "master"} {
		probe := e.run([]string{"git", "show-ref", "--verify", "--quiet", "refs/heads/" + name}, repo)
		if probe.Code == 0 {
			return name
		}
	}
	return "main"
}

// resolveDeliveryTarget returns (target, noPresetBlock, preset).
func resolveDeliveryTarget(e *Env, repo string) (string, bool, string, error) {
	details, err := presetBlockDetails(e, repo)
	if err != nil {
		return "", false, "", err
	}
	if details.Name == "" {
		return defaultBranch(e, repo), true, "", nil
	}
	if !containsString(localPresets, details.Name) && !containsString(prPresets, details.Name) {
		return "", false, "", Refuse("preset-unknown", "hint: unknown preset `"+bound(details.Name, 40)+"`; valid presets: "+strings.Join(append(append([]string{}, localPresets...), prPresets...), ", "))
	}
	target, ok := directiveTarget(details.Block, "Delivery target:")
	if !ok {
		return "", false, "", Refuse("preset-unknown")
	}
	return target, false, details.Name, nil
}

func resolveProductionTarget(e *Env, repo string) (string, error) {
	details, err := presetBlockDetails(e, repo)
	if err != nil {
		return "", err
	}
	if !containsString(releasePresets, details.Name) {
		return "", Refuse("production-target-unconfigured")
	}
	target, ok := directiveTarget(details.Block, "Production target:")
	if !ok {
		return "", Refuse("production-target-unconfigured")
	}
	return target, nil
}

func requiredTargetForBranch(e *Env, repo, branch string) (string, string, error) {
	target, _, preset, err := resolveDeliveryTarget(e, repo)
	if err != nil {
		return "", "", err
	}
	if strings.HasPrefix(branch, "release/") {
		production, err := resolveProductionTarget(e, repo)
		if err != nil {
			return "", "", err
		}
		return production, preset, nil
	}
	return target, preset, nil
}

// --- cleanup / mission / audit ----------------------------------------------
