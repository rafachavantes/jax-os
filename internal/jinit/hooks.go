package jinit

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

// hookSource mirrors .githooks/commit-msg byte for byte.
const hookSource = "#!/bin/sh\n" +
	"# AGENTS.md rule: no Co-Authored-By trailers. Strip rather than reject so agent commits never fail on it.\n" +
	"sed -i '/^Co-Authored-By:/Id' \"$1\"\n"

type hookAction struct {
	action string
	label  string
}

func (o *options) hookConfigured(canonical string) string {
	value := o.gitConfigValue(canonical, "core.hooksPath")
	if value == "" {
		return ""
	}
	if !filepath.IsAbs(value) {
		value = filepath.Join(canonical, value)
	}
	return value
}

func nonSampleHooks(directory string) bool {
	entries, err := os.ReadDir(directory)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if entry.Type().IsRegular() && !strings.HasSuffix(entry.Name(), ".sample") {
			return true
		}
	}
	return false
}

func sameHookFile(path string) bool {
	raw, err := os.ReadFile(path)
	return err == nil && bytes.Equal(raw, []byte(hookSource))
}

func hookLabel(path, canonical string) string {
	if containsPath(path, canonical) {
		if rel, err := filepath.Rel(canonical, path); err == nil {
			return rel
		}
	}
	return "hook: already installed"
}

func (o *options) hookPlan(canonical, hooksMode string) (hookAction, error) {
	if hooksMode == "preserve" {
		return hookAction{action: "preserve", label: "hook: preserved (--hooks preserve)"}, nil
	}
	if configured := o.hookConfigured(canonical); configured != "" {
		target := filepath.Join(configured, "commit-msg")
		if _, err := os.Stat(target); err == nil {
			if sameHookFile(target) {
				return hookAction{action: "already", label: hookLabel(target, canonical)}, nil
			}
		} else if errors.Is(err, os.ErrNotExist) {
			return hookAction{action: "preserve", label: "hook: preserved (core.hooksPath " + configured + ")"}, nil
		} else {
			return hookAction{action: "preserve", label: "hook: preserved (unreadable " + configured + ")"}, nil
		}
		return hookAction{action: "preserve", label: "hook: preserved (core.hooksPath " + configured + ")"}, nil
	}
	defaultDir, err := o.gitMetadataPath(canonical,
		[]string{"git", "rev-parse", "--git-path", "hooks"}, "git rev-parse --git-path hooks")
	if err != nil {
		return hookAction{}, err
	}
	candidate := filepath.Join(defaultDir, "commit-msg")
	if sameHookFile(candidate) {
		return hookAction{action: "already", label: hookLabel(candidate, canonical)}, nil
	}
	if nonSampleHooks(defaultDir) {
		return hookAction{action: "preserve", label: "hook: preserved (existing hooks in " + defaultDir + ")"}, nil
	}
	if nonSampleHooks(filepath.Join(canonical, ".githooks")) {
		return hookAction{action: "preserve", label: "hook: preserved (existing .githooks hooks)"}, nil
	}
	return hookAction{action: "install"}, nil
}

func (o *options) commitMsgDestination(canonical, target string) (string, error) {
	if target == "" {
		return o.resolveDest(canonical, ".githooks/commit-msg")
	}
	common, err := o.gitMetadataPath(canonical,
		[]string{"git", "rev-parse", "--git-common-dir"}, "git rev-parse --git-common-dir")
	if err != nil {
		return "", err
	}
	resolved, err := resolvePath(target)
	if err != nil || resolved != filepath.Clean(target) {
		return "", &refusal{code: "path-outside-allowlist"}
	}
	if !containsPath(target, common) || !containsPath(target, o.allowlistRoot) {
		return "", &refusal{code: "path-outside-allowlist"}
	}
	if filepath.Dir(target) != filepath.Join(common, "hooks") {
		return "", &refusal{code: "path-outside-allowlist"}
	}
	return target, nil
}

func (o *options) installCommitMsgHook(canonical, target string, dryRun bool, st *state) error {
	dest, err := o.commitMsgDestination(canonical, target)
	if err != nil {
		return err
	}
	if _, err := os.Lstat(dest); err == nil {
		st.kept = append(st.kept, hookLabel(dest, canonical))
		return nil
	}
	if !dryRun {
		if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
			return readerError("githooks")
		}
		if err := writeNew(dest, []byte(hookSource), 0o755); err != nil {
			return readerError("githooks")
		}
	}
	st.record("create", hookLabel(dest, canonical))
	return nil
}

func (o *options) bootstrapHooks(canonical, hooksMode string, dryRun bool, st *state) error {
	if hooksMode == "preserve" {
		st.kept = append(st.kept, "hook: preserved (--hooks preserve)")
		return nil
	}
	if dryRun {
		if _, err := os.Lstat(filepath.Join(canonical, ".git")); err != nil {
			probe, err := nearestExistingAncestor(canonical)
			if err != nil {
				return &refusal{code: "path-outside-allowlist"}
			}
			if configured := o.gitConfigValue(probe, "core.hooksPath"); configured != "" {
				st.kept = append(st.kept, "hook: preserved (core.hooksPath "+configured+")")
				return nil
			}
			st.record("create", "hook: native commit-msg (conditional on post-init validation and no template-supplied hooks)")
			return nil
		}
	}
	plan, err := o.hookPlan(canonical, hooksMode)
	if err != nil {
		return err
	}
	if plan.action == "preserve" || plan.action == "already" {
		st.kept = append(st.kept, plan.label)
		return nil
	}
	hooksDir, err := o.gitMetadataPath(canonical,
		[]string{"git", "rev-parse", "--git-path", "hooks"}, "git rev-parse --git-path hooks")
	if err != nil {
		return err
	}
	return o.installCommitMsgHook(canonical, filepath.Join(hooksDir, "commit-msg"), dryRun, st)
}
