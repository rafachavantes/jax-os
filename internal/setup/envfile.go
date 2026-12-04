package setup

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

type envAction struct {
	key    string
	action string
}

func validateEnvValues(values map[string]string) error {
	for key, value := range values {
		if strings.ContainsAny(value, "\r\n\x00") {
			return fmt.Errorf("setup-refused: secret %s must not contain newline, carriage return or NUL", key)
		}
	}
	return nil
}

// mergeEnvText preserves every unrelated line and returns the merged text plus
// the per-key action (add/update/keep). Values are always serialized as
// KEY="<value>" so core.ParseEnvValue round-trips them.
func mergeEnvText(existing string, values map[string]string) (string, []envAction, bool, error) {
	if err := validateEnvValues(values); err != nil {
		return "", nil, false, err
	}
	text := existing
	if text != "" && !strings.HasSuffix(text, "\n") {
		text += "\n"
	}
	actions := []envAction{}
	changed := false
	for _, key := range SecretKeys {
		value, ok := values[key]
		if !ok || value == "" {
			continue
		}
		current, found := core.ParseEnvValue(text, key)
		if found && current == value {
			actions = append(actions, envAction{key: key, action: "keep"})
			continue
		}
		line := key + "=\"" + value + "\""
		if !found {
			text += line + "\n"
			changed = true
			actions = append(actions, envAction{key: key, action: "add"})
			continue
		}
		lines := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
		out := make([]string, 0, len(lines))
		replaced := false
		for _, existingLine := range lines {
			if strings.HasPrefix(existingLine, key+"=") {
				if !replaced {
					out = append(out, line)
					replaced = true
				}
				continue
			}
			out = append(out, existingLine)
		}
		text = strings.Join(out, "\n") + "\n"
		changed = true
		actions = append(actions, envAction{key: key, action: "update"})
	}
	return text, actions, changed, nil
}

func applyEnvFile(plan *Plan, guard *guard, opts Options, cfg Config) error {
	if err := validateEnvValues(cfg.Secrets); err != nil {
		return err
	}
	path := filepath.Join(opts.JaxosHome, ".env")
	existingRaw, err := guard.readNoSymlink(path)
	existed := true
	switch {
	case err == nil:
	case errors.Is(err, os.ErrNotExist):
		existed = false
		existingRaw = nil
	default:
		return err
	}
	text, actions, changed, err := mergeEnvText(string(existingRaw), cfg.Secrets)
	if err != nil {
		return err
	}
	for _, action := range actions {
		plan.Add("env", path, action.key+" "+action.action)
	}
	if existed && !changed {
		return nil
	}
	if !plan.DryRun {
		if err := guard.ensureDir(opts.JaxosHome, 0o700); err != nil {
			return err
		}
		if existed {
			if backup, err := guard.backupFile(path); err != nil {
				return err
			} else if backup != "" {
				plan.Add("backup", backup, "env")
			}
		}
		if err := guard.atomicReplace(path, []byte(text), 0o600); err != nil {
			return err
		}
	}
	if !existed {
		plan.Add("env", path, "create 0600")
	}
	return nil
}
