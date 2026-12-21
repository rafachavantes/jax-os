package flow

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

func persistLaunchSelection(manifestPath string, manifest map[string]any, selection map[string]any, controlRepo string) error {
	record := map[string]any{}
	for _, key := range launchKeys {
		value, ok := selection[key]
		if !ok {
			return configedit.Refuse("agent-profile-conflict")
		}
		record[key] = value
	}
	runID := strValue(manifest, "run_id")
	if !core.RunIDRe.MatchString(runID) {
		return Refuse("path-outside-allowlist")
	}
	expected := filepath.Join(manifestDir(controlRepo, runID), "manifest.json")
	if ResolveLoose(manifestPath) != ResolveLoose(expected) {
		return Refuse("path-outside-allowlist")
	}
	info, err := os.Lstat(manifestPath)
	if err != nil {
		return Refuse("agent-settings-permissions")
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return Refuse("agent-settings-symlink")
	}
	if !info.Mode().IsRegular() {
		return Refuse("agent-settings-permissions")
	}
	payload := map[string]any{}
	for key, value := range manifest {
		payload[key] = value
	}
	payload["launch_selection"] = record
	raw, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	var random [8]byte
	_, _ = randReadInto(random[:])
	tmp := filepath.Join(filepath.Dir(manifestPath), "."+filepath.Base(manifestPath)+"."+hex.EncodeToString(random[:])+".tmp")
	fd, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	if _, err := fd.Write(raw); err != nil {
		_ = fd.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := fd.Sync(); err != nil {
		_ = fd.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := fd.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, manifestPath); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	manifest["launch_selection"] = record
	return nil
}

func randReadInto(buf []byte) (int, error) {
	f, err := os.Open("/dev/urandom")
	if err != nil {
		return 0, err
	}
	defer func() { _ = f.Close() }()
	return f.Read(buf)
}

func resolveManagedLaunch(e *Env, manifest map[string]any, worktree, manifestPath, controlRepo string) ([]string, map[string]any, error) {
	claim, err := configedit.ClaimLock(filepath.Join(e.JaxosHome, "agent-settings.lock"))
	if err != nil {
		code, _ := configedit.CodeOf(err)
		return nil, nil, Refuse(code)
	}
	defer func() { _ = claim.Close() }()
	settings, err := agentsettings.ReadSettings(filepath.Join(e.JaxosHome, "agent-settings.json"))
	if err != nil {
		code, _ := configedit.CodeOf(err)
		return nil, nil, Refuse(code)
	}
	if settings == nil || settings.Builders == nil {
		return nil, nil, Refuse("agent-settings-uninitialized")
	}
	if err := requireSourceRevisions(e, settings); err != nil {
		code, _ := configedit.CodeOf(err)
		return nil, nil, Refuse(code)
	}
	profileName := strValue(manifest, "requested_profile")
	if profileName != "default" && profileName != "fallback" {
		return nil, nil, Refuse("agent-profile-conflict")
	}
	profile := settings.Builders.Default
	if profileName == "fallback" {
		profile = settings.Builders.Fallback
	}
	childEnv, err := builderEnvironment(e, profile)
	if err != nil {
		if refusal, ok := asRefusal(err); ok {
			return nil, nil, refusal
		}
		if code, ok := configedit.CodeOf(err); ok {
			return nil, nil, Refuse(code)
		}
		return nil, nil, Refuse("agent-settings-permissions")
	}
	effective, err := readEffectiveConfig(e, childEnv, worktree)
	if err != nil {
		code, _ := configedit.CodeOf(err)
		return nil, nil, Refuse(code)
	}
	selection, err := resolveManagedProfile(settings, profileName, effective)
	if err != nil {
		code, _ := configedit.CodeOf(err)
		return nil, nil, Refuse(code)
	}
	if err := persistLaunchSelection(manifestPath, manifest, selection, controlRepo); err != nil {
		if refusal, ok := asRefusal(err); ok {
			return nil, nil, refusal
		}
		return nil, nil, Refuse("agent-profile-conflict")
	}
	return childEnv, selection, nil
}

func emitLaunchRecord(e *Env, manifest map[string]any, selection map[string]any, worktree, controlRepo string) {
	if selection == nil {
		return
	}
	moment := e.now().UTC()
	event := map[string]any{
		"run_id": strValue(manifest, "run_id"), "project": strValue(manifest, "project"),
		"role": "builder", "type": "builder-launched", "source": "deterministic", "emitter": "wrapper",
		"payload": map[string]any{
			"launched_at":   moment.Format(time.RFC3339Nano),
			"worktree":      worktree,
			"runtime_model": selection["runtime_model"],
			"model":         selection["model"],
			"profile":       selection["profile_name"],
		},
	}
	spool := filepath.Join(manifestDir(controlRepo, strValue(manifest, "run_id")), fmt.Sprintf("launch-%d.json", time.Now().UnixNano()))
	if err := writeSpoolAt(spool, event); err != nil {
		return
	}
	if _, err := e.PostEvent(event); err != nil {
		return
	}
	_ = os.Remove(spool)
}
