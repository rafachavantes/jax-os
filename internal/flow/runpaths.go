package flow

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
	workflowcontracts "github.com/rafachavantes/jax-os/workflow/contracts"
)

// RunPaths is the run-owned directory set under a repo.
type RunPaths struct {
	Scratch        string
	Report         string
	Tests          string
	ReviewerOutput string
	ReportsRoot    string
}

// SafeRunPaths creates `<repo>/.local/{scratch,reports}` and returns collision-free paths.
func SafeRunPaths(repo, runID string) (RunPaths, error) {
	if !core.RunIDRe.MatchString(runID) {
		return RunPaths{}, fmt.Errorf("run path collision")
	}
	repoResolved := ResolveLoose(repo)
	if info, err := filepath.EvalSymlinks(repo); err != nil || filepath.Clean(info) != repoResolved {
		return RunPaths{}, fmt.Errorf("repo must be canonical")
	}
	local := filepath.Join(repoResolved, ".local")
	for _, dir := range []string{local, filepath.Join(local, "scratch"), filepath.Join(local, "reports")} {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return RunPaths{}, err
		}
		resolved := ResolveLoose(dir)
		if !Contained(resolved, repoResolved) {
			return RunPaths{}, fmt.Errorf("path escapes repo")
		}
	}
	scratch := filepath.Join(local, "scratch", runID)
	report := filepath.Join(local, "reports", runID+".md")
	tests := filepath.Join(local, "reports", runID+".tests.txt")
	if _, err := os.Lstat(scratch); err == nil {
		return RunPaths{}, fmt.Errorf("run path collision")
	}
	if _, err := os.Lstat(report); err == nil {
		return RunPaths{}, fmt.Errorf("run path collision")
	}
	return RunPaths{
		Scratch: scratch, Report: report, Tests: tests,
		ReviewerOutput: filepath.Join(scratch, "last-message.md"),
		ReportsRoot:    filepath.Join(local, "reports"),
	}, nil
}

func newRunID(e *Env) string {
	if e.NewRunID != nil {
		return e.NewRunID()
	}
	var raw [6]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return ""
	}
	return hex.EncodeToString(raw[:])
}

// AllocRun picks a fresh run id whose tmux session is free and whose paths are unused.
func AllocRun(e *Env, project, role, repo string) (string, string, RunPaths, error) {
	attempts := 0
	for {
		attempts++
		if attempts > 100 {
			return "", "", RunPaths{}, fmt.Errorf("run path collision")
		}
		runID := newRunID(e)
		if !core.RunIDRe.MatchString(runID) {
			return "", "", RunPaths{}, fmt.Errorf("run path collision")
		}
		session := SessionName(project, role, runID)
		probe := e.run([]string{"tmux", "has-session", "-t", session}, "")
		if probe.Code == 0 {
			continue
		}
		paths, err := SafeRunPaths(repo, runID)
		if err != nil {
			if strings.Contains(err.Error(), "collision") {
				continue
			}
			return "", "", RunPaths{}, err
		}
		return runID, session, paths, nil
	}
}

func readWorkflowContract(e *Env, filename string) ([]byte, error) {
	if e != nil && e.RepoRoot != "" {
		raw, err := os.ReadFile(filepath.Join(e.RepoRoot, "workflow", "contracts", filename))
		if err == nil {
			return raw, nil
		}
		if !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
	}
	return workflowcontracts.Files.ReadFile(filename)
}

// AssemblePrompt composes contract + status contract + injected identity block + handoff.
func AssemblePrompt(e *Env, role string, injected map[string]string, handoff string) (string, error) {
	contract, err := readWorkflowContract(e, role+"-contract.md")
	if err != nil {
		return "", err
	}
	status, err := readWorkflowContract(e, "status-report-contract.md")
	if err != nil {
		return "", err
	}
	block := ""
	for _, key := range []string{"run_id", "project", "role", "phase", "report", "tests", "scratch", "repo"} {
		block += key + ": " + injected[key] + "\n"
	}
	return string(contract) + "\n\n" + string(status) + "\n\n" + block + "\n" + handoff, nil
}

// readManifest decodes <run_dir>/manifest.json with strict no-follow semantics.
func readManifestNoFollow(path string) (map[string]any, error) {
	raw, ok := ReadCappedNoFollow(path, 1<<20)
	if !ok {
		return nil, fmt.Errorf("manifest unreadable")
	}
	var data map[string]any
	decoder := json.NewDecoder(strings.NewReader(string(raw)))
	decoder.UseNumber()
	if err := decoder.Decode(&data); err != nil {
		return nil, err
	}
	if data == nil {
		return nil, fmt.Errorf("manifest invalid")
	}
	return data, nil
}
