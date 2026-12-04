package flow

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

var revisionRe = regexp.MustCompile(`^[0-9a-f]{32}$`)

var effortRe = regexp.MustCompile(`^[A-Za-z0-9._-]{1,64}$`)

func managedHistoryLines(e *Env, payload map[string]any, runID string) string {
	if strValue(payload, "runtime") != "opencode-builder" {
		return ""
	}
	lines := []string{
		"preview model: " + strValue(payload, "model"),
		"preview effort: " + strValue(payload, "effort"),
	}
	repo := strValue(payload, "repo")
	if repo != "" {
		record := readManifestFieldSafe(e, repo, runID, "launch_selection")
		if valid := validLaunchSelection(record); valid != nil {
			effort := "n/a"
			if v, ok := valid["effort"]; ok && v != nil {
				if s, ok := v.(string); ok {
					effort = s
				}
			}
			lines = append(lines,
				"resolved selection model: "+strValue(valid, "model"),
				"resolved selection effort: "+effort,
			)
		}
	}
	return strings.Join(lines, "\n")
}

func validLaunchSelection(record any) map[string]any {
	m, ok := record.(map[string]any)
	if !ok || len(m) != 6 {
		return nil
	}
	for _, key := range []string{"profile_name", "settings_revision", "model", "runtime_model", "effort", "credential"} {
		if _, ok := m[key]; !ok {
			return nil
		}
	}
	if profile := strValue(m, "profile_name"); profile != "default" && profile != "fallback" {
		return nil
	}
	if !revisionRe.MatchString(strValue(m, "settings_revision")) {
		return nil
	}
	if strValue(m, "model") == "" || strValue(m, "runtime_model") == "" {
		return nil
	}
	if effort, ok := m["effort"]; ok && effort != nil {
		s, ok := effort.(string)
		if !ok || !effortRe.MatchString(s) {
			return nil
		}
	}
	credential, ok := m["credential"].(map[string]any)
	if !ok {
		return nil
	}
	kind := strValue(credential, "kind")
	if kind != "native" && kind != "env" {
		return nil
	}
	return m
}

func readManifestFieldSafe(e *Env, repo, runID, field string) any {
	runDir, ok := SafeRunSubpath(repo, "runs", runID, "")
	if !ok {
		return nil
	}
	manifestPath := filepath.Join(runDir, "manifest.json")
	if !Contained(manifestPath, runDir) {
		return nil
	}
	raw, ok := ReadCappedNoFollow(manifestPath, 1<<20)
	if !ok {
		return nil
	}
	var data map[string]any
	if err := json.Unmarshal(raw, &data); err != nil {
		return nil
	}
	return data[field]
}

var checkpointKeys = []string{
	"version", "run_id", "root_build_run_id", "repo", "worktree", "branch", "base",
	"outcome", "plan_revision", "work_state",
}

var checkpointStateKeys = []string{"head", "plan_sha256", "fingerprint"}

func checkpointHint(payload map[string]any, runID string) string {
	if strValue(payload, "runtime") != "opencode-builder" || !core.RunIDRe.MatchString(runID) {
		return ""
	}
	repo := strValue(payload, "repo")
	if repo == "" {
		return ""
	}
	path := filepath.Join(repo, ".local", "runs", runID, "resume-checkpoint.json")
	return "checkpoint: " + checkpointStatus(path)
}

func checkpointStatus(path string) string {
	info, err := os.Lstat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return "absent"
		}
		return "unreadable"
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return "unreadable"
	}
	raw, ok := ReadCappedNoFollow(path, 128*1024)
	if !ok {
		return "unreadable"
	}
	var data map[string]any
	if err := json.Unmarshal(raw, &data); err != nil {
		return "unreadable"
	}
	if !validCheckpoint(data) {
		return "unreadable"
	}
	return "present"
}

func validCheckpoint(data map[string]any) bool {
	if len(data) != len(checkpointKeys) {
		return false
	}
	for _, key := range checkpointKeys {
		if _, ok := data[key]; !ok {
			return false
		}
	}
	if v, ok := data["version"].(float64); !ok || v != 1 {
		return false
	}
	for _, key := range []string{"repo", "worktree", "branch"} {
		if _, ok := data[key].(string); !ok {
			return false
		}
	}
	if !core.RunIDRe.MatchString(strValue(data, "run_id")) || !core.RunIDRe.MatchString(strValue(data, "root_build_run_id")) {
		return false
	}
	if !isHexSHA(strValue(data, "base")) || !isSHA256(strValue(data, "plan_revision")) {
		return false
	}
	outcome := strValue(data, "outcome")
	if outcome != "success" && outcome != "failure" && outcome != "blocked" {
		return false
	}
	state, ok := data["work_state"].(map[string]any)
	if !ok || len(state) != len(checkpointStateKeys) {
		return false
	}
	for _, key := range checkpointStateKeys {
		if _, ok := state[key]; !ok {
			return false
		}
	}
	return isHexSHA(strValue(state, "head")) && isSHA256(strValue(state, "plan_sha256")) && isSHA256(strValue(state, "fingerprint"))
}

func isSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, r := range s {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return false
		}
	}
	return true
}

func chainBlock(e *Env, runID string) string {
	l, err := openRO(e.DBPath)
	if err != nil {
		return ""
	}
	defer func() { _ = l.Close() }()
	started, err := l.LoadStarted(runID)
	if err != nil || started == nil {
		return ""
	}
	if started.Role != "reviewer" || strValue(started.Payload, "kind") != "diff" {
		return ""
	}
	repo := strValue(started.Payload, "repo")
	if repo == "" {
		return "chain: broken at " + runID + " (no-repo)"
	}
	chain, kind, bad := l.ReviewChain(repo, runID)
	if kind != "" {
		if kind == "cycle" {
			return "chain: cycle at " + bad
		}
		return "chain: broken at " + bad + " (" + kind + ")"
	}
	lines := []string{"chain:"}
	for i, node := range chain {
		base := strValue(node, "base_sha")
		head := strValue(node, "head_sha")
		if base == "" || head == "" {
			return "chain: broken at " + strValue(node, "run_id") + " (missing-sha)"
		}
		verdict := strValue(node, "verdict")
		if verdict == "" {
			verdict = "running"
		}
		suffix := ""
		if i > 0 {
			suffix = " [since " + strValue(node, "since_review_run_id") + "]"
		}
		lines = append(lines, fmt.Sprintf("  %s %s..%s %s%s", strValue(node, "run_id"), firstN(base, 12), firstN(head, 12), verdict, suffix))
	}
	return strings.Join(lines, "\n")
}

func firstN(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n]
}

func reviewerFallback(caller, runtime string) string {
	opposite := map[string]string{"claude": "codex", "codex": "claude", "agy": "codex", "jaxos": "codex"}[caller]
	if opposite == "" || runtime == opposite {
		return ""
	}
	return opposite + " off"
}

func reviewerRuntimeLine(runtime, fallback string) string {
	if fallback == "" {
		return ""
	}
	return "reviewer_runtime: " + runtime + " (fallback: " + fallback + ")"
}

// RunResultCmd prints diagnostics/flags and returns the report path plus body.
