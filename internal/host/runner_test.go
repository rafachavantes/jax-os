package host

import (
	"context"
	"os/exec"
	"strings"
	"testing"
	"time"
)

func parseEnvOutput(t *testing.T, stdout string) map[string]string {
	t.Helper()
	out := make(map[string]string)
	for _, line := range strings.Split(stdout, "\n") {
		if line == "" {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		out[k] = v
	}
	return out
}

func TestExecRunnerStripEnvPrefixesAndCustomEnv(t *testing.T) {
	t.Setenv("GIT_DIR", "/tmp/should-be-stripped")
	t.Setenv("GIT_OBJECT_DIRECTORY", "/tmp/should-be-stripped-obj")
	t.Setenv("JAXOS_KEEP_VAR", "keep-value")

	runner := ExecRunner{}
	res, err := runner.Run(context.Background(), Command{
		Name:             "env",
		Timeout:          5 * time.Second,
		MaxBytes:         64 << 10,
		LocaleC:          true,
		StripEnvPrefixes: []string{"GIT_"},
		Env:              []string{"GIT_OPTIONAL_LOCKS=0", "JAXOS_CUSTOM=added"},
	})
	if err != nil {
		t.Fatalf("Run failed: %v (stderr=%q)", err, res.Stderr)
	}
	got := parseEnvOutput(t, res.Stdout)
	if _, found := got["GIT_DIR"]; found {
		t.Fatalf("GIT_DIR was not stripped")
	}
	if _, found := got["GIT_OBJECT_DIRECTORY"]; found {
		t.Fatalf("GIT_OBJECT_DIRECTORY was not stripped")
	}
	if got["JAXOS_KEEP_VAR"] != "keep-value" {
		t.Fatalf("JAXOS_KEEP_VAR = %q, want %q", got["JAXOS_KEEP_VAR"], "keep-value")
	}
	if got["GIT_OPTIONAL_LOCKS"] != "0" {
		t.Fatalf("GIT_OPTIONAL_LOCKS = %q, want %q", got["GIT_OPTIONAL_LOCKS"], "0")
	}
	if got["JAXOS_CUSTOM"] != "added" {
		t.Fatalf("JAXOS_CUSTOM = %q, want %q", got["JAXOS_CUSTOM"], "added")
	}
	if got["LC_ALL"] != "C" || got["LANG"] != "C" {
		t.Fatalf("LC_ALL=%q LANG=%q, want C/C", got["LC_ALL"], got["LANG"])
	}
}

func TestExecRunnerDefaultEnvAndLocaleCOnly(t *testing.T) {
	t.Setenv("JAXOS_INHERIT_ONLY", "present")

	runner := ExecRunner{}
	res, err := runner.Run(context.Background(), Command{
		Name:     "env",
		Timeout:  5 * time.Second,
		MaxBytes: 64 << 10,
	})
	if err != nil {
		t.Fatalf("default Run failed: %v", err)
	}
	if got := parseEnvOutput(t, res.Stdout); got["JAXOS_INHERIT_ONLY"] != "present" {
		t.Fatalf("JAXOS_INHERIT_ONLY = %q, want present", got["JAXOS_INHERIT_ONLY"])
	}

	resC, err := runner.Run(context.Background(), Command{
		Name:     "env",
		Timeout:  5 * time.Second,
		MaxBytes: 64 << 10,
		LocaleC:  true,
	})
	if err != nil {
		t.Fatalf("LocaleC Run failed: %v", err)
	}
	gotC := parseEnvOutput(t, resC.Stdout)
	if gotC["LC_ALL"] != "C" || gotC["LANG"] != "C" {
		t.Fatalf("LocaleC only: LC_ALL=%q LANG=%q, want C/C", gotC["LC_ALL"], gotC["LANG"])
	}
	if gotC["JAXOS_INHERIT_ONLY"] != "present" {
		t.Fatalf("LocaleC only dropped inherited var: %q", gotC["JAXOS_INHERIT_ONLY"])
	}
}

func TestExecRunnerReplaceEnvExcludesParentVars(t *testing.T) {
	envBin, err := exec.LookPath("env")
	if err != nil {
		t.Fatalf("LookPath(env): %v", err)
	}
	for _, kv := range [][2]string{
		{"HTTP_PROXY", "http://198.51.100.1:8080"},
		{"HTTPS_PROXY", "http://198.51.100.1:8080"},
		{"ALL_PROXY", "socks5://198.51.100.1:1080"},
		{"NO_PROXY", "example.com"},
		{"http_proxy", "http://198.51.100.1:8080"},
		{"https_proxy", "http://198.51.100.1:8080"},
		{"all_proxy", "socks5://198.51.100.1:1080"},
		{"no_proxy", "example.com"},
		{"ANTIGRAVITY_CSRF_TOKEN", "leaked-parent-token"},
		{"ANTIGRAVITY_LS_ADDRESS", "127.0.0.1:9999"},
		{"ANTIGRAVITY_AGENT", "1"},
		{"JAXOS_PARENT_ONLY", "must-not-leak"},
	} {
		t.Setenv(kv[0], kv[1])
	}

	runner := ExecRunner{}

	t.Run("explicit minimal env", func(t *testing.T) {
		res, err := runner.Run(context.Background(), Command{
			Name:       envBin,
			Timeout:    5 * time.Second,
			MaxBytes:   64 << 10,
			ReplaceEnv: true,
			Env:        []string{"ONLY_THIS=1", "HOME=/tmp/h"},
		})
		if err != nil {
			t.Fatalf("Run failed: %v (stderr=%q)", err, res.Stderr)
		}
		got := parseEnvOutput(t, res.Stdout)
		if got["ONLY_THIS"] != "1" || got["HOME"] != "/tmp/h" {
			t.Fatalf("unexpected explicit env: %v", got)
		}
		for _, forbidden := range []string{
			"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
			"http_proxy", "https_proxy", "all_proxy", "no_proxy",
			"ANTIGRAVITY_CSRF_TOKEN", "ANTIGRAVITY_LS_ADDRESS", "ANTIGRAVITY_AGENT",
			"JAXOS_PARENT_ONLY", "LC_ALL", "LANG",
		} {
			if _, found := got[forbidden]; found {
				t.Fatalf("forbidden parent var %s leaked into child env: %v", forbidden, got)
			}
		}
	})

	t.Run("nil Env and LocaleC false yields zero parent vars", func(t *testing.T) {
		res, err := runner.Run(context.Background(), Command{
			Name:       envBin,
			Timeout:    5 * time.Second,
			MaxBytes:   64 << 10,
			ReplaceEnv: true,
			LocaleC:    false,
			Env:        nil,
		})
		if err != nil {
			t.Fatalf("Run failed: %v (stderr=%q)", err, res.Stderr)
		}
		got := parseEnvOutput(t, res.Stdout)
		if len(got) != 0 {
			t.Fatalf("expected empty child env when ReplaceEnv=true and Env=nil, got %v", got)
		}
	})

	t.Run("LocaleC true adds only LC_ALL and LANG", func(t *testing.T) {
		res, err := runner.Run(context.Background(), Command{
			Name:       envBin,
			Timeout:    5 * time.Second,
			MaxBytes:   64 << 10,
			ReplaceEnv: true,
			LocaleC:    true,
			Env:        nil,
		})
		if err != nil {
			t.Fatalf("Run failed: %v (stderr=%q)", err, res.Stderr)
		}
		got := parseEnvOutput(t, res.Stdout)
		if len(got) != 2 || got["LC_ALL"] != "C" || got["LANG"] != "C" {
			t.Fatalf("got = %v, want only LC_ALL=C and LANG=C", got)
		}
	})
}
