package host

import (
	"context"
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
