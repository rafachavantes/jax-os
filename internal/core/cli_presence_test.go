package core

import (
	"os"
	"path/filepath"
	"testing"
)

func TestIsCliPresent(t *testing.T) {
	home := t.TempDir()
	bin := filepath.Join(home, "bin")
	if err := os.MkdirAll(bin, 0o755); err != nil {
		t.Fatal(err)
	}
	claude := filepath.Join(bin, "claude")
	if err := os.WriteFile(claude, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if !IsCliPresent("claude", bin, home) {
		t.Fatal("executable regular file must be present")
	}

	execDir := filepath.Join(home, "execdir")
	if err := os.MkdirAll(filepath.Join(execDir, "claude"), 0o755); err != nil {
		t.Fatal(err)
	}
	if IsCliPresent("claude", execDir, home) {
		t.Fatal("executable directory must not count")
	}

	noExec := filepath.Join(home, "noexec")
	if err := os.MkdirAll(noExec, 0o755); err != nil {
		t.Fatal(err)
	}
	bad := filepath.Join(noExec, "claude")
	if err := os.WriteFile(bad, []byte("x"), 0o641); err != nil {
		t.Fatal(err)
	}
	if IsCliPresent("claude", noExec, home) {
		t.Fatal("0641 file must not count as executable")
	}

	opencode := filepath.Join(home, ".opencode", "bin", "opencode")
	if err := os.MkdirAll(filepath.Dir(opencode), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(opencode, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	if !IsCliPresent("opencode", "", home) {
		t.Fatal("opencode fallback must resolve")
	}

	agy := filepath.Join(home, ".local", "bin", "agy")
	if err := os.MkdirAll(filepath.Dir(agy), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(agy, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	if !IsCliPresent("agy", "", home) {
		t.Fatal("agy fallback must resolve")
	}
}
