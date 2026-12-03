package files

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func mustMkdir(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(path, 0o755); err != nil {
		t.Fatal(err)
	}
}

func mustWrite(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestIsValidRoot(t *testing.T) {
	for _, valid := range []string{"repos", "vault"} {
		if !IsValidRoot(valid) {
			t.Fatalf("IsValidRoot(%q) = false", valid)
		}
	}
	for _, invalid := range []string{"", "Repos", "other", "repos/vault"} {
		if IsValidRoot(invalid) {
			t.Fatalf("IsValidRoot(%q) = true", invalid)
		}
	}
}

func TestGateVault(t *testing.T) {
	if !GateVaultRoot(RootVault, false) || GateVaultRoot(RootVault, true) || GateVaultRoot(RootRepos, false) {
		t.Fatal("GateVaultRoot mismatch")
	}
	if scope, ok := GateVaultScope(Scope{Kind: ScopeVault}, false); ok || scope.Kind != ScopeVault {
		t.Fatalf("vault scope should be refused: %+v %v", scope, ok)
	}
	if scope, ok := GateVaultScope(Scope{Kind: ScopeAll}, false); !ok || scope.Kind != ScopeReposOnly {
		t.Fatalf("all should narrow: %+v %v", scope, ok)
	}
	if scope, ok := GateVaultScope(Scope{Kind: ScopeRepo, Name: "x"}, false); !ok || scope.Kind != ScopeRepo {
		t.Fatalf("repo scope should survive: %+v %v", scope, ok)
	}
	if scope, ok := GateVaultScope(Scope{Kind: ScopeVault}, true); !ok || scope.Kind != ScopeVault {
		t.Fatalf("usable vault should survive: %+v %v", scope, ok)
	}
}

func TestValidRelBoundaries(t *testing.T) {
	if !ValidRel(strings.Repeat("a", 4096), false) {
		t.Fatal("4096 bytes should be valid")
	}
	if ValidRel(strings.Repeat("a", 4097), false) {
		t.Fatal("4097 bytes should be invalid")
	}
	if ValidRel("", false) {
		t.Fatal("empty rel should be invalid")
	}
	if !ValidRel("", true) {
		t.Fatal("empty rel should be valid when allowed")
	}
	if ValidRel("a\x00b", true) {
		t.Fatal("NUL should be invalid")
	}
	if !ValidRel(strings.Repeat("é", 2048), false) {
		t.Fatal("2048 two-byte runes = 4096 bytes should be valid")
	}
	if ValidRel(strings.Repeat("é", 2049), false) {
		t.Fatal("4098 bytes should be invalid")
	}
}

func TestValidBasename(t *testing.T) {
	if !ValidBasename(strings.Repeat("a", 255)) {
		t.Fatal("255 bytes should be valid")
	}
	if ValidBasename(strings.Repeat("a", 256)) {
		t.Fatal("256 bytes should be invalid")
	}
	for _, invalid := range []string{"", "a/b", "..", "a..b", "a\x00b"} {
		if ValidBasename(invalid) {
			t.Fatalf("ValidBasename(%q) = true", invalid)
		}
	}
	if !ValidBasename("indice.ts") {
		t.Fatal("plain basename should be valid")
	}
}

func TestStrictRel(t *testing.T) {
	if !StrictRel("", true) || StrictRel("", false) {
		t.Fatal("empty rel allowEmpty mismatch")
	}
	if !StrictRel("a/b/c.txt", false) {
		t.Fatal("plain rel should be strict")
	}
	for _, invalid := range []string{".", "..", "a/../b", "a/./b", "a//b", "/a", "a\\b", "a\x00b"} {
		if StrictRel(invalid, false) {
			t.Fatalf("StrictRel(%q) = true", invalid)
		}
	}
}

func TestParseScope(t *testing.T) {
	root := t.TempDir()
	repos := filepath.Join(root, "repos")
	mustMkdir(t, filepath.Join(repos, "proj"))
	mustMkdir(t, filepath.Join(repos, ".git"))
	mustWrite(t, filepath.Join(repos, "file.txt"), "x")
	if err := os.Symlink(filepath.Join(repos, "proj"), filepath.Join(repos, "alias")); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		raw    string
		kind   ScopeKind
		name   string
		accept bool
	}{
		{"", ScopeAll, "", true},
		{"all", ScopeAll, "", true},
		{"vault", ScopeVault, "", true},
		{"repo:proj", ScopeRepo, "proj", true},
		{"repo:.git", "", "", false},
		{"repo:alias", "", "", false},
		{"repo:file.txt", "", "", false},
		{"repo:missing", "", "", false},
		{"repo:", "", "", false},
		{"repo:a/b", "", "", false},
		{"repo:..", "", "", false},
		{"other", "", "", false},
	}
	for _, tc := range cases {
		scope, ok := ParseScope(tc.raw, repos)
		if ok != tc.accept || (ok && (scope.Kind != tc.kind || scope.Name != tc.name)) {
			t.Fatalf("ParseScope(%q) = %+v, %v", tc.raw, scope, ok)
		}
	}
	if _, ok := ParseScope("repo:proj", filepath.Join(root, "missing")); ok {
		t.Fatal("missing repos dir should not validate")
	}
}

func TestResolveWithinContainedNormalization(t *testing.T) {
	base := t.TempDir()
	mustMkdir(t, filepath.Join(base, "project", "sub"))
	readme := filepath.Join(base, "project", "README.md")
	mustWrite(t, readme, "hello")

	got, err := ResolveWithin(base, "project/sub/../README.md")
	if err != nil {
		t.Fatalf("contained normalization failed: %v", err)
	}
	canon, err := filepath.EvalSymlinks(readme)
	if err != nil {
		t.Fatal(err)
	}
	if got != canon {
		t.Fatalf("ResolveWithin = %q, want %q", got, canon)
	}
	if StrictRel("project/sub/../README.md", false) {
		t.Fatal("contained normalization must still fail StrictRel")
	}
}

func TestResolveWithinRejectsEscape(t *testing.T) {
	root := t.TempDir()
	base := filepath.Join(root, "repos")
	evil := filepath.Join(root, "repos-evil")
	mustMkdir(t, base)
	mustMkdir(t, evil)
	mustWrite(t, filepath.Join(evil, "escape.txt"), "x")
	if err := os.Symlink(evil, filepath.Join(base, "alias")); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveWithin(base, "alias/escape.txt"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("symlink escape err = %v", err)
	}
	if _, err := ResolveWithin(base, "../repos-evil/escape.txt"); !errors.Is(err, ErrOutsideAllowlist) {
		t.Fatalf("relative escape err = %v", err)
	}
	if _, err := ResolveWithin(base, ""); err != nil {
		t.Fatalf("root should resolve: %v", err)
	}
}

func TestRelativeWithin(t *testing.T) {
	root := t.TempDir()
	base := filepath.Join(root, "repos")
	mustMkdir(t, filepath.Join(base, "project"))
	mustWrite(t, filepath.Join(base, "project", "a.txt"), "x")
	evil := filepath.Join(root, "repos-evil")
	mustMkdir(t, evil)

	canonBase, err := filepath.EvalSymlinks(base)
	if err != nil {
		t.Fatal(err)
	}
	if rel, ok := RelativeWithin(base, canonBase); !ok || rel != "" {
		t.Fatalf("equal = %q, %v", rel, ok)
	}
	canonFile, err := filepath.EvalSymlinks(filepath.Join(base, "project", "a.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if rel, ok := RelativeWithin(base, canonFile); !ok || rel != filepath.Join("project", "a.txt") {
		t.Fatalf("inside = %q, %v", rel, ok)
	}
	if _, ok := RelativeWithin(base, filepath.Join(evil, "x")); ok {
		t.Fatal("sibling prefix must not be inside")
	}
	if _, ok := RelativeWithin(base, filepath.Join(base, "missing")); ok {
		t.Fatal("missing path must not resolve")
	}
}

func TestSensitiveBasenameRe(t *testing.T) {
	for _, name := range []string{".env", ".env.local", "foo.pem", "id_rsa", "id_rsa.pub", "id_ed25519", "credentials.json", "secrets", "x.KEY", "store.p12"} {
		if !SensitiveBasenameRe.MatchString(name) {
			t.Fatalf("%q should be sensitive", name)
		}
	}
	for _, name := range []string{"env.txt", "foo.pem.backup", "notes.md"} {
		if SensitiveBasenameRe.MatchString(name) {
			t.Fatalf("%q should not be sensitive", name)
		}
	}
}

func TestIsExcludedRel(t *testing.T) {
	for _, rel := range []string{"node_modules/x", "a/.git/config", "project/.env", "project/build/x", ".jax-trash/t/x"} {
		if !IsExcludedRel(rel) {
			t.Fatalf("%q should be excluded", rel)
		}
	}
	for _, rel := range []string{"project/src/main.ts", "builds/x", "envy.txt"} {
		if IsExcludedRel(rel) {
			t.Fatalf("%q should not be excluded", rel)
		}
	}
	if !HasExcludedOrSensitiveSegment("project/secrets") {
		t.Fatal("alias check must match")
	}
}
