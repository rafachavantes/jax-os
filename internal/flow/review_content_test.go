package flow

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func newReviewRepo(t *testing.T) (*Env, string) {
	t.Helper()
	e, _, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "review")
	if err := os.MkdirAll(repo, 0o755); err != nil {
		t.Fatal(err)
	}
	gitCmd(t, repo, "init", "-b", "main")
	return e, repo
}

func commitReviewFiles(t *testing.T, repo, message string, files map[string]string) string {
	t.Helper()
	for name, content := range files {
		path := filepath.Join(repo, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	gitCmd(t, repo, "add", "-A")
	gitCmd(t, repo, "commit", "-m", message)
	return gitCmd(t, repo, "rev-parse", "HEAD")
}

func assertDiffRefusal(t *testing.T, e *Env, repo, base, head, wantCode, forbidden string) {
	t.Helper()
	err := checkDiffSecrets(e, repo, base, head)
	refusal, ok := asRefusal(err)
	if !ok {
		t.Fatalf("err = %v, want refusal %q", err, wantCode)
	}
	if refusal.Code != wantCode {
		t.Fatalf("code = %q, want %q (hint %q)", refusal.Code, wantCode, refusal.Hint)
	}
	if refusal.Hint == "" {
		t.Fatal("refusal hint is empty")
	}
	if forbidden != "" && (strings.Contains(refusal.Code, forbidden) || strings.Contains(refusal.Hint, forbidden)) {
		t.Fatalf("diagnostics leaked %q: code=%q hint=%q", forbidden, refusal.Code, refusal.Hint)
	}
}

func commitReviewCase(t *testing.T, e *Env, repo, path, content string) error {
	t.Helper()
	base := gitCmd(t, repo, "rev-parse", "HEAD")
	head := commitReviewFiles(t, repo, "case", map[string]string{path: content})
	err := checkDiffSecrets(e, repo, base, head)
	if err != nil {
		gitCmd(t, repo, "reset", "--hard", base)
	}
	return err
}

func TestCheckDiffSecretsEmptyDiff(t *testing.T) {
	e, repo := newReviewRepo(t)
	head := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
	if err := checkDiffSecrets(e, repo, head, head); err != nil {
		t.Fatalf("empty diff refused: %v", err)
	}
}

func TestCheckDiffSecretsAllowsReportedCredentialSource(t *testing.T) {
	e, repo := newReviewRepo(t)
	source := "def clean(page):\n    return page.without_password()\n"
	testSource := "from tools.portal_daemon.credentials import clean\n\ndef test_clean(page):\n    assert clean(page) is page\n"
	base := commitReviewFiles(t, repo, "reported fixtures", map[string]string{
		"README.md":                               "base\n",
		"tools/portal_daemon/credentials.py":      source,
		"tests/test_portal_daemon_credentials.py": testSource,
	})
	if err := os.MkdirAll(filepath.Join(repo, "ao_cli", "portal_daemon"), 0o755); err != nil {
		t.Fatal(err)
	}
	gitCmd(t, repo, "mv", "tools/portal_daemon/credentials.py", "ao_cli/portal_daemon/credentials.py")
	head := commitReviewFiles(t, repo, "move and change test", map[string]string{
		"tests/test_portal_daemon_credentials.py": testSource + "\n# touched\n",
	})
	blobOID := gitCmd(t, repo, "rev-parse", base+":tools/portal_daemon/credentials.py")

	var sizes, blobs int
	orig := e.Run
	e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) == 4 && argv[0] == "git" && argv[1] == "cat-file" && argv[3] == blobOID {
			switch argv[2] {
			case "-s":
				sizes++
			case "blob":
				blobs++
			}
		}
		return orig(argv, cwd)
	}
	if err := checkDiffSecrets(e, repo, base, head); err != nil {
		t.Fatalf("reported credential-named source refused: %v", err)
	}
	if sizes != 1 || blobs != 1 {
		t.Fatalf("byte-identical move inspected %d size / %d body time(s), want 1/1", sizes, blobs)
	}
}

func TestCheckDiffSecretsSourceSuffixes(t *testing.T) {
	e, repo := newReviewRepo(t)
	base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
	files := map[string]string{}
	for _, suffix := range reviewSourceSuffixes {
		files["src/credentials"+suffix] = "clean source\n"
	}
	files["src/Credentials.PY"] = "clean source\n"
	head := commitReviewFiles(t, repo, "sources", files)
	if err := checkDiffSecrets(e, repo, base, head); err != nil {
		t.Fatalf("harmless source suffix refused: %v", err)
	}
}

func TestCheckDiffSecretsBlocksCredentialStores(t *testing.T) {
	e, repo := newReviewRepo(t)
	base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
	for _, name := range []string{
		"credentials.json", "credentials.yaml", "credentials.yml", "credentials.toml",
		"credentials.ini", "credentials.cfg", "credentials.properties", "credentials.xyz",
	} {
		t.Run(name, func(t *testing.T) {
			head := commitReviewFiles(t, repo, "store", map[string]string{name: "clean\n"})
			assertDiffRefusal(t, e, repo, base, head, "secret-detected", "")
			gitCmd(t, repo, "reset", "--hard", base)
		})
	}
}

func TestCheckDiffSecretsHardFilenameBlocks(t *testing.T) {
	e, repo := newReviewRepo(t)
	base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
	for _, name := range []string{
		".env", ".env.local", "credentials.pem", "site.key",
		"id_rsa", "id_rsa.pub", "id_ed25519", "id_ed25519.pub",
	} {
		t.Run(name, func(t *testing.T) {
			head := commitReviewFiles(t, repo, "hard", map[string]string{name: "clean\n"})
			assertDiffRefusal(t, e, repo, base, head, "secret-detected", "")
			gitCmd(t, repo, "reset", "--hard", base)
		})
	}
}

func TestCheckDiffSecretsPublicEnvTemplates(t *testing.T) {
	e, repo := newReviewRepo(t)
	base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
	head := commitReviewFiles(t, repo, "templates", map[string]string{
		".env.example":  "TOKEN=\n",
		".env.sample":   "TOKEN=\n",
		".env.template": "TOKEN=\n",
	})
	if err := checkDiffSecrets(e, repo, base, head); err != nil {
		t.Fatalf("public env templates refused: %v", err)
	}
}

func TestCheckDiffSecretsBaseSideBlocks(t *testing.T) {
	t.Run("deleted env file", func(t *testing.T) {
		e, repo := newReviewRepo(t)
		base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n", ".env": "X=1\n"})
		gitCmd(t, repo, "rm", "-q", ".env")
		gitCmd(t, repo, "commit", "-m", "drop env")
		head := gitCmd(t, repo, "rev-parse", "HEAD")
		assertDiffRefusal(t, e, repo, base, head, "secret-detected", ".env")
	})
	t.Run("renamed env file", func(t *testing.T) {
		e, repo := newReviewRepo(t)
		base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n", ".env": "X=1\n"})
		gitCmd(t, repo, "mv", ".env", "config.py")
		gitCmd(t, repo, "commit", "-m", "rename env")
		head := gitCmd(t, repo, "rev-parse", "HEAD")
		assertDiffRefusal(t, e, repo, base, head, "secret-detected", ".env")
	})
	t.Run("deleted source with material", func(t *testing.T) {
		e, repo := newReviewRepo(t)
		base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n", "tools/credentials.py": "password = \"x\"\n"})
		gitCmd(t, repo, "rm", "-q", "tools/credentials.py")
		gitCmd(t, repo, "commit", "-m", "drop source")
		head := gitCmd(t, repo, "rev-parse", "HEAD")
		assertDiffRefusal(t, e, repo, base, head, "secret-detected", "tools/credentials.py")
	})
	t.Run("unchanged move with material", func(t *testing.T) {
		e, repo := newReviewRepo(t)
		base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n", "tools/credentials.py": "access_token = \"x\"\n"})
		if err := os.MkdirAll(filepath.Join(repo, "ao_cli"), 0o755); err != nil {
			t.Fatal(err)
		}
		gitCmd(t, repo, "mv", "tools/credentials.py", "ao_cli/credentials.py")
		gitCmd(t, repo, "commit", "-m", "move source")
		head := gitCmd(t, repo, "rev-parse", "HEAD")
		assertDiffRefusal(t, e, repo, base, head, "secret-detected", "ao_cli/credentials.py")
	})
}

func TestCheckDiffSecretsRecognizedMaterial(t *testing.T) {
	cases := []struct {
		name    string
		content string
		secret  string // must never appear in the refusal code or hint
	}{
		{"raw provider key", "value = \"" + "sk-" + "abcdefghijklmnopqrst" + "\"\n", "abcdefghijklmnopqrst"},
		{"jwt", "value = \"eyJ0123456789.eyJ0123456789.sig0123456789\"\n", "sig0123456789"},
		{"authenticated url", "value = \"https://user:pass@example.com/path\"\n", "user:pass"},
		{"provider token", "value = \"ghp_" + "abcdefghijklmnopqrst\"\n", "abcdefghijklmnopqrst"},
		{"private key block", "-----BEGIN RSA PRIVATE KEY-----\nsynthetic-key-body-0451\n-----END RSA PRIVATE KEY-----\n", "synthetic-key-body-0451"},
		{"assignment", "password = \"synthetic-credential-0451\"\n", "synthetic-credential-0451"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, repo := newReviewRepo(t)
			base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
			head := commitReviewFiles(t, repo, "material", map[string]string{"src/credentials.py": tc.content})
			assertDiffRefusal(t, e, repo, base, head, "secret-detected", tc.secret)
		})
	}
}

func TestCheckDiffSecretsLexicalForms(t *testing.T) {
	positives := []struct {
		name    string
		content string
	}{
		{"apiKey", `apiKey = "x"`},
		{"keyword argument", `use(token = "x")`},
		{"default parameter", `def f(token = "x")`},
		{"db_password", `db_password = "x"`},
		{"access_token walrus", `access_token := "x"`},
		{"client_secret colon", `client_secret: "x"`},
		{"single quotes", `password = 'x'`},
		{"triple double", `password = """x"""`},
		{"triple single", `password = '''x'''`},
		{"raw prefix", `password = r"x"`},
		{"u prefix", `password = u"x"`},
		{"b prefix", `password = b"x"`},
		{"f prefix", `password = f"x"`},
		{"br prefix", `password = br"x"`},
		{"rb prefix", `password = rb"x"`},
		{"fr prefix", `password = fr"x"`},
		{"rf prefix", `password = rf"x"`},
		{"placeholder", `password = "changeme"`},
		{"interpolation", `password = f"{x}"`},
		{"typed assignment", `api_token: str = 'x'`},
		{"mapping key", `{"token": "x"}`},
		{"subscript assignment", `d['token'] = 'x'`},
		{"destructured default", `function connect({ key: token = "x" }) {}`},
		// Deliberate: a literal in a credential-typed slot is refused like a
		// placeholder is. Telling it from a destructuring rename needs a parser.
		{"credential-typed literal", `label: AccessToken = "anonymous"`},
	}
	for _, tc := range positives {
		t.Run(tc.name, func(t *testing.T) {
			e, repo := newReviewRepo(t)
			commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
			if err := commitReviewCase(t, e, repo, "src/credentials.py", tc.content+"\n"); err == nil {
				t.Fatalf("lexical form %q was allowed", tc.name)
			} else if refusal, ok := asRefusal(err); !ok || refusal.Code != "secret-detected" {
				t.Fatalf("lexical form %q = %v", tc.name, err)
			}
		})
	}
	negatives := []struct {
		name    string
		content string
	}{
		{"empty literal", `password = ""`},
		{"empty triple then docstring", "password = \"\"\"\"\"\"\n\ndef f():\n    \"\"\"doc\"\"\"\n"},
		{"empty triple single then docstring", "password = ''''''\n\ndef f():\n    '''doc'''\n"},
		{"call", `token = read_token()`},
		{"reference", `token = other`},
		{"pure type annotation", `token: str`},
		{"token_count", `token_count = "x"`},
		{"unrelated assignment", `name = "x"`},
	}
	for _, tc := range negatives {
		t.Run(tc.name, func(t *testing.T) {
			e, repo := newReviewRepo(t)
			commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
			if err := commitReviewCase(t, e, repo, "src/credentials.py", tc.content+"\n"); err != nil {
				t.Fatalf("harmless form %q refused: %v", tc.name, err)
			}
		})
	}
}

func TestCheckDiffSecretsUnrelatedFileOutsidePolicy(t *testing.T) {
	e, repo := newReviewRepo(t)
	base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
	head := commitReviewFiles(t, repo, "unrelated", map[string]string{"notes/data.json": "password = \"x\"\n"})
	if err := checkDiffSecrets(e, repo, base, head); err != nil {
		t.Fatalf("unrelated file refused: %v", err)
	}
}

func TestCheckDiffSecretsTruncatedPrivateKey(t *testing.T) {
	e, repo := newReviewRepo(t)
	base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
	head := commitReviewFiles(t, repo, "truncated", map[string]string{
		"src/credentials.py": "# -----BEGIN RSA PRIVATE KEY-----\n",
	})
	if err := checkDiffSecrets(e, repo, base, head); err != nil {
		t.Fatalf("truncated private-key marker refused: %v", err)
	}
	head2 := commitReviewFiles(t, repo, "key file", map[string]string{
		"src/site.pem": "-----BEGIN RSA PRIVATE KEY-----\n",
	})
	assertDiffRefusal(t, e, repo, head, head2, "secret-detected", "")
}

func TestCheckDiffSecretsRejectsNonRegularModes(t *testing.T) {
	t.Run("symlink", func(t *testing.T) {
		e, repo := newReviewRepo(t)
		base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
		if err := os.Symlink("README.md", filepath.Join(repo, "credentials.py")); err != nil {
			t.Fatal(err)
		}
		gitCmd(t, repo, "add", "credentials.py")
		gitCmd(t, repo, "commit", "-m", "symlink")
		head := gitCmd(t, repo, "rev-parse", "HEAD")
		var catFiles int
		orig := e.Run
		e.Run = func(argv []string, cwd string) RunResult {
			if len(argv) > 1 && argv[0] == "git" && argv[1] == "cat-file" {
				catFiles++
			}
			return orig(argv, cwd)
		}
		assertDiffRefusal(t, e, repo, base, head, "secret-detected", "")
		if catFiles != 0 {
			t.Fatalf("symlink inspection read %d blob command(s), want 0", catFiles)
		}
	})
	t.Run("submodule", func(t *testing.T) {
		e, repo := newReviewRepo(t)
		base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
		if err := os.MkdirAll(filepath.Join(repo, "src"), 0o755); err != nil {
			t.Fatal(err)
		}
		gitCmd(t, repo, "update-index", "--add", "--cacheinfo", "160000,"+base+",src/credentials.py")
		gitCmd(t, repo, "commit", "-m", "gitlink")
		head := gitCmd(t, repo, "rev-parse", "HEAD")
		assertDiffRefusal(t, e, repo, base, head, "secret-detected", "")
	})
}

func TestCheckDiffSecretsUnusualPaths(t *testing.T) {
	e, repo := newReviewRepo(t)
	base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
	odd := "src/credentials\nCANARY_PATH\t'q'.py"
	head := commitReviewFiles(t, repo, "odd but clean", map[string]string{odd: "clean source\n"})
	if err := checkDiffSecrets(e, repo, base, head); err != nil {
		t.Fatalf("unusual harmless path refused: %v", err)
	}
	head2 := commitReviewFiles(t, repo, "odd with material", map[string]string{odd: "password = \"x\"\n"})
	assertDiffRefusal(t, e, repo, head, head2, "secret-detected", "CANARY_PATH")
}

func TestCheckDiffSecretsSizeAndEncoding(t *testing.T) {
	cap := maxReviewSourceBytes
	cases := []struct {
		name    string
		content []byte
		want    string
	}{
		{"exactly cap", []byte(strings.Repeat("x", cap)), ""},
		{"over cap", []byte(strings.Repeat("x", cap+1)), "secret-check-unavailable"},
		{"invalid utf8", []byte{0x41, 0xff, 0xfe}, "secret-check-unavailable"},
		{"nul byte", []byte("clean\x00source"), "secret-check-unavailable"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, repo := newReviewRepo(t)
			base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
			path := filepath.Join(repo, "src", "credentials.py")
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, tc.content, 0o644); err != nil {
				t.Fatal(err)
			}
			gitCmd(t, repo, "add", "-A")
			gitCmd(t, repo, "commit", "-m", "content")
			head := gitCmd(t, repo, "rev-parse", "HEAD")
			err := checkDiffSecrets(e, repo, base, head)
			if tc.want == "" {
				if err != nil {
					t.Fatalf("boundary content refused: %v", err)
				}
				return
			}
			assertDiffRefusal(t, e, repo, base, head, tc.want, "")
		})
	}
}

func TestCheckDiffSecretsInspectionFailures(t *testing.T) {
	cases := []struct {
		name string
		hook func(argv []string) (RunResult, bool)
	}{
		{"size command fails", func(argv []string) (RunResult, bool) {
			if argv[1] == "cat-file" && argv[2] == "-s" {
				return RunResult{Code: 128, Stderr: "CANARY_GIT_FAILURE"}, true
			}
			return RunResult{}, false
		}},
		{"size not numeric", func(argv []string) (RunResult, bool) {
			if argv[1] == "cat-file" && argv[2] == "-s" {
				return RunResult{Stdout: "abc\n"}, true
			}
			return RunResult{}, false
		}},
		{"size negative", func(argv []string) (RunResult, bool) {
			if argv[1] == "cat-file" && argv[2] == "-s" {
				return RunResult{Stdout: "-1\n"}, true
			}
			return RunResult{}, false
		}},
		{"blob command fails", func(argv []string) (RunResult, bool) {
			if argv[1] == "cat-file" && argv[2] == "blob" {
				return RunResult{Code: 128, Stderr: "CANARY_BLOB"}, true
			}
			return RunResult{}, false
		}},
		{"length mismatch", func(argv []string) (RunResult, bool) {
			if argv[1] == "cat-file" && argv[2] == "-s" {
				return RunResult{Stdout: "4\n"}, true
			}
			if argv[1] == "cat-file" && argv[2] == "blob" {
				return RunResult{Stdout: "ab"}, true
			}
			return RunResult{}, false
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, repo := newReviewRepo(t)
			base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
			head := commitReviewFiles(t, repo, "source", map[string]string{"src/credentials.py": "clean source\n"})
			orig := e.Run
			e.Run = func(argv []string, cwd string) RunResult {
				if result, handled := tc.hook(argv); handled {
					return result
				}
				return orig(argv, cwd)
			}
			assertDiffRefusal(t, e, repo, base, head, "secret-check-unavailable", "CANARY")
		})
	}
}

func TestCheckDiffSecretsDiffInventoryFailures(t *testing.T) {
	oid := strings.Repeat("a", 40)
	cases := []struct {
		name string
		hook func(argv []string) (RunResult, bool)
	}{
		{"git failure", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Code: 128, Stderr: "CANARY_GIT_FAILURE"}, true
			}
			return RunResult{}, false
		}},
		{"missing trailing nul", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":100644 100644 " + oid + " " + oid + " M\x00credentials.py"}, true
			}
			return RunResult{}, false
		}},
		{"odd field count", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":100644 100644 " + oid + " " + oid + " M\x00"}, true
			}
			return RunResult{}, false
		}},
		{"empty path", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":100644 100644 " + oid + " " + oid + " M\x00\x00"}, true
			}
			return RunResult{}, false
		}},
		{"missing colon", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: "100644 100644 " + oid + " " + oid + " M\x00credentials.py\x00"}, true
			}
			return RunResult{}, false
		}},
		{"short mode", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":10064 100644 " + oid + " " + oid + " M\x00credentials.py\x00"}, true
			}
			return RunResult{}, false
		}},
		{"uppercase oid", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":100644 100644 " + strings.Repeat("A", 40) + " " + oid + " M\x00credentials.py\x00"}, true
			}
			return RunResult{}, false
		}},
		{"abbreviated oid", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":100644 100644 " + oid[:12] + " " + oid + " M\x00credentials.py\x00"}, true
			}
			return RunResult{}, false
		}},
		{"rename status", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":100644 100644 " + oid + " " + oid + " R100\x00credentials.py\x00"}, true
			}
			return RunResult{}, false
		}},
		{"absent mode with oid", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":000000 100644 " + oid + " " + oid + " M\x00credentials.py\x00"}, true
			}
			return RunResult{}, false
		}},
		{"addition with present base", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":100644 100644 " + oid + " " + oid + " A\x00credentials.py\x00"}, true
			}
			return RunResult{}, false
		}},
		{"missing header field", func(argv []string) (RunResult, bool) {
			if argv[1] == "diff" {
				return RunResult{Stdout: ":100644 100644 " + oid + " " + oid + "\x00credentials.py\x00"}, true
			}
			return RunResult{}, false
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e, repo := newReviewRepo(t)
			base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
			head := commitReviewFiles(t, repo, "source", map[string]string{"src/credentials.py": "clean source\n"})
			orig := e.Run
			e.Run = func(argv []string, cwd string) RunResult {
				if len(argv) > 1 && argv[0] == "git" {
					if result, handled := tc.hook(argv); handled {
						return result
					}
				}
				return orig(argv, cwd)
			}
			assertDiffRefusal(t, e, repo, base, head, "diff-read-failed", "CANARY")
		})
	}
}

func TestCheckDiffSecretsOversizeNeverReadsBlob(t *testing.T) {
	e, repo := newReviewRepo(t)
	base := commitReviewFiles(t, repo, "base", map[string]string{"README.md": "base\n"})
	head := commitReviewFiles(t, repo, "source", map[string]string{"src/credentials.py": "clean source\n"})
	var blobs int
	orig := e.Run
	e.Run = func(argv []string, cwd string) RunResult {
		if len(argv) > 1 && argv[0] == "git" && argv[1] == "cat-file" {
			if argv[2] == "-s" {
				return RunResult{Stdout: "1048577\n"}
			}
			blobs++
		}
		return orig(argv, cwd)
	}
	assertDiffRefusal(t, e, repo, base, head, "secret-check-unavailable", "")
	if blobs != 0 {
		t.Fatalf("oversize blob was read %d time(s)", blobs)
	}
}
