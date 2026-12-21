package executions

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/host"
)

var (
	attrSourceProbeOnce sync.Once
	attrSourceSupported bool
	attrSourceProbeErr  error
)

func gitTestEnv() []string {
	env := make([]string, 0, len(os.Environ())+4)
	for _, entry := range os.Environ() {
		key := entry
		if idx := strings.IndexByte(entry, '='); idx >= 0 {
			key = entry[:idx]
		}
		if strings.HasPrefix(key, "GIT_") {
			continue
		}
		env = append(env, entry)
	}
	return append(env, "LC_ALL=C", "LANG=C", "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null")
}

func requireAttrSourceGit(t *testing.T) {
	t.Helper()
	attrSourceProbeOnce.Do(func() {
		cmd := exec.Command("git", "--attr-source="+diffEmptyTreeAttrSource, "--version")
		cmd.Env = gitTestEnv()
		err := cmd.Run()
		if err == nil {
			attrSourceSupported = true
			return
		}
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && exitErr.ExitCode() == 129 {
			attrSourceSupported = false
			return
		}
		attrSourceProbeErr = err
	})
	if attrSourceProbeErr != nil {
		t.Fatalf("git --attr-source probe failed unexpectedly: %v", attrSourceProbeErr)
	}
	if !attrSourceSupported {
		t.Skip("host git lacks --attr-source")
	}
}

func runGitSetup(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(gitTestEnv(),
		"GIT_AUTHOR_NAME=Test",
		"GIT_AUTHOR_EMAIL=test@example.com",
		"GIT_COMMITTER_NAME=Test",
		"GIT_COMMITTER_EMAIL=test@example.com",
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v in %s failed: %v\n%s", args, dir, err, string(out))
	}
	return strings.TrimSpace(string(out))
}

func runGitSetupStdin(t *testing.T, dir string, stdin []byte, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Stdin = bytes.NewReader(stdin)
	cmd.Env = gitTestEnv()
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v (stdin) in %s failed: %v\n%s", args, dir, err, string(out))
	}
	return strings.TrimSpace(string(out))
}

func initTestRepo(t *testing.T, reposRoot, name string) (string, string) {
	t.Helper()
	repo := filepath.Join(reposRoot, name)
	if err := os.MkdirAll(repo, 0o755); err != nil {
		t.Fatal(err)
	}
	runGitSetup(t, repo, "init", "-b", "main")
	writeFile(t, filepath.Join(repo, "README.md"), "hello\n")
	writeFile(t, filepath.Join(repo, "app.go"), "package app\n\nfunc One() int { return 1 }\n")
	runGitSetup(t, repo, "add", ".")
	runGitSetup(t, repo, "commit", "-m", "initial")
	baseSHA := runGitSetup(t, repo, "rev-parse", "HEAD")
	return repo, baseSHA
}

type interceptRunner struct {
	base      host.CmdRunner
	calls     atomic.Int64
	intercept func(ctx context.Context, cmd host.Command) (host.CommandResult, error, bool)
}

func (r *interceptRunner) Run(ctx context.Context, cmd host.Command) (host.CommandResult, error) {
	r.calls.Add(1)
	if r.intercept != nil {
		if res, err, handled := r.intercept(ctx, cmd); handled {
			return res, err
		}
	}
	return r.base.Run(ctx, cmd)
}

func openTestDB(t *testing.T) *db.DbHandle {
	t.Helper()
	h, err := db.OpenInMemory(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = h.Close() })
	return h
}

func insertRunEvent(t *testing.T, h *db.DbHandle, project, runID, role, eventType, emitter string, payload map[string]any) {
	t.Helper()
	err := h.Writer().WriteTx(context.Background(), func(tx *db.Tx) error {
		payload["run_id"] = runID
		payload["role"] = role
		_, execErr := tx.ExecContext(context.Background(),
			`INSERT INTO workflow_events (ts, run_id, project, role, type, source, emitter, payload, delivery)
			 VALUES (?, ?, ?, ?, ?, 'deterministic', ?, ?, 'local')`,
			core.FormatTS(time.Now().UTC()), runID, project, role, eventType, emitter, mustJSON(t, payload))
		return execErr
	})
	if err != nil {
		t.Fatal(err)
	}
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestIsDiffSensitivePath(t *testing.T) {
	for _, p := range []string{".env", ".env.local", "dir/.env.production", "certs/server.key", "keys/id_rsa", "secrets/token.txt", "credentials.json"} {
		if !IsDiffSensitivePath(p) {
			t.Fatalf("expected %q to be sensitive", p)
		}
	}
	for _, p := range []string{".env.example", "sub/.env.sample", "config/.env.template", "src/main.go", "README.md"} {
		if IsDiffSensitivePath(p) {
			t.Fatalf("expected %q not to be sensitive", p)
		}
	}
}

func TestDiffReadOnlyDeterministicAndZeroFilterPolicy(t *testing.T) {
	requireAttrSourceGit(t)
	reposRoot := t.TempDir()
	outside := t.TempDir()
	repo, _ := initTestRepo(t, reposRoot, "proj")

	runGitSetup(t, repo, "checkout", "-b", "feat/clean")
	writeFile(t, filepath.Join(repo, "app.go"), "package app\n\nfunc One() int { return 2 }\n")
	runGitSetup(t, repo, "add", "app.go")
	runGitSetup(t, repo, "commit", "-m", "update app")
	headSHA := runGitSetup(t, repo, "rev-parse", "HEAD")

	// Configure dangerous repo-local filters/external diff/textconv/orderFile/attributesFile.
	marker := filepath.Join(outside, "pwned")
	orderFile := filepath.Join(outside, "order")
	writeFile(t, orderFile, "README.md\n")
	attrFile := filepath.Join(outside, "attrs")
	writeFile(t, attrFile, "*.go -diff\n")
	runGitSetup(t, repo, "config", "diff.external", "touch "+marker)
	runGitSetup(t, repo, "config", "diff.evil.textconv", "touch "+marker)
	runGitSetup(t, repo, "config", "filter.evil.clean", "touch "+marker)
	runGitSetup(t, repo, "config", "diff.orderFile", orderFile)
	runGitSetup(t, repo, "config", "core.attributesFile", attrFile)

	// Staged and dirty .gitattributes setting *.go -diff plus dirty/untracked files must be ignored.
	writeFile(t, filepath.Join(repo, ".gitattributes"), "*.go -diff\n")
	runGitSetup(t, repo, "add", ".gitattributes")
	writeFile(t, filepath.Join(repo, "app.go"), "DIRTY UNCOMMITTED\n")
	writeFile(t, filepath.Join(repo, "untracked.txt"), "untracked\n")

	// Also inject inherited GIT_* env vars that must be stripped by diffGitCommand.
	t.Setenv("GIT_OBJECT_DIRECTORY", outside)
	t.Setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", outside)
	t.Setenv("GIT_COMMON_DIR", outside)
	t.Setenv("GIT_DIR", outside)

	indexPath := filepath.Join(repo, ".git", "index")
	beforeInfo, err := os.Stat(indexPath)
	if err != nil {
		t.Fatal(err)
	}
	beforeIndex, err := os.ReadFile(indexPath)
	if err != nil {
		t.Fatal(err)
	}

	svc := NewDiffService(host.ExecRunner{})
	summary, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/clean"}, DiffDeps{ReposRoot: reposRoot})
	if err != nil {
		t.Fatalf("GetSummary failed: %v", err)
	}
	if !summary.Available || summary.HeadSHA != headSHA || len(summary.Files) != 1 || summary.Files[0].Path != "app.go" || summary.Files[0].Binary || summary.Files[0].Added != 1 || summary.Files[0].Deleted != 1 {
		t.Fatalf("unexpected summary: %+v", summary)
	}

	// Verify marker was never created and .git/index is untouched.
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Fatalf("external diff/filter/textconv executed!")
	}
	afterInfo, err := os.Stat(indexPath)
	if err != nil {
		t.Fatal(err)
	}
	afterIndex, err := os.ReadFile(indexPath)
	if err != nil {
		t.Fatal(err)
	}
	if !afterInfo.ModTime().Equal(beforeInfo.ModTime()) || !bytes.Equal(beforeIndex, afterIndex) {
		t.Fatalf(".git/index was modified by read-only diff")
	}

	// Adding a git replace object must not alter summary or file content (--no-replace-objects).
	runGitSetup(t, repo, "reset", "HEAD", "--", ".gitattributes")
	runGitSetup(t, repo, "checkout", "--", "app.go")
	_ = os.Remove(filepath.Join(repo, ".gitattributes"))
	_ = os.Remove(filepath.Join(repo, "untracked.txt"))
	runGitSetup(t, repo, "checkout", "-b", "alt-branch", "main")
	writeFile(t, filepath.Join(repo, "app.go"), "package app\n\nfunc One() int { return 999 }\n")
	runGitSetup(t, repo, "add", "app.go")
	runGitSetup(t, repo, "commit", "-m", "alt commit")
	altSHA := runGitSetup(t, repo, "rev-parse", "HEAD")
	runGitSetup(t, repo, "replace", headSHA, altSHA)

	fileRes, err := svc.GetFile(context.Background(), DiffFileQuery{
		DiffQuery: DiffQuery{Project: "proj", Branch: "feat/clean"},
		Path:      "app.go",
		BaseSHA:   summary.BaseSHA,
		HeadSHA:   summary.HeadSHA,
	}, DiffDeps{ReposRoot: reposRoot})
	if err != nil {
		t.Fatalf("GetFile after replace failed: %v", err)
	}
	if !strings.Contains(fileRes.Modified, "return 2") {
		t.Fatalf("git replace affected file content: %q", fileRes.Modified)
	}

	// Comments-only .git/info/attributes is allowed; active rules return repo-attributes-unsupported.
	t.Run("repo-info-attributes", func(t *testing.T) {
		infoAttrs := filepath.Join(repo, ".git", "info", "attributes")
		writeFile(t, infoAttrs, "# comment only\n\n")
		okSummary, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/clean"}, DiffDeps{ReposRoot: reposRoot})
		if err != nil || !okSummary.Available {
			t.Fatalf("comments-only info/attributes should succeed, got (%+v, %v)", okSummary, err)
		}

		writeFile(t, infoAttrs, "# active rule\n*.go -diff\n")
		unsupSummary, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/clean"}, DiffDeps{ReposRoot: reposRoot})
		if err != nil || unsupSummary.Available || unsupSummary.UnavailableReason != "repo-attributes-unsupported" {
			t.Fatalf("active info/attributes summary = (%+v, %v), want repo-attributes-unsupported", unsupSummary, err)
		}
		unsupFile, err := svc.GetFile(context.Background(), DiffFileQuery{
			DiffQuery: DiffQuery{Project: "proj", Branch: "feat/clean"},
			Path:      "app.go",
			BaseSHA:   summary.BaseSHA,
			HeadSHA:   summary.HeadSHA,
		}, DiffDeps{ReposRoot: reposRoot})
		if err == nil || err.Error() != "repo-attributes-unsupported" || unsupFile.Stale {
			t.Fatalf("active info/attributes GetFile = (%+v, %v), want explicit repo-attributes-unsupported (not stale)", unsupFile, err)
		}

		// Non-ASCII leading whitespace before '#' is NOT a comment in Git attributes.
		writeFile(t, infoAttrs, "\u00a0# not a comment\n")
		nbspSummary, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/clean"}, DiffDeps{ReposRoot: reposRoot})
		if err != nil || nbspSummary.Available || nbspSummary.UnavailableReason != "repo-attributes-unsupported" {
			t.Fatalf("non-ASCII space before # summary = (%+v, %v), want repo-attributes-unsupported", nbspSummary, err)
		}
	})
}

func TestDiffAttrSourceProbeAndExpectedVsFatalErrors(t *testing.T) {
	reposRoot := t.TempDir()
	repo, _ := initTestRepo(t, reposRoot, "proj")
	runGitSetup(t, repo, "checkout", "-b", "feat/x")
	writeFile(t, filepath.Join(repo, "a.txt"), "hi\n")
	runGitSetup(t, repo, "add", "a.txt")
	runGitSetup(t, repo, "commit", "-m", "add a")

	// Exit 129 on --attr-source probe -> available:false, git-version-unsupported.
	r129 := &interceptRunner{
		base: host.ExecRunner{},
		intercept: func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
			if len(cmd.Args) >= 2 && strings.HasPrefix(cmd.Args[0], "--attr-source=") && cmd.Args[1] == "--version" {
				return host.CommandResult{ExitCode: 129, Stderr: "unknown option"}, errors.New("exit status 129"), true
			}
			return host.CommandResult{}, nil, false
		},
	}
	svc129 := NewDiffService(r129)
	s129, err := svc129.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/x"}, DiffDeps{ReposRoot: reposRoot})
	if err != nil || s129.Available || s129.UnavailableReason != "git-version-unsupported" {
		t.Fatalf("expected git-version-unsupported, got (%+v, %v)", s129, err)
	}
	// Operational unavailability must NOT be masked as stale: true when baseSha/headSha are supplied.
	f129, err := svc129.GetFile(context.Background(), DiffFileQuery{
		DiffQuery: DiffQuery{Project: "proj", Branch: "feat/x"},
		Path:      "a.txt",
		BaseSHA:   strings.Repeat("a", 40),
		HeadSHA:   strings.Repeat("b", 40),
	}, DiffDeps{ReposRoot: reposRoot})
	if err == nil || err.Error() != "git-version-unsupported" || f129.Stale {
		t.Fatalf("expected explicit git-version-unsupported (not stale), got (%+v, %v)", f129, err)
	}

	// Probe timeout -> explicit endpoint error.
	rTimeout := &interceptRunner{
		base: host.ExecRunner{},
		intercept: func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
			if len(cmd.Args) >= 2 && strings.HasPrefix(cmd.Args[0], "--attr-source=") && cmd.Args[1] == "--version" {
				return host.CommandResult{}, host.ErrTimeout, true
			}
			return host.CommandResult{}, nil, false
		},
	}
	if _, err := NewDiffService(rTimeout).GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/x"}, DiffDeps{ReposRoot: reposRoot}); err == nil || err.Error() != "git command timed out" {
		t.Fatalf("expected git command timed out on probe timeout, got %v", err)
	}

	// Sanitized Git stderr: raw stderr / private paths never leak in returned error.
	rSecretErr := &interceptRunner{
		base: host.ExecRunner{},
		intercept: func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
			if len(cmd.Args) >= 2 && strings.HasPrefix(cmd.Args[0], "--attr-source=") && cmd.Args[1] == "--version" {
				return host.CommandResult{ExitCode: 0, Stdout: "git version 2.43.0\n"}, nil, true
			}
			for _, a := range cmd.Args {
				if a == "symbolic-ref" {
					return host.CommandResult{ExitCode: 128, Stderr: "fatal: corrupt repo at /var/private/sentinel-secret-path/repo"}, errors.New("exit status 128"), true
				}
			}
			return host.CommandResult{}, nil, false
		},
	}
	if _, err := NewDiffService(rSecretErr).GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/x"}, DiffDeps{ReposRoot: reposRoot}); err == nil || err.Error() != "git repository read failed" || strings.Contains(err.Error(), "sentinel-secret-path") {
		t.Fatalf("expected sanitized git repository read failed without secret path, got %v", err)
	}

	t.Run("merge-base-and-output-cap", func(t *testing.T) {
		requireAttrSourceGit(t)
		// merge-base exit 1 with non-empty stderr or timeout -> explicit error (not no-merge-base or stale).
		rMergeErr := &interceptRunner{
			base: host.ExecRunner{},
			intercept: func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
				for _, a := range cmd.Args {
					if a == "merge-base" {
						return host.CommandResult{ExitCode: 1, Stderr: "fatal: corrupt pack"}, errors.New("exit status 1"), true
					}
				}
				return host.CommandResult{}, nil, false
			},
		}
		if _, err := NewDiffService(rMergeErr).GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/x"}, DiffDeps{ReposRoot: reposRoot}); err == nil || err.Error() != "git repository read failed" {
			t.Fatalf("expected sanitized error on merge-base non-empty stderr, got %v", err)
		}
		rMergeTimeout := &interceptRunner{
			base: host.ExecRunner{},
			intercept: func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
				for _, a := range cmd.Args {
					if a == "merge-base" {
						return host.CommandResult{}, context.DeadlineExceeded, true
					}
				}
				return host.CommandResult{}, nil, false
			},
		}
		if _, err := NewDiffService(rMergeTimeout).GetFile(context.Background(), DiffFileQuery{
			DiffQuery: DiffQuery{Project: "proj", Branch: "feat/x"},
			Path:      "a.txt",
			BaseSHA:   strings.Repeat("a", 40),
			HeadSHA:   strings.Repeat("b", 40),
		}, DiffDeps{ReposRoot: reposRoot}); err == nil || err.Error() != "git command timed out" {
			t.Fatalf("expected explicit git command timed out on merge-base timeout, got %v", err)
		}

		// Listing command exceeding 8 MiB cap -> diff-output-too-large.
		rCap := &interceptRunner{
			base: host.ExecRunner{},
			intercept: func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
				for _, a := range cmd.Args {
					if a == "--numstat" {
						return host.CommandResult{}, host.ErrOutputCapExceeded, true
					}
				}
				return host.CommandResult{}, nil, false
			},
		}
		if _, err := NewDiffService(rCap).GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/x"}, DiffDeps{ReposRoot: reposRoot}); err == nil || err.Error() != "diff-output-too-large" {
			t.Fatalf("expected diff-output-too-large, got %v", err)
		}
	})

	t.Run("cat-file-multiline-corruption", func(t *testing.T) {
		headSHA := runGitSetup(t, repo, "rev-parse", "HEAD")
		baseSHA := runGitSetup(t, repo, "rev-parse", "main")
		writeFile(t, filepath.Join(repo, ".local", "runs", "000000000099", "manifest.json"),
			`{"run_id":"000000000099","project":"proj","repo":"`+repo+`","kind":"diff","role":"reviewer","branch":"feat/x","base_sha":"`+baseSHA+`","head_sha":"`+headSHA+`"}`)

		rCorrupt := &interceptRunner{
			base: host.ExecRunner{},
			intercept: func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
				if len(cmd.Args) >= 2 && strings.HasPrefix(cmd.Args[0], "--attr-source=") && cmd.Args[1] == "--version" {
					return host.CommandResult{ExitCode: 0, Stdout: "git version 2.43.0\n"}, nil, true
				}
				for i, a := range cmd.Args {
					if a == "cat-file" && i+1 < len(cmd.Args) && cmd.Args[i+1] == "-t" {
						return host.CommandResult{
							ExitCode: 128,
							Stderr:   "error: unable to unpack header of .git/objects/aa/bbbb\nfatal: git cat-file: could not get object info\n",
						}, errors.New("exit status 128"), true
					}
				}
				return host.CommandResult{}, nil, false
			},
		}
		svc := NewDiffService(rCorrupt)
		summary, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000099"}, DiffDeps{ReposRoot: reposRoot})
		if err == nil || err.Error() != "git repository read failed" || summary.UnavailableReason != "" {
			t.Fatalf("corrupt cat-file GetSummary = (%+v, %v), want explicit git repository read failed (not commits-pruned)", summary, err)
		}
		fileRes, err := svc.GetFile(context.Background(), DiffFileQuery{
			DiffQuery: DiffQuery{Project: "proj", RunID: "000000000099"},
			Path:      "a.txt",
			BaseSHA:   baseSHA,
			HeadSHA:   headSHA,
		}, DiffDeps{ReposRoot: reposRoot})
		if err == nil || err.Error() != "git repository read failed" || fileRes.Stale {
			t.Fatalf("corrupt cat-file GetFile = (%+v, %v), want explicit git repository read failed (not stale)", fileRes, err)
		}
	})

	t.Run("attr-source-probe-coalescing", func(t *testing.T) {
		var probeCalls atomic.Int64
		started := make(chan struct{})
		release := make(chan struct{})
		var startOnce sync.Once

		rCoalesce := &interceptRunner{
			base: host.ExecRunner{},
			intercept: func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
				if len(cmd.Args) >= 2 && strings.HasPrefix(cmd.Args[0], "--attr-source=") && cmd.Args[1] == "--version" {
					probeCalls.Add(1)
					startOnce.Do(func() { close(started) })
					<-release
					return host.CommandResult{ExitCode: 0, Stdout: "git version 2.43.0\n"}, nil, true
				}
				return host.CommandResult{}, nil, false
			},
		}
		svc := NewDiffService(rCoalesce)

		const workers = 5
		var ready sync.WaitGroup
		ready.Add(workers)
		startAll := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(workers)
		results := make([]bool, workers)
		errs := make([]error, workers)
		for i := range workers {
			go func(idx int) {
				defer wg.Done()
				ready.Done()
				<-startAll
				results[idx], errs[idx] = svc.checkAttrSourceSupport(context.Background())
			}(i)
		}
		ready.Wait()
		close(startAll)
		<-started
		time.Sleep(20 * time.Millisecond)
		close(release)
		wg.Wait()

		if got := probeCalls.Load(); got != 1 {
			t.Fatalf("concurrent probe calls = %d, want 1", got)
		}
		for i := range workers {
			if errs[i] != nil || !results[i] {
				t.Fatalf("worker %d got (%v, %v), want (true, nil)", i, results[i], errs[i])
			}
		}

		// Transient error stays uncached and retryable.
		var retryCalls atomic.Int64
		rRetry := &interceptRunner{
			base: host.ExecRunner{},
			intercept: func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
				if len(cmd.Args) >= 2 && strings.HasPrefix(cmd.Args[0], "--attr-source=") && cmd.Args[1] == "--version" {
					if retryCalls.Add(1) == 1 {
						return host.CommandResult{}, host.ErrTimeout, true
					}
					return host.CommandResult{ExitCode: 0, Stdout: "git version 2.43.0\n"}, nil, true
				}
				return host.CommandResult{}, nil, false
			},
		}
		retrySvc := NewDiffService(rRetry)
		if _, err := retrySvc.checkAttrSourceSupport(context.Background()); err == nil || err.Error() != "git command timed out" {
			t.Fatalf("first transient probe err = %v, want git command timed out", err)
		}
		ok, err := retrySvc.checkAttrSourceSupport(context.Background())
		if err != nil || !ok || retryCalls.Load() != 2 {
			t.Fatalf("retry probe got (%v, %v, calls=%d), want (true, nil, calls=2)", ok, err, retryCalls.Load())
		}
	})
}
