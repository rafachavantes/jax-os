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

func requireAttrSourceGit(t *testing.T) {
	t.Helper()
	attrSourceProbeOnce.Do(func() {
		cmd := exec.Command("git", "--attr-source="+diffEmptyTreeAttrSource, "--version")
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
		env = append(env, "LC_ALL=C", "LANG=C", "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null")
		cmd.Env = env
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
	env := make([]string, 0, len(os.Environ())+6)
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
	env = append(env,
		"LC_ALL=C",
		"LANG=C",
		"GIT_CONFIG_NOSYSTEM=1",
		"GIT_CONFIG_GLOBAL=/dev/null",
		"GIT_AUTHOR_NAME=Test",
		"GIT_AUTHOR_EMAIL=test@example.com",
		"GIT_COMMITTER_NAME=Test",
		"GIT_COMMITTER_EMAIL=test@example.com",
	)
	cmd.Env = env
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
	env = append(env, "LC_ALL=C", "LANG=C", "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null")
	cmd.Env = env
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

func TestDiffDiscoveryAndPureGoContainment(t *testing.T) {
	// 1. Incomplete discovery (expired budget) -> project-discovery-incomplete.
	t.Run("incomplete-discovery", func(t *testing.T) {
		reposRoot := t.TempDir()
		_, _ = initTestRepo(t, reposRoot, "proj")
		expired := NewInspectionBudget(1, -time.Second, time.Now)
		ir := &interceptRunner{base: host.ExecRunner{}}
		_, err := NewDiffService(ir).GetSummary(context.Background(), DiffQuery{Project: "proj"}, DiffDeps{ReposRoot: reposRoot, Budget: expired})
		if err == nil || err.Error() != "project-discovery-incomplete" {
			t.Fatalf("err = %v, want project-discovery-incomplete", err)
		}
		if ir.calls.Load() != 0 {
			t.Fatalf("expected 0 git calls, got %d", ir.calls.Load())
		}
	})

	// 2. Uncertain project status.md -> project-discovery-incomplete.
	t.Run("uncertain-project", func(t *testing.T) {
		reposRoot := t.TempDir()
		outside := t.TempDir()
		writeFile(t, filepath.Join(outside, "status.md"), "---\nproject: uproj\nstage: build\n---\n")
		if err := os.MkdirAll(filepath.Join(reposRoot, "uproj", ".jax-os"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(outside, "status.md"), filepath.Join(reposRoot, "uproj", ".jax-os", "status.md")); err != nil {
			t.Fatal(err)
		}
		ir := &interceptRunner{base: host.ExecRunner{}}
		_, err := NewDiffService(ir).GetSummary(context.Background(), DiffQuery{Project: "uproj"}, DiffDeps{ReposRoot: reposRoot})
		if err == nil || err.Error() != "project-discovery-incomplete" {
			t.Fatalf("err = %v, want project-discovery-incomplete", err)
		}
		if ir.calls.Load() != 0 {
			t.Fatalf("expected 0 git calls, got %d", ir.calls.Load())
		}
	})

	// 3. Status-only nested project directory -> not-a-git-repo with 0 git calls.
	t.Run("status-only-nested", func(t *testing.T) {
		reposRoot := t.TempDir()
		parent, _ := initTestRepo(t, reposRoot, "parent")
		nested := filepath.Join(parent, "child")
		writeFile(t, filepath.Join(nested, ".jax-os", "status.md"), "---\nproject: child\nstage: build\n---\n")
		ir := &interceptRunner{base: host.ExecRunner{}}
		_, err := NewDiffService(ir).GetSummary(context.Background(), DiffQuery{Project: "child"}, DiffDeps{ReposRoot: reposRoot})
		if err == nil || err.Error() != "not-a-git-repo" {
			t.Fatalf("err = %v, want not-a-git-repo", err)
		}
		if ir.calls.Load() != 0 {
			t.Fatalf("expected 0 git calls, got %d", ir.calls.Load())
		}
	})

	// 4. Escaping .git/HEAD symlink, escaping .git/commondir, and config [include]/[includeIf] -> git-storage-outside-allowlist with 0 git calls.
	for _, tc := range []struct {
		name  string
		setup func(t *testing.T, repo, outside string)
	}{
		{
			name: "escaping-HEAD-symlink",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "HEAD"), "ref: refs/heads/main\n")
				_ = os.Remove(filepath.Join(repo, ".git", "HEAD"))
				if err := os.Symlink(filepath.Join(outside, "HEAD"), filepath.Join(repo, ".git", "HEAD")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "escaping-commondir",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(repo, ".git", "commondir"), outside+"\n")
			},
		},
		{
			name: "symlinked-commondir",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "commondir"), ".\n")
				if err := os.Symlink(filepath.Join(outside, "commondir"), filepath.Join(repo, ".git", "commondir")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "symlinked-objects-dir",
			setup: func(t *testing.T, repo, outside string) {
				extObj := filepath.Join(outside, "objects")
				if err := os.Rename(filepath.Join(repo, ".git", "objects"), extObj); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(extObj, filepath.Join(repo, ".git", "objects")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "chained-alternates-too-deep",
			setup: func(t *testing.T, repo, _ string) {
				prev := filepath.Join(repo, ".git", "objects")
				for i := 1; i <= 6; i++ {
					next := filepath.Join(repo, ".git", "alt-"+string(rune('0'+i)))
					if err := os.MkdirAll(filepath.Join(next, "info"), 0o755); err != nil {
						t.Fatal(err)
					}
					writeFile(t, filepath.Join(prev, "info", "alternates"), next+"\n")
					prev = next
				}
			},
		},
		{
			name: "config-include",
			setup: func(t *testing.T, repo, _ string) {
				f, err := os.OpenFile(filepath.Join(repo, ".git", "config"), os.O_APPEND|os.O_WRONLY, 0o600)
				if err != nil {
					t.Fatal(err)
				}
				_, _ = f.WriteString("\n[INCLUDE]\n\tpath = ./extra\n")
				_ = f.Close()
			},
		},
		{
			name: "config-worktree-includeIf",
			setup: func(t *testing.T, repo, _ string) {
				writeFile(t, filepath.Join(repo, ".git", "config.worktree"), "[includeIf \"gitdir:/tmp/\"]\n\tpath = ./extra\n")
			},
		},
		{
			name: "config-utf8-bom-include",
			setup: func(t *testing.T, repo, _ string) {
				writeFile(t, filepath.Join(repo, ".git", "config"), "\xef\xbb\xbf[include]\n\tpath = ./extra\n")
			},
		},
		{
			name: "config-backslash-continued-include",
			setup: func(t *testing.T, repo, _ string) {
				f, err := os.OpenFile(filepath.Join(repo, ".git", "config"), os.O_APPEND|os.O_WRONLY, 0o600)
				if err != nil {
					t.Fatal(err)
				}
				_, _ = f.WriteString("\n[inc\\\nlude]\n\tpath = ./extra\n")
				_ = f.Close()
			},
		},
		{
			name: "config-unclosed-header",
			setup: func(t *testing.T, repo, _ string) {
				f, err := os.OpenFile(filepath.Join(repo, ".git", "config"), os.O_APPEND|os.O_WRONLY, 0o600)
				if err != nil {
					t.Fatal(err)
				}
				_, _ = f.WriteString("\n[broken\n\tfoo = bar\n")
				_ = f.Close()
			},
		},
		{
			name: "config-invalid-value-escape",
			setup: func(t *testing.T, repo, _ string) {
				f, err := os.OpenFile(filepath.Join(repo, ".git", "config"), os.O_APPEND|os.O_WRONLY, 0o600)
				if err != nil {
					t.Fatal(err)
				}
				_, _ = f.WriteString("\n[test]\n\tfoo = \\z\n")
				_ = f.Close()
			},
		},
		{
			name: "config-core-worktree",
			setup: func(t *testing.T, repo, outside string) {
				outsideWT := filepath.Join(outside, "wt")
				if err := os.MkdirAll(outsideWT, 0o755); err != nil {
					t.Fatal(err)
				}
				runGitSetup(t, repo, "config", "core.worktree", outsideWT)
			},
		},
		{
			name: "commondir-symlink-then-dotdot",
			setup: func(t *testing.T, repo, outside string) {
				outsideSub := filepath.Join(outside, "sub")
				if err := os.MkdirAll(outsideSub, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(outsideSub, filepath.Join(repo, ".git", "escape")); err != nil {
					t.Fatal(err)
				}
				// Lexical filepath.Join(gitDir, "escape/..") stays in-bounds, while OS resolution escapes to outside.
				writeFile(t, filepath.Join(repo, ".git", "commondir"), "escape/..\n")
			},
		},
		{
			name: "alternates-dag-exceeds-depth-on-longer-route",
			setup: func(t *testing.T, repo, _ string) {
				shared := filepath.Join(repo, ".git", "alt-shared")
				leaf1 := filepath.Join(repo, ".git", "alt-leaf1")
				leaf2 := filepath.Join(repo, ".git", "alt-leaf2")
				c1 := filepath.Join(repo, ".git", "alt-c1")
				c2 := filepath.Join(repo, ".git", "alt-c2")
				c3 := filepath.Join(repo, ".git", "alt-c3")
				for _, d := range []string{shared, leaf1, leaf2, c1, c2, c3} {
					if err := os.MkdirAll(filepath.Join(d, "info"), 0o755); err != nil {
						t.Fatal(err)
					}
				}
				// First route reaches shared at depth 1 (1 + 2 = 3 <= 5); second route reaches shared at depth 4 (4 + 2 = 6 > 5).
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), shared+"\n"+c1+"\n")
				writeFile(t, filepath.Join(shared, "info", "alternates"), leaf1+"\n")
				writeFile(t, filepath.Join(leaf1, "info", "alternates"), leaf2+"\n")
				writeFile(t, filepath.Join(c1, "info", "alternates"), c2+"\n")
				writeFile(t, filepath.Join(c2, "info", "alternates"), c3+"\n")
				writeFile(t, filepath.Join(c3, "info", "alternates"), shared+"\n")
			},
		},
		{
			name: "external-gitdir-file",
			setup: func(t *testing.T, repo, outside string) {
				extGit := filepath.Join(outside, "ext.git")
				if err := os.Rename(filepath.Join(repo, ".git"), extGit); err != nil {
					t.Fatal(err)
				}
				writeFile(t, filepath.Join(repo, ".git"), "gitdir: "+extGit+"\n")
			},
		},
		{
			name: "escaping-loose-object-shard",
			setup: func(t *testing.T, repo, outside string) {
				extShard := filepath.Join(outside, "ab")
				if err := os.MkdirAll(extShard, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(extShard, filepath.Join(repo, ".git", "objects", "ab")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "escaping-loose-object-file",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "obj"), "x")
				shard := filepath.Join(repo, ".git", "objects", "cd")
				if err := os.MkdirAll(shard, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(filepath.Join(outside, "obj"), filepath.Join(shard, strings.Repeat("1", 38))); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "escaping-pack-file",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "x.pack"), "x")
				packDir := filepath.Join(repo, ".git", "objects", "pack")
				if err := os.MkdirAll(packDir, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(filepath.Join(outside, "x.pack"), filepath.Join(packDir, "x.pack")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "external-quoted-alternates",
			setup: func(t *testing.T, repo, outside string) {
				extObj := filepath.Join(outside, "alt objects")
				if err := os.MkdirAll(extObj, 0o755); err != nil {
					t.Fatal(err)
				}
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), `"`+extObj+`"`+"\n")
			},
		},
		{
			name: "symlinked-alternates-file",
			setup: func(t *testing.T, repo, outside string) {
				writeFile(t, filepath.Join(outside, "alternates"), "")
				infoDir := filepath.Join(repo, ".git", "objects", "info")
				if err := os.MkdirAll(infoDir, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(filepath.Join(outside, "alternates"), filepath.Join(infoDir, "alternates")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "cyclic-alternates",
			setup: func(t *testing.T, repo, _ string) {
				alt := filepath.Join(repo, ".git", "alt-obj")
				if err := os.MkdirAll(filepath.Join(alt, "info"), 0o755); err != nil {
					t.Fatal(err)
				}
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), alt+"\n")
				writeFile(t, filepath.Join(alt, "info", "alternates"), filepath.Join(repo, ".git", "objects")+"\n")
			},
		},
		{
			name: "alternates-symlink-dotdot-mismatch",
			setup: func(t *testing.T, repo, _ string) {
				altParent := filepath.Join(repo, ".git", "alt-parent")
				altTarget := filepath.Join(repo, ".git", "alt-target", "nested")
				if err := os.MkdirAll(altParent, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.MkdirAll(altTarget, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(altTarget, filepath.Join(altParent, "link")); err != nil {
					t.Fatal(err)
				}
				// Lexical normalization yields .git/alt-parent while component-order resolution yields .git/alt-target.
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), "../alt-parent/link/..\n")
			},
		},
		{
			name: "alternates-carriage-return",
			setup: func(t *testing.T, repo, _ string) {
				alt := filepath.Join(repo, ".git", "alt-cr")
				if err := os.MkdirAll(alt, 0o755); err != nil {
					t.Fatal(err)
				}
				writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), alt+"\r\n")
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reposRoot := t.TempDir()
			outside := t.TempDir()
			repo, _ := initTestRepo(t, reposRoot, "proj")
			tc.setup(t, repo, outside)

			ir := &interceptRunner{base: host.ExecRunner{}}
			_, err := NewDiffService(ir).GetSummary(context.Background(), DiffQuery{Project: "proj"}, DiffDeps{ReposRoot: reposRoot})
			if err == nil || err.Error() != "git-storage-outside-allowlist" {
				t.Fatalf("err = %v, want git-storage-outside-allowlist", err)
			}
			if ir.calls.Load() != 0 {
				t.Fatalf("expected 0 git calls, got %d", ir.calls.Load())
			}
		})
	}

	// 5. Repeated in-bounds alternates DAG deduplicates cleanly and succeeds.
	t.Run("in-bounds-alternates-dag", func(t *testing.T) {
		requireAttrSourceGit(t)
		reposRoot := t.TempDir()
		repo, _ := initTestRepo(t, reposRoot, "proj")
		altA := filepath.Join(repo, ".git", "altA")
		altB := filepath.Join(repo, ".git", "altB")
		altShared := filepath.Join(repo, ".git", "altShared")
		for _, d := range []string{altA, altB, altShared} {
			if err := os.MkdirAll(filepath.Join(d, "info"), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		writeFile(t, filepath.Join(repo, ".git", "objects", "info", "alternates"), altA+"\n"+altB+"\n")
		writeFile(t, filepath.Join(altA, "info", "alternates"), altShared+"\n")
		writeFile(t, filepath.Join(altB, "info", "alternates"), altShared+"\n")

		summary, err := NewDiffService(host.ExecRunner{}).GetSummary(context.Background(), DiffQuery{Project: "proj"}, DiffDeps{ReposRoot: reposRoot})
		if err != nil || !summary.Available {
			t.Fatalf("expected valid DAG alternates to succeed, got (%+v, %v)", summary, err)
		}
	})
}

func TestDiffRunModeDiffAndBuild(t *testing.T) {
	requireAttrSourceGit(t)
	reposRoot := t.TempDir()
	outside := t.TempDir()
	repo, baseSHA := initTestRepo(t, reposRoot, "proj")
	runGitSetup(t, repo, "checkout", "-b", "feat/run")
	writeFile(t, filepath.Join(repo, "app.go"), "package app\n\nfunc One() int { return 42 }\n")
	runGitSetup(t, repo, "add", "app.go")
	runGitSetup(t, repo, "commit", "-m", "run commit")
	headSHA := runGitSetup(t, repo, "rev-parse", "HEAD")
	runGitSetup(t, repo, "tag", "-a", "v1", "-m", "annotated tag", headSHA)
	tagSHA := runGitSetup(t, repo, "rev-parse", "v1")

	h := openTestDB(t)
	svc := NewDiffService(host.ExecRunner{})
	deps := DiffDeps{ReposRoot: reposRoot, DBReader: h.Reader()}

	// Missing run dir -> run-not-found.
	if _, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000001"}, deps); err == nil || err.Error() != "run-not-found" {
		t.Fatalf("missing run dir err = %v, want run-not-found", err)
	}
	// Existing run dir missing manifest.json -> run-not-found.
	if err := os.MkdirAll(filepath.Join(repo, ".local", "runs", "000000000002"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000002"}, deps); err == nil || err.Error() != "run-not-found" {
		t.Fatalf("missing manifest.json err = %v, want run-not-found", err)
	}
	// Symlinked run dir outside repo -> outside-allowlist.
	if err := os.Symlink(outside, filepath.Join(repo, ".local", "runs", "000000000003")); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000003"}, deps); err == nil || err.Error() != "outside-allowlist" {
		t.Fatalf("symlinked run dir err = %v, want outside-allowlist", err)
	}
	// spec run refused.
	writeFile(t, filepath.Join(repo, ".local", "runs", "000000000004", "manifest.json"),
		`{"run_id":"000000000004","project":"proj","repo":"`+repo+`","kind":"spec","role":"reviewer"}`)
	if _, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000004"}, deps); err == nil || err.Error() != "run has no code diff" {
		t.Fatalf("spec run err = %v, want run has no code diff", err)
	}
	// diff run missing head_sha -> invalid-manifest.
	writeFile(t, filepath.Join(repo, ".local", "runs", "000000000005", "manifest.json"),
		`{"run_id":"000000000005","project":"proj","repo":"`+repo+`","kind":"diff","role":"reviewer","base_sha":"`+baseSHA+`"}`)
	if _, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000005"}, deps); err == nil || err.Error() != "invalid-manifest" {
		t.Fatalf("diff run missing head_sha err = %v, want invalid-manifest", err)
	}
	// diff run with annotated tag SHA -> commits-pruned.
	writeFile(t, filepath.Join(repo, ".local", "runs", "000000000006", "manifest.json"),
		`{"run_id":"000000000006","project":"proj","repo":"`+repo+`","kind":"diff","role":"reviewer","branch":"feat/run","base_sha":"`+baseSHA+`","head_sha":"`+tagSHA+`"}`)
	sTag, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000006"}, deps)
	if err != nil || sTag.Available || sTag.UnavailableReason != "commits-pruned" {
		t.Fatalf("tag SHA diff run = (%+v, %v), want commits-pruned", sTag, err)
	}
	// Valid diff run.
	writeFile(t, filepath.Join(repo, ".local", "runs", "000000000007", "manifest.json"),
		`{"run_id":"000000000007","project":"proj","repo":"`+repo+`","kind":"diff","role":"reviewer","branch":"feat/run","base_sha":"`+baseSHA+`","head_sha":"`+headSHA+`"}`)
	sDiff, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000007"}, deps)
	if err != nil || !sDiff.Available || sDiff.RunKind != "diff" || len(sDiff.Files) != 1 || sDiff.Files[0].Path != "app.go" {
		t.Fatalf("valid diff run = (%+v, %v)", sDiff, err)
	}
	// Build run with pruned base_sha (even when unfinished) -> commits-pruned before checking DB.
	writeFile(t, filepath.Join(repo, ".local", "runs", "000000000008", "manifest.json"),
		`{"run_id":"000000000008","project":"proj","repo":"`+repo+`","kind":"build","role":"builder","branch":"feat/run","base_sha":"`+strings.Repeat("f", 40)+`"}`)
	sPrunedBase, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000008"}, deps)
	if err != nil || sPrunedBase.Available || sPrunedBase.UnavailableReason != "commits-pruned" {
		t.Fatalf("pruned base_sha build run = (%+v, %v), want commits-pruned", sPrunedBase, err)
	}
	// Unfinished build run -> no-commits-yet (never falls back to live refs/heads/feat/run!).
	writeFile(t, filepath.Join(repo, ".local", "runs", "000000000009", "manifest.json"),
		`{"run_id":"000000000009","project":"proj","repo":"`+repo+`","kind":"build","role":"builder","branch":"feat/run","base_sha":"`+baseSHA+`"}`)
	insertRunEvent(t, h, "proj", "000000000009", "builder", "run-started", "wrapper", map[string]any{"kind": "build", "target": "feat/run"})
	sUnfinished, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000009"}, deps)
	if err != nil || sUnfinished.Available || sUnfinished.UnavailableReason != "no-commits-yet" {
		t.Fatalf("unfinished build run = (%+v, %v), want no-commits-yet", sUnfinished, err)
	}
	// Finished build run with valid head_sha in DB.
	insertRunEvent(t, h, "proj", "000000000009", "builder", "run-finished", "wrapper", map[string]any{"contract_status": "ok", "head_sha": headSHA})
	sFinished, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", RunID: "000000000009"}, deps)
	if err != nil || !sFinished.Available || sFinished.RunKind != "build" || sFinished.HeadSHA != headSHA || len(sFinished.Files) != 1 {
		t.Fatalf("finished build run = (%+v, %v)", sFinished, err)
	}
}

func TestDiffProjectModeAndRangeConsistency(t *testing.T) {
	requireAttrSourceGit(t)
	reposRoot := t.TempDir()
	repo, baseSHA := initTestRepo(t, reposRoot, "proj")
	svc := NewDiffService(host.ExecRunner{})
	deps := DiffDeps{ReposRoot: reposRoot}

	// Synced local main with no origin -> quiet empty state.
	sEmpty, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj"}, deps)
	if err != nil || !sEmpty.Available || len(sEmpty.Files) != 0 || sEmpty.BaseSHA != baseSHA || sEmpty.HeadSHA != baseSHA {
		t.Fatalf("synced main = (%+v, %v)", sEmpty, err)
	}

	// Create origin/main at baseSHA, advance local main -> shows unpushed commits ahead of origin/main.
	runGitSetup(t, repo, "update-ref", "refs/remotes/origin/main", baseSHA)
	runGitSetup(t, repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
	writeFile(t, filepath.Join(repo, "unpushed.txt"), "local\n")
	runGitSetup(t, repo, "add", "unpushed.txt")
	runGitSetup(t, repo, "commit", "-m", "unpushed commit")
	localMainSHA := runGitSetup(t, repo, "rev-parse", "HEAD")

	// Add same-named tag refs/tags/main pointing to baseSHA (must never shadow refs/heads/main).
	runGitSetup(t, repo, "tag", "main", baseSHA)

	sAhead, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj"}, deps)
	if err != nil || !sAhead.Available || sAhead.BaseRef != "origin/main" || sAhead.BaseSHA != baseSHA || sAhead.HeadSHA != localMainSHA || len(sAhead.Files) != 1 {
		t.Fatalf("local main ahead of origin/main = (%+v, %v)", sAhead, err)
	}

	// Missing branch with fallback-named tag refs/tags/refs/heads/ghost -> branch-not-found.
	runGitSetup(t, repo, "tag", "refs/heads/ghost", baseSHA)
	sGhost, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "ghost"}, deps)
	if err != nil || sGhost.Available || sGhost.UnavailableReason != "branch-not-found" {
		t.Fatalf("ghost branch = (%+v, %v), want branch-not-found", sGhost, err)
	}

	// Parameter validation: run+branch, refs/tags/, malformed branch/base, unknown-base-ref.
	for _, q := range []DiffQuery{
		{Project: "proj", RunID: "111111111111", Branch: "main"},
		{Project: "proj", RunID: "111111111111", Base: "main"},
		{Project: "proj", Base: "refs/tags/main"},
		{Project: "proj", Branch: "--help"},
		{Project: "proj", Branch: "foo..bar"},
		{Project: "proj", Branch: "HEAD~1"},
		{Project: "proj", Base: "HEAD~1"},
	} {
		if _, err := svc.GetSummary(context.Background(), q, deps); err == nil || err.Error() != "invalid-params" {
			t.Fatalf("query %+v err = %v, want invalid-params", q, err)
		}
	}
	if _, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Base: "does-not-exist"}, deps); err == nil || err.Error() != "unknown-base-ref" {
		t.Fatalf("unresolved base err = %v, want unknown-base-ref", err)
	}

	// Disjoint histories (orphan branch) -> no-merge-base.
	runGitSetup(t, repo, "checkout", "--orphan", "feat/orphan")
	runGitSetup(t, repo, "rm", "-rf", ".")
	writeFile(t, filepath.Join(repo, "orphan.txt"), "alone\n")
	runGitSetup(t, repo, "add", "orphan.txt")
	runGitSetup(t, repo, "commit", "-m", "orphan")
	sOrphan, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/orphan", Base: "main"}, deps)
	if err != nil || sOrphan.Available || sOrphan.UnavailableReason != "no-merge-base" {
		t.Fatalf("orphan = (%+v, %v), want no-merge-base", sOrphan, err)
	}

	// Range consistency on GetFile: moved branch OR deleted explicit base -> stale: true.
	runGitSetup(t, repo, "checkout", "-b", "feat/move", "refs/heads/main")
	runGitSetup(t, repo, "branch", "temp-base", "refs/heads/main")
	writeFile(t, filepath.Join(repo, "moved.txt"), "v1\n")
	runGitSetup(t, repo, "add", "moved.txt")
	runGitSetup(t, repo, "commit", "-m", "v1")
	sMove, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "feat/move", Base: "temp-base"}, deps)
	if err != nil || !sMove.Available {
		t.Fatalf("sMove failed: (%+v, %v)", sMove, err)
	}
	// Malformed baseSha -> invalid-params (never stale).
	if _, err := svc.GetFile(context.Background(), DiffFileQuery{
		DiffQuery: DiffQuery{Project: "proj", Branch: "feat/move", Base: "temp-base"},
		Path:      "moved.txt",
		BaseSHA:   "not-a-sha",
	}, deps); err == nil || err.Error() != "invalid-params" {
		t.Fatalf("malformed baseSha err = %v, want invalid-params", err)
	}
	// Advance feat/move -> stale: true.
	writeFile(t, filepath.Join(repo, "moved.txt"), "v2\n")
	runGitSetup(t, repo, "add", "moved.txt")
	runGitSetup(t, repo, "commit", "-m", "v2")
	fStaleMove, err := svc.GetFile(context.Background(), DiffFileQuery{
		DiffQuery: DiffQuery{Project: "proj", Branch: "feat/move", Base: "temp-base"},
		Path:      "moved.txt",
		BaseSHA:   sMove.BaseSHA,
		HeadSHA:   sMove.HeadSHA,
	}, deps)
	if err != nil || !fStaleMove.Stale || fStaleMove.Original != "" || fStaleMove.Modified != "" {
		t.Fatalf("moved branch file = (%+v, %v), want stale", fStaleMove, err)
	}
	// Delete temp-base -> stale: true when baseSha/headSha supplied.
	runGitSetup(t, repo, "branch", "-D", "temp-base")
	fStaleBase, err := svc.GetFile(context.Background(), DiffFileQuery{
		DiffQuery: DiffQuery{Project: "proj", Branch: "feat/move", Base: "temp-base"},
		Path:      "moved.txt",
		BaseSHA:   sMove.BaseSHA,
		HeadSHA:   sMove.HeadSHA,
	}, deps)
	if err != nil || !fStaleBase.Stale {
		t.Fatalf("deleted base file = (%+v, %v), want stale", fStaleBase, err)
	}

	// Explicit base forms (origin/main, origin/HEAD, refs/heads/main, refs/remotes/origin/main) and omitted branch + explicit base.
	for _, base := range []string{"origin/main", "origin/HEAD", "refs/heads/main", "refs/remotes/origin/main"} {
		sExplicit, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Base: base}, deps)
		if err != nil || !sExplicit.Available || sExplicit.BaseRef != base {
			t.Fatalf("explicit base %q = (%+v, %v)", base, sExplicit, err)
		}
	}

	// Ref pointing to an annotated tag object is rejected cleanly by verifyCommitObject.
	runGitSetup(t, repo, "tag", "-a", "ann-v1", "-m", "annotated", baseSHA)
	annTagSHA := runGitSetup(t, repo, "rev-parse", "ann-v1")
	writeFile(t, filepath.Join(repo, ".git", "refs", "heads", "tagbranch"), annTagSHA+"\n")
	sTagBranch, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "tagbranch"}, deps)
	if err != nil || sTagBranch.Available || sTagBranch.UnavailableReason != "branch-not-found" {
		t.Fatalf("tag-object branch = (%+v, %v), want branch-not-found", sTagBranch, err)
	}

	// refs/remotes/origin/HEAD pointing outside refs/remotes/origin/ is ignored (falls back to main).
	runGitSetup(t, repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/tags/main")
	sFallback, err := svc.GetSummary(context.Background(), DiffQuery{Project: "proj", Branch: "main"}, deps)
	if err != nil || !sFallback.Available || sFallback.BaseRef != "main" {
		t.Fatalf("bad origin/HEAD fallback = (%+v, %v), want baseRef=main", sFallback, err)
	}
	runGitSetup(t, repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")

	// Missing default base branch -> no-base-branch (separate discovery root to avoid rootCache TTL masking).
	noBaseRoot := t.TempDir()
	noBase := filepath.Join(noBaseRoot, "nobase")
	if err := os.MkdirAll(noBase, 0o755); err != nil {
		t.Fatal(err)
	}
	runGitSetup(t, noBase, "init", "-b", "feat/only")
	writeFile(t, filepath.Join(noBase, "x.txt"), "x\n")
	runGitSetup(t, noBase, "add", ".")
	runGitSetup(t, noBase, "commit", "-m", "only")
	sNoBase, err := svc.GetSummary(context.Background(), DiffQuery{Project: "nobase", Branch: "feat/only"}, DiffDeps{ReposRoot: noBaseRoot})
	if err != nil || sNoBase.Available || sNoBase.UnavailableReason != "no-base-branch" {
		t.Fatalf("no-base-branch repo = (%+v, %v), want no-base-branch", sNoBase, err)
	}

	// Unborn HEAD repo -> no-commits (separate discovery root to avoid rootCache TTL masking).
	unbornRoot := t.TempDir()
	unborn := filepath.Join(unbornRoot, "unborn")
	if err := os.MkdirAll(unborn, 0o755); err != nil {
		t.Fatal(err)
	}
	runGitSetup(t, unborn, "init", "-b", "main")
	sUnborn, err := svc.GetSummary(context.Background(), DiffQuery{Project: "unborn"}, DiffDeps{ReposRoot: unbornRoot})
	if err != nil || sUnborn.Available || sUnborn.UnavailableReason != "no-commits" {
		t.Fatalf("unborn repo = (%+v, %v), want no-commits", sUnborn, err)
	}
}

func TestDiffFilesSpecialCases(t *testing.T) {
	requireAttrSourceGit(t)
	reposRoot := t.TempDir()
	repo, _ := initTestRepo(t, reposRoot, "proj")

	// Seed base files for rename, typechange, and bad-source rename.
	writeFile(t, filepath.Join(repo, "oldname.txt"), "line1\nline2\n")
	writeFile(t, filepath.Join(repo, "typechange.txt"), "regular file content\n")
	writeFile(t, filepath.Join(repo, `bad\old.txt`), "bad source content\nline2\nline3\n")
	runGitSetup(t, repo, "add", ".")
	runGitSetup(t, repo, "commit", "-m", "seed special cases")

	runGitSetup(t, repo, "checkout", "-b", "feat/special")
	// 1. Renamed file.
	runGitSetup(t, repo, "mv", "oldname.txt", "newname.txt")
	writeFile(t, filepath.Join(repo, "newname.txt"), "line1\nline2\nline3\n")
	// 2. Literal pathspec metacharacter filename.
	writeFile(t, filepath.Join(repo, "src", "file[1].ts"), "export const x = 1;\n")
	// 3. Sensitive file (.env) and allowed template (.env.example).
	writeFile(t, filepath.Join(repo, ".env"), "SECRET=supersecret\n")
	writeFile(t, filepath.Join(repo, ".env.example"), "SECRET=\n")
	// 4. Binary file.
	writeFile(t, filepath.Join(repo, "bin.dat"), "abc\x00def")
	// 5. Regular file > 1 MiB.
	writeFile(t, filepath.Join(repo, "huge.txt"), strings.Repeat("a", (1<<20)+64))
	// 6. Regular-file -> symlink typechange (T).
	if err := os.Remove(filepath.Join(repo, "typechange.txt")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("/etc/passwd", filepath.Join(repo, "typechange.txt")); err != nil {
		t.Fatal(err)
	}
	// 7. Unsupported filename with literal backslash.
	writeFile(t, filepath.Join(repo, `bad\file.txt`), "nope\n")
	// 8. Rename from unsupported source to valid destination.
	runGitSetup(t, repo, "mv", `bad\old.txt`, "good.txt")

	runGitSetup(t, repo, "add", ".")

	// 9. Symlink blob with invalid UTF-8 bytes, oversized symlink blob (> 1 MiB), and gitlink (160000) directly in index.
	badUtf8Oid := runGitSetupStdin(t, repo, []byte{0xff, 0xfe, 'a', 'b'}, "hash-object", "-w", "--stdin")
	runGitSetup(t, repo, "update-index", "--add", "--cacheinfo", "120000,"+badUtf8Oid+",bad-utf8-link")
	hugeLinkOid := runGitSetupStdin(t, repo, bytes.Repeat([]byte("x"), (1<<20)+16), "hash-object", "-w", "--stdin")
	runGitSetup(t, repo, "update-index", "--add", "--cacheinfo", "120000,"+hugeLinkOid+",huge-link")
	parentCommit := runGitSetup(t, repo, "rev-parse", "HEAD")
	runGitSetup(t, repo, "update-index", "--add", "--cacheinfo", "160000,"+parentCommit+",nested-submod")

	runGitSetup(t, repo, "commit", "-m", "special cases")

	ir := &interceptRunner{base: host.ExecRunner{}}
	svc := NewDiffService(ir)
	deps := DiffDeps{ReposRoot: reposRoot}
	q := DiffQuery{Project: "proj", Branch: "feat/special"}

	summary, err := svc.GetSummary(context.Background(), q, deps)
	if err != nil || !summary.Available {
		t.Fatalf("GetSummary failed: (%+v, %v)", summary, err)
	}

	byPath := make(map[string]DiffFileEntry, len(summary.Files))
	for _, f := range summary.Files {
		byPath[f.Path] = f
	}

	// Submodule/gitlink entry is omitted by --ignore-submodules=all.
	if _, ok := byPath["nested-submod"]; ok {
		t.Fatalf("gitlink nested-submod must be omitted by --ignore-submodules=all")
	}

	// Sensitive .env has counts suppressed to 0 before totals; .env.example is not sensitive.
	if envEntry, ok := byPath[".env"]; !ok || !envEntry.Sensitive || envEntry.Added != 0 || envEntry.Deleted != 0 {
		t.Fatalf("unexpected .env entry: %+v", envEntry)
	}
	if exEntry, ok := byPath[".env.example"]; !ok || exEntry.Sensitive || exEntry.Added != 1 {
		t.Fatalf("unexpected .env.example entry: %+v", exEntry)
	}
	// Typechange maps to "modified".
	if tcEntry, ok := byPath["typechange.txt"]; !ok || tcEntry.Status != "modified" {
		t.Fatalf("unexpected typechange entry: %+v", tcEntry)
	}
	// Unsupported filename and rename from unsupported source both marked unsupportedPath with zero counts.
	if badEntry, ok := byPath[`bad\file.txt`]; !ok || !badEntry.UnsupportedPath || badEntry.Added != 0 {
		t.Fatalf("unexpected bad\\file.txt entry: %+v", badEntry)
	}
	if goodEntry, ok := byPath["good.txt"]; !ok || !goodEntry.UnsupportedPath || goodEntry.Added != 0 {
		t.Fatalf("rename from unsupported source must mark unsupportedPath=true: %+v", goodEntry)
	}

	// Fetch renamed file.
	renFile, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: "newname.txt"}, deps)
	if err != nil || renFile.Status != "renamed" || renFile.OldPath != "oldname.txt" || !strings.Contains(renFile.Original, "line2") || !strings.Contains(renFile.Modified, "line3") {
		t.Fatalf("renamed file = (%+v, %v)", renFile, err)
	}
	// Fetch literal pathspec metacharacter file.
	litFile, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: "src/file[1].ts"}, deps)
	if err != nil || !strings.Contains(litFile.Modified, "export const x = 1;") {
		t.Fatalf("literal pathspec file = (%+v, %v)", litFile, err)
	}
	// Sensitive file short-circuits BEFORE ls-tree / cat-file.
	var sawBlobRead bool
	ir.intercept = func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
		for i, a := range cmd.Args {
			if a == "ls-tree" || (a == "cat-file" && i+1 < len(cmd.Args) && cmd.Args[i+1] == "blob") {
				sawBlobRead = true
			}
		}
		return host.CommandResult{}, nil, false
	}
	envFile, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: ".env"}, deps)
	ir.intercept = nil
	if err != nil || !envFile.Sensitive || envFile.Original != "" || envFile.Modified != "" || sawBlobRead {
		t.Fatalf("sensitive file = (%+v, %v, sawBlobRead=%v)", envFile, err, sawBlobRead)
	}
	// Binary file.
	binFile, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: "bin.dat"}, deps)
	if err != nil || !binFile.Binary || binFile.Modified != "" {
		t.Fatalf("binary file = (%+v, %v)", binFile, err)
	}
	// Huge regular file -> tooLarge.
	hugeFile, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: "huge.txt"}, deps)
	if err != nil || !hugeFile.TooLarge || hugeFile.Modified != "" {
		t.Fatalf("huge file = (%+v, %v)", hugeFile, err)
	}
	// Typechange regular -> symlink: returns literal target text (never /etc/passwd contents) and symlink=true.
	tcFile, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: "typechange.txt"}, deps)
	if err != nil || !tcFile.Symlink || tcFile.Status != "modified" || tcFile.Modified != "/etc/passwd" || !strings.Contains(tcFile.Original, "regular file") {
		t.Fatalf("typechange file = (%+v, %v)", tcFile, err)
	}
	// Symlink with invalid UTF-8 -> binary: true, symlink: true.
	badUtf8Link, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: "bad-utf8-link"}, deps)
	if err != nil || !badUtf8Link.Binary || !badUtf8Link.Symlink || badUtf8Link.Modified != "" {
		t.Fatalf("bad-utf8 symlink = (%+v, %v)", badUtf8Link, err)
	}
	// Oversized symlink -> tooLarge: true, symlink: true.
	hugeLink, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: "huge-link"}, deps)
	if err != nil || !hugeLink.TooLarge || !hugeLink.Symlink || hugeLink.Modified != "" {
		t.Fatalf("huge symlink = (%+v, %v)", hugeLink, err)
	}
	// Unsupported destination / unsupported source rename / traversal / path outside diff -> invalid-params.
	for _, p := range []string{`bad\file.txt`, "good.txt", "../README.md", "README.md"} {
		if _, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: p}, deps); err == nil || err.Error() != "invalid-params" {
			t.Fatalf("path %q err = %v, want invalid-params", p, err)
		}
	}
	// Defensive ls-tree mode 160000 check returns unsupported-file-mode before cat-file.
	ir.intercept = func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
		for _, a := range cmd.Args {
			if a == "ls-tree" {
				return host.CommandResult{Stdout: "160000 commit " + strings.Repeat("a", 40) + "       -\t.env.example\x00"}, nil, true
			}
		}
		return host.CommandResult{}, nil, false
	}
	if _, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: ".env.example"}, deps); err == nil || err.Error() != "unsupported-file-mode" {
		t.Fatalf("gitlink ls-tree err = %v, want unsupported-file-mode", err)
	}
	ir.intercept = nil

	// Simulated cat-file ErrOutputCapExceeded -> tooLarge: true (never endpoint error).
	ir.intercept = func(_ context.Context, cmd host.Command) (host.CommandResult, error, bool) {
		for i, a := range cmd.Args {
			if a == "cat-file" && i+1 < len(cmd.Args) && cmd.Args[i+1] == "blob" {
				return host.CommandResult{}, host.ErrOutputCapExceeded, true
			}
		}
		return host.CommandResult{}, nil, false
	}
	ovfFile, err := svc.GetFile(context.Background(), DiffFileQuery{DiffQuery: q, Path: ".env.example"}, deps)
	ir.intercept = nil
	if err != nil || !ovfFile.TooLarge || ovfFile.Modified != "" {
		t.Fatalf("cat-file overflow = (%+v, %v), want tooLarge", ovfFile, err)
	}
}

func TestDiffRenameLimitPinnedAgainstRepoConfig(t *testing.T) {
	requireAttrSourceGit(t)
	reposRoot := t.TempDir()
	repo, _ := initTestRepo(t, reposRoot, "proj")

	baseLines := "l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8\nl9\nl10\n"
	writeFile(t, filepath.Join(repo, "alpha_old.txt"), "alpha\n"+baseLines)
	writeFile(t, filepath.Join(repo, "beta_old.txt"), "beta\n"+baseLines)
	runGitSetup(t, repo, "add", ".")
	runGitSetup(t, repo, "commit", "-m", "seed rename candidates")

	runGitSetup(t, repo, "checkout", "-b", "feat/rename-limit")
	runGitSetup(t, repo, "mv", "alpha_old.txt", "alpha_new.txt")
	runGitSetup(t, repo, "mv", "beta_old.txt", "beta_new.txt")
	writeFile(t, filepath.Join(repo, "alpha_new.txt"), "alpha\n"+baseLines+"changed-alpha\n")
	writeFile(t, filepath.Join(repo, "beta_new.txt"), "beta\n"+baseLines+"changed-beta\n")
	runGitSetup(t, repo, "add", ".")
	runGitSetup(t, repo, "commit", "-m", "inexact renames")

	// Repo-local diff.renameLimit = 1 would suppress inexact rename detection when >1 candidate exists.
	runGitSetup(t, repo, "config", "diff.renameLimit", "1")

	svc := NewDiffService(host.ExecRunner{})
	deps := DiffDeps{ReposRoot: reposRoot}
	q := DiffQuery{Project: "proj", Branch: "feat/rename-limit"}

	summary, err := svc.GetSummary(context.Background(), q, deps)
	if err != nil || !summary.Available {
		t.Fatalf("GetSummary failed: (%+v, %v)", summary, err)
	}
	byPath := make(map[string]DiffFileEntry, len(summary.Files))
	for _, f := range summary.Files {
		byPath[f.Path] = f
	}
	if a, ok := byPath["alpha_new.txt"]; !ok || a.Status != "renamed" || a.OldPath != "alpha_old.txt" {
		t.Fatalf("alpha_new.txt = (%+v, %v), want status=renamed oldPath=alpha_old.txt", a, ok)
	}
	if b, ok := byPath["beta_new.txt"]; !ok || b.Status != "renamed" || b.OldPath != "beta_old.txt" {
		t.Fatalf("beta_new.txt = (%+v, %v), want status=renamed oldPath=beta_old.txt", b, ok)
	}

	alphaFile, err := svc.GetFile(context.Background(), DiffFileQuery{
		DiffQuery: q,
		Path:      "alpha_new.txt",
		BaseSHA:   summary.BaseSHA,
		HeadSHA:   summary.HeadSHA,
	}, deps)
	if err != nil || alphaFile.Status != "renamed" || alphaFile.OldPath != "alpha_old.txt" || !strings.Contains(alphaFile.Modified, "changed-alpha") {
		t.Fatalf("alpha_new.txt GetFile = (%+v, %v)", alphaFile, err)
	}
}
