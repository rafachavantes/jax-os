package executions

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/rafachavantes/jax-os/internal/host"
)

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
