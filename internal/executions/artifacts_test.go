package executions

import (
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func artifactFixture(t *testing.T) (root, project, runID string) {
	t.Helper()
	root = t.TempDir()
	project = filepath.Join(root, "proj")
	runID = "111111111111"
	writeFile(t, filepath.Join(project, ".jax-os", "status.md"), "---\nproject: proj\nstage: build\n---\n\n## Now\nx\n")
	manifest := `{"run_id":"111111111111","project":"proj","repo":"` + project + `","kind":"build","role":"builder","branch":"feat/x"}`
	writeFile(t, filepath.Join(project, ".local", "runs", runID, "manifest.json"), manifest)
	writeFile(t, filepath.Join(project, ".local", "reports", runID+".md"), "report")
	writeFile(t, filepath.Join(project, ".local", "reports", runID+".tests.txt"), "tests")
	return root, project, runID
}

func artifactDeps(root string) ArtifactDeps {
	return ArtifactDeps{
		ReposRoot: root,
		Now:       time.Now,
		GitProbe:  defaultGitProbe,
	}
}

func TestInspectArtifactsManifestAndReports(t *testing.T) {
	root, _, runID := artifactFixture(t)
	rows := []struct{ Destination, RunID string }{{"proj", runID}}
	facts, internal := InspectArtifactsDetailed(context.Background(), rows, artifactDeps(root))
	if len(facts) != 1 {
		t.Fatalf("unexpected facts %+v", facts)
	}
	fact := facts[0]
	if fact.Report == nil || fact.Tests == nil || fact.Branch == nil || *fact.Branch != "feat/x" {
		t.Fatalf("unexpected fact %+v", fact)
	}
	if internal[ArtifactKey("proj", runID)].ManifestPath == nil {
		t.Fatalf("expected manifest path")
	}
}

func TestInspectArtifactsRejectsSymlinkedReports(t *testing.T) {
	root, project, runID := artifactFixture(t)
	outside := t.TempDir()
	if err := os.RemoveAll(filepath.Join(project, ".local", "reports")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(project, ".local", "reports")); err != nil {
		t.Fatal(err)
	}
	facts, _ := InspectArtifactsDetailed(context.Background(),
		[]struct{ Destination, RunID string }{{"proj", runID}}, artifactDeps(root))
	if facts[0].Report != nil || facts[0].Tests != nil {
		t.Fatalf("symlinked reports must not link: %+v", facts[0])
	}
}

func TestInspectArtifactsRejectsParentSymlinkAtRunDir(t *testing.T) {
	root, project, runID := artifactFixture(t)
	outside := t.TempDir()
	manifest := `{"run_id":"` + runID + `","project":"proj","repo":"` + project + `","kind":"build","role":"builder","branch":"feat/escaped"}`
	writeFile(t, filepath.Join(outside, "manifest.json"), manifest)
	runDir := filepath.Join(project, ".local", "runs", runID)
	if err := os.RemoveAll(runDir); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, runDir); err != nil {
		t.Fatal(err)
	}
	facts, internal := InspectArtifactsDetailed(context.Background(),
		[]struct{ Destination, RunID string }{{"proj", runID}}, artifactDeps(root))
	if facts[0].Branch != nil {
		t.Fatalf("outside-root symlinked .local/runs/<id> must not be read, got branch %q", *facts[0].Branch)
	}
	if internal[ArtifactKey("proj", runID)].ManifestPath != nil {
		t.Fatalf("expected nil ManifestPath on parent symlink escape, got %q", *internal[ArtifactKey("proj", runID)].ManifestPath)
	}
	foundMissing := false
	for _, w := range facts[0].Warnings {
		if w == "manifest-missing" {
			foundMissing = true
		}
	}
	if !foundMissing {
		t.Fatalf("expected manifest-missing warning, got %+v", facts[0].Warnings)
	}
}

func TestInspectArtifactsManifestMismatch(t *testing.T) {
	root, project, runID := artifactFixture(t)
	manifest := `{"run_id":"111111111111","project":"other","repo":"` + project + `","kind":"build","role":"builder"}`
	writeFile(t, filepath.Join(project, ".local", "runs", runID, "manifest.json"), manifest)
	facts, internal := InspectArtifactsDetailed(context.Background(),
		[]struct{ Destination, RunID string }{{"proj", runID}}, artifactDeps(root))
	found := false
	for _, warning := range facts[0].Warnings {
		if warning == "manifest-invalid" {
			found = true
		}
	}
	if !found || internal[ArtifactKey("proj", runID)].ManifestPath != nil {
		t.Fatalf("expected manifest-invalid, got %+v", facts[0])
	}
}

func TestInspectArtifactsAmbiguousRoot(t *testing.T) {
	root := t.TempDir()
	runID := "111111111111"
	for _, parent := range []string{"a", "b"} {
		project := filepath.Join(root, parent, "proj")
		writeFile(t, filepath.Join(project, ".jax-os", "status.md"), "---\nproject: proj\nstage: build\n---\n")
	}
	facts, _ := InspectArtifactsDetailed(context.Background(),
		[]struct{ Destination, RunID string }{{"proj", runID}}, ArtifactDeps{ReposRoot: root, Now: time.Now})
	if len(facts[0].Warnings) != 1 || facts[0].Warnings[0] != "root-unavailable" {
		t.Fatalf("expected root-unavailable, got %+v", facts[0])
	}
}

func TestInspectArtifactsRespectsGitTimeoutAndSharedDeadline(t *testing.T) {
	root, project, runID := artifactFixture(t)
	wt := filepath.Join(root, "proj-wt")
	writeFile(t, filepath.Join(wt, ".keep"), "")
	manifest := `{"run_id":"` + runID + `","project":"proj","repo":"` + project + `","worktree":"` + wt + `","kind":"build","role":"builder","branch":"feat/x"}`
	writeFile(t, filepath.Join(project, ".local", "runs", runID, "manifest.json"), manifest)
	// Remove control reports so worktree probe is exercised.
	_ = os.Remove(filepath.Join(project, ".local", "reports", runID+".md"))

	unblock := make(chan struct{})
	defer close(unblock)
	budget := NewInspectionBudget(4, 500*time.Millisecond, time.Now)
	deps := ArtifactDeps{
		ReposRoot:  root,
		Now:        time.Now,
		Budget:     budget,
		FsTimeout:  200 * time.Millisecond,
		GitTimeout: 35 * time.Millisecond,
		GitProbe: func(context.Context, []string, string) (string, bool) {
			<-unblock
			return "", false
		},
	}
	start := time.Now()
	facts, _ := InspectArtifactsDetailed(context.Background(),
		[]struct{ Destination, RunID string }{{"proj", runID}}, deps)
	elapsed := time.Since(start)
	if elapsed > 200*time.Millisecond {
		t.Fatalf("git timeout not enforced through budget: elapsed=%v", elapsed)
	}
	foundWT := false
	for _, w := range facts[0].Warnings {
		if w == "worktree-unavailable" {
			foundWT = true
		}
	}
	if !foundWT {
		t.Fatalf("expected worktree-unavailable on git timeout, got %+v", facts[0].Warnings)
	}

	// Slow discovery realpath must honor DiscoveryTimeout.
	slowBudget := NewInspectionBudget(4, 2*time.Second, time.Now)
	slowStart := time.Now()
	slowFacts, _ := InspectArtifactsDetailed(context.Background(),
		[]struct{ Destination, RunID string }{{"proj", runID}}, ArtifactDeps{
			ReposRoot:        t.TempDir(),
			Now:              time.Now,
			Budget:           slowBudget,
			DiscoveryTimeout: 40 * time.Millisecond,
			FsTimeout:        200 * time.Millisecond,
			Realpath: func(string) (string, error) {
				<-unblock
				return "", nil
			},
		})
	if time.Since(slowStart) > 200*time.Millisecond {
		t.Fatalf("discovery timeout not enforced: elapsed=%v", time.Since(slowStart))
	}
	if len(slowFacts[0].Warnings) != 1 || slowFacts[0].Warnings[0] != "root-unavailable" {
		t.Fatalf("expected root-unavailable on discovery timeout, got %+v", slowFacts[0].Warnings)
	}
}

func TestInspectArtifactsRejectsFIFOWithoutBlocking(t *testing.T) {
	root, project, runID := artifactFixture(t)
	manifestPath := filepath.Join(project, ".local", "runs", runID, "manifest.json")
	reportPath := filepath.Join(project, ".local", "reports", runID+".md")
	if err := os.Remove(manifestPath); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(reportPath); err != nil {
		t.Fatal(err)
	}
	if err := unix.Mkfifo(manifestPath, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := unix.Mkfifo(reportPath, 0o600); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	facts, _ := InspectArtifactsDetailed(context.Background(),
		[]struct{ Destination, RunID string }{{"proj", runID}}, artifactDeps(root))
	if time.Since(start) > 500*time.Millisecond {
		t.Fatalf("FIFO artifact blocked open: %v", time.Since(start))
	}
	if facts[0].Report != nil || facts[0].Branch != nil {
		t.Fatalf("FIFO artifacts must be rejected, got %+v", facts[0])
	}
}

func TestParseManifestOptionalSHAs(t *testing.T) {
	base := strings.Repeat("a", 40)
	head := strings.Repeat("b", 40)

	// Legacy manifest without base_sha/head_sha remains valid.
	legacy := parseManifest(`{"run_id":"111111111111","project":"proj","repo":"/tmp/proj","kind":"build","role":"builder"}`)
	if legacy == nil || legacy.BaseSHA != nil || legacy.HeadSHA != nil {
		t.Fatalf("expected legacy manifest with nil SHAs, got %+v", legacy)
	}

	// Valid 40-char lowercase hex SHAs are parsed.
	withSHAs := parseManifest(`{"run_id":"111111111111","project":"proj","repo":"/tmp/proj","kind":"diff","role":"reviewer","base_sha":"` + base + `","head_sha":"` + head + `"}`)
	if withSHAs == nil || withSHAs.BaseSHA == nil || *withSHAs.BaseSHA != base || withSHAs.HeadSHA == nil || *withSHAs.HeadSHA != head {
		t.Fatalf("expected parsed SHAs, got %+v", withSHAs)
	}

	// Malformed optional SHAs stay nil without invalidating the manifest.
	badSHAs := parseManifest(`{"run_id":"111111111111","project":"proj","repo":"/tmp/proj","kind":"build","role":"builder","base_sha":"UPPERCASE","head_sha":"1234"}`)
	if badSHAs == nil || badSHAs.BaseSHA != nil || badSHAs.HeadSHA != nil {
		t.Fatalf("malformed optional SHAs should stay nil without rejecting manifest, got %+v", badSHAs)
	}
}

func TestReadBoundedFileInsideAllowMissing(t *testing.T) {
	root := t.TempDir()
	rootCanon, err := filepath.EvalSymlinks(root)
	if err != nil {
		t.Fatal(err)
	}
	outside := t.TempDir()
	writeFile(t, filepath.Join(outside, "secret.txt"), "secret")
	writeFile(t, filepath.Join(rootCanon, ".local", "runs", "111111111111", "manifest.json"), `{"ok":true}`)

	// Valid regular file.
	data, err := readBoundedFileInsideAllowMissing(rootCanon, []string{".local", "runs", "111111111111", "manifest.json"}, 64<<10)
	if err != nil || string(data) != `{"ok":true}` {
		t.Fatalf("valid file read = (%q, %v)", string(data), err)
	}

	// Missing intermediate directory returns os.ErrNotExist.
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{".local", "runs", "222222222222", "manifest.json"}, 64<<10); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing intermediate dir err = %v, want os.ErrNotExist", err)
	}

	// Missing leaf file in existing dir returns os.ErrNotExist.
	if err := os.MkdirAll(filepath.Join(rootCanon, ".local", "runs", "333333333333"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{".local", "runs", "333333333333", "manifest.json"}, 64<<10); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing leaf err = %v, want os.ErrNotExist", err)
	}

	// Symlinked intermediate directory (even pointing in-bounds or dangling) returns errOutsideRoot.
	if err := os.Symlink(outside, filepath.Join(rootCanon, ".local", "runs", "444444444444")); err != nil {
		t.Fatal(err)
	}
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{".local", "runs", "444444444444", "secret.txt"}, 64<<10); !errors.Is(err, errOutsideRoot) {
		t.Fatalf("symlink intermediate err = %v, want errOutsideRoot", err)
	}

	// Dangling symlink leaf returns errOutsideRoot (never os.ErrNotExist).
	if err := os.Symlink(filepath.Join(outside, "does-not-exist"), filepath.Join(rootCanon, ".local", "runs", "333333333333", "dangling.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{".local", "runs", "333333333333", "dangling.json"}, 64<<10); !errors.Is(err, errOutsideRoot) {
		t.Fatalf("dangling symlink err = %v, want errOutsideRoot", err)
	}

	// Symlinked leaf file returns errOutsideRoot.
	if err := os.Symlink(filepath.Join(outside, "secret.txt"), filepath.Join(rootCanon, ".local", "runs", "333333333333", "link.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{".local", "runs", "333333333333", "link.json"}, 64<<10); !errors.Is(err, errOutsideRoot) {
		t.Fatalf("symlink leaf err = %v, want errOutsideRoot", err)
	}
}

func TestDiscoverRootsWithUncertaintyPreservesUncertainLabels(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	writeFile(t, filepath.Join(outside, "status.md"), "---\nproject: badproj\nstage: build\n---\n")

	// Good project with .git directory.
	if err := os.MkdirAll(filepath.Join(root, "goodproj", ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	// Uncertain project: status.md symlinked outside reposRoot causes read failure -> uncertain[badproj]=true.
	if err := os.MkdirAll(filepath.Join(root, "badproj", ".jax-os"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(outside, "status.md"), filepath.Join(root, "badproj", ".jax-os", "status.md")); err != nil {
		t.Fatal(err)
	}

	budget := NewInspectionBudget(4, 2*time.Second, time.Now)
	deps := ArtifactDeps{ReposRoot: root, Now: time.Now}
	roots, uncertain, complete := discoverRootsWithUncertainty(root, budget, defaultScanLimits, deps)
	if !complete {
		t.Fatalf("expected complete=true")
	}
	if len(roots["goodproj"]) != 1 {
		t.Fatalf("expected goodproj discovered, got %+v", roots)
	}
	if _, ok := roots["badproj"]; ok {
		t.Fatalf("uncertain badproj must not be in roots: %+v", roots)
	}
	if !uncertain["badproj"] {
		t.Fatalf("expected uncertain[badproj]=true, got %+v", uncertain)
	}

	// Second call hits rootCache and must still return uncertain[badproj]=true.
	roots2, uncertain2, complete2 := discoverRootsWithUncertainty(root, budget, defaultScanLimits, deps)
	if !complete2 || len(roots2["goodproj"]) != 1 || !uncertain2["badproj"] {
		t.Fatalf("cached result lost uncertainty: roots=%+v uncertain=%+v complete=%v", roots2, uncertain2, complete2)
	}
}

func TestDiscoverRootsCountsProjectRootsNotSubfolders(t *testing.T) {
	root := t.TempDir()
	for _, repo := range []string{"repo-a", "repo-b"} {
		if err := os.MkdirAll(filepath.Join(root, repo, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
		for _, sub := range []string{"src", "cmd", "internal", "docs", "pkg", "node_modules", "dist"} {
			if err := os.MkdirAll(filepath.Join(root, repo, sub), 0o755); err != nil {
				t.Fatal(err)
			}
		}
	}
	limits := scanLimits{MaxEntries: 1000, MaxCandidates: 3, MaxDepth: 2}
	budget := NewInspectionBudget(4, 2*time.Second, time.Now)
	roots, _, complete := discoverRootsWithUncertainty(root, budget, limits, ArtifactDeps{ReposRoot: root, Now: time.Now})
	if !complete || len(roots["repo-a"]) != 1 || len(roots["repo-b"]) != 1 {
		t.Fatalf("expected complete discovery despite >MaxCandidates subfolders: complete=%v roots=%+v", complete, roots)
	}

	overflowRoot := t.TempDir()
	for _, repo := range []string{"r1", "r2", "r3", "r4"} {
		if err := os.MkdirAll(filepath.Join(overflowRoot, repo, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	_, _, overComplete := discoverRootsWithUncertainty(overflowRoot, NewInspectionBudget(4, 2*time.Second, time.Now), limits, ArtifactDeps{ReposRoot: overflowRoot, Now: time.Now})
	if overComplete {
		t.Fatalf("expected complete=false when actual project roots exceed MaxCandidates")
	}
}

func TestReadBoundedFileSentinelErrors(t *testing.T) {
	root := t.TempDir()
	rootCanon, err := filepath.EvalSymlinks(root)
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(rootCanon, "big.json"), strings.Repeat("a", 128))
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{"big.json"}, 64); !errors.Is(err, errFileTooLarge) {
		t.Fatalf("oversized err = %v, want errFileTooLarge", err)
	}
	writeFile(t, filepath.Join(rootCanon, "notdir"), "x")
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{"notdir", "leaf.json"}, 64); !errors.Is(err, errNotDirectory) {
		t.Fatalf("notdir err = %v, want errNotDirectory", err)
	}
	if err := os.Mkdir(filepath.Join(rootCanon, "adir"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{"adir"}, 64); !errors.Is(err, errNotRegularFile) {
		t.Fatalf("dir leaf err = %v, want errNotRegularFile", err)
	}
	fifo := filepath.Join(rootCanon, "pipe.json")
	if err := unix.Mkfifo(fifo, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{"pipe.json"}, 64); !errors.Is(err, errNotRegularFile) {
		t.Fatalf("fifo err = %v, want errNotRegularFile", err)
	}
	sock := filepath.Join(rootCanon, "sock.json")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{"sock.json"}, 64); !errors.Is(err, errNotRegularFile) {
		t.Fatalf("socket err = %v, want errNotRegularFile", err)
	}
	link := filepath.Join(rootCanon, "link.json")
	if err := os.Symlink(filepath.Join(rootCanon, "big.json"), link); err != nil {
		t.Fatal(err)
	}
	if _, err := readBoundedFileInsideAllowMissing(rootCanon, []string{"link.json"}, 64); !errors.Is(err, errOutsideRoot) {
		t.Fatalf("symlink err = %v, want errOutsideRoot", err)
	}
}

func TestParseManifestOptionalMetadata(t *testing.T) {
	raw := `{
		"run_id":"111111111111",
		"project":"demo",
		"repo":"/tmp/demo",
		"kind":"build",
		"role":"builder",
		"runtime":"opencode-builder",
		"model":"openai/gpt-5",
		"phase":"slice-2",
		"dispatch_start":"2026-12-10T10:00:00Z",
		"session":"jax-build-111111111111"
	}`
	m := parseManifest(raw)
	if m == nil {
		t.Fatal("parseManifest returned nil")
	}
	if m.Runtime == nil || *m.Runtime != "opencode-builder" ||
		m.Model == nil || *m.Model != "openai/gpt-5" ||
		m.Phase == nil || *m.Phase != "slice-2" ||
		m.DispatchStart == nil || *m.DispatchStart != "2026-12-10T10:00:00Z" ||
		m.Session == nil || *m.Session != "jax-build-111111111111" {
		t.Fatalf("unexpected optional fields: %+v", m)
	}
	badSession := `{"run_id":"111111111111","project":"demo","repo":"/tmp/demo","kind":"spec","role":"reviewer","session":"bad\nsess"}`
	m2 := parseManifest(badSession)
	if m2 == nil || m2.Session != nil {
		t.Fatalf("expected nil Session for control rune, got %+v", m2)
	}
}
