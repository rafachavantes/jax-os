package executions

import (
	"context"
	"os"
	"path/filepath"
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
