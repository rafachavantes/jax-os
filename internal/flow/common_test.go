package flow

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"github.com/rafachavantes/jax-os/internal/core"
)

func testEnv(t *testing.T) (*Env, *bytes.Buffer, *bytes.Buffer) {
	t.Helper()
	root := t.TempDir()
	var out, errb bytes.Buffer
	e := &Env{
		LookupEnv:     func(string) string { return "" },
		Run:           defaultRun,
		Now:           func() time.Time { return time.Date(2026, 12, 4, 12, 0, 0, 0, time.FixedZone("-03", -3*3600)) },
		Sleep:         func(time.Duration) {},
		Stdout:        &out,
		Stderr:        &errb,
		UserHome:      root,
		JaxosHome:     filepath.Join(root, ".jax-os"),
		AllowlistRoot: root,
		DBPath:        filepath.Join(root, ".jax-os", "jaxos.db"),
		APIBaseURL:    "http://127.0.0.1:3100",
		EventsURL:     "http://127.0.0.1:3100/api/workflow/events",
		CallbacksRoot: filepath.Join(root, ".jax-os", "callbacks"),
		ReadSettings: func() (core.GeneralSettings, error) {
			return core.GeneralSettings{ReposRoot: root}, nil
		},
		Which:      func(string) string { return "" },
		WaitPoll:   time.Millisecond,
		CancelWait: 20 * time.Millisecond,
		CancelPoll: time.Millisecond,
	}
	return e, &out, &errb
}

func TestResolveCallerDetection(t *testing.T) {
	cases := []struct {
		name string
		env  map[string]string
		from string
		want string
		code string
	}{
		{"flag wins", map[string]string{"CLAUDECODE": "1"}, "codex", "codex", ""},
		{"claude", map[string]string{"CLAUDECODE": "1"}, "", "claude", ""},
		{"codex", map[string]string{"CODEX_THREAD_ID": "x"}, "", "codex", ""},
		{"agy agent", map[string]string{"ANTIGRAVITY_AGENT": "1"}, "", "agy", ""},
		{"ambiguous", map[string]string{"CLAUDECODE": "1", "CODEX_THREAD_ID": "x"}, "", "", "caller-unknown"},
		{"none", map[string]string{}, "", "", "caller-unknown"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ResolveCaller(func(k string) string { return tc.env[k] }, tc.from)
			if tc.code != "" {
				r, ok := asRefusal(err)
				if !ok || r.Code != tc.code {
					t.Fatalf("err = %v, want refusal %q", err, tc.code)
				}
				return
			}
			if err != nil || got != tc.want {
				t.Fatalf("got %q, %v; want %q", got, err, tc.want)
			}
		})
	}
}

func TestRequireCallerSession(t *testing.T) {
	if _, err := RequireCallerSession(func(string) string { return "" }, "claude"); err == nil {
		t.Fatal("missing session accepted")
	} else if r, _ := asRefusal(err); r.Code != "caller-session-missing" {
		t.Fatalf("code = %s", r.Code)
	}
	if _, err := RequireCallerSession(func(k string) string {
		if k == "ANTIGRAVITY_CONVERSATION_ID" {
			return "not-a-uuid"
		}
		return ""
	}, "agy"); err == nil {
		t.Fatal("invalid agy uuid accepted")
	} else if r, _ := asRefusal(err); r.Code != "caller-session-invalid" {
		t.Fatalf("code = %s", r.Code)
	}
	valid := "00000000-0000-4000-8000-000000000001"
	got, err := RequireCallerSession(func(k string) string {
		if k == "ANTIGRAVITY_CONVERSATION_ID" {
			return valid
		}
		return ""
	}, "agy")
	if err != nil || got != valid {
		t.Fatalf("got %q, %v", got, err)
	}
}

func TestCheckHubCaps(t *testing.T) {
	err := CheckHubCaps(map[string]any{"verify": strings.Repeat("x", 501)})
	r, ok := asRefusal(err)
	if !ok || r.Code != "verify-too-long (501 > 500)" || !strings.Contains(r.Hint, "package.json") {
		t.Fatalf("err = %#v", err)
	}
	if _, ok := asRefusal(CheckHubCaps(map[string]any{"verify": "ok"})); ok {
		t.Fatal("under-cap refused")
	}
	// UTF-16: each emoji is two code units.
	emoji := strings.Repeat("🦊", 251)
	if _, ok := asRefusal(CheckHubCaps(map[string]any{"verify": emoji})); !ok {
		t.Fatal("utf-16 cap not enforced")
	}
}

func TestSlugifyProject(t *testing.T) {
	cases := map[string]string{
		"My Repo!!":             "my-repo",
		"---":                   "repo",
		strings.Repeat("a", 50): strings.Repeat("a", 40),
	}
	for in, want := range cases {
		if got := SlugifyProject(in); got != want {
			t.Fatalf("SlugifyProject(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestSessionNameAndCallbackLine(t *testing.T) {
	if SessionName("p", "builder", "abc") != "jax-p-builder-abc" {
		t.Fatal("session name")
	}
	stage := "verify"
	diag := "boom"
	status := "missing"
	report := "/r/x.md"
	line := FormatCallbackLine("build", "abc", "failure", &stage, &diag, &status, &report, true, "codex off")
	want := "[JAXFLOW] build abc finished — failure · verify — boom [report missing] — /r/x.md · ledger pending (fallback: codex off)"
	if line != want {
		t.Fatalf("line = %q", line)
	}
}

func writeStatus(t *testing.T, dir, body string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, ".jax-os"), 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, ".jax-os", "status.md")
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestUpdateStatusMDPreservesUnmanagedAndReplacesNow(t *testing.T) {
	e, out, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	path := writeStatus(t, repo, "---\r\nproject: Card\r\nstage: spec\r\nflag: hot\r\nupdated: 2026-12-01T10:00:00-03:00\r\n---\r\n\r\n## Now\r\nold text\r\nwith two lines\r\n\r\n## Later\r\nkeep me\r\n")
	UpdateStatusMD(e, StatusManifest{
		Repo: repo, Kind: "build", Runtime: "claude", Branch: "feat/x",
		DispatchStart: time.Date(2026, 12, 1, 11, 0, 0, 0, time.FixedZone("-03", -3*3600)),
		WorkerSummary: "new summary",
	})
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	got := string(data)
	for _, want := range []string{
		"project: Card\r\n", "flag: hot\r\n", "stage: build\r\n", "builder: claude\n",
		"branch: feat/x\n", "updated: 2026-12-04T12:00:00-03:00\r\n",
		"## Now\r\nnew summary\n", "## Later\r\nkeep me\r\n",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("missing %q in:\n%s", want, got)
		}
	}
	if strings.Contains(got, "old text") {
		t.Fatal("old Now not replaced")
	}
	if !strings.Contains(out.String(), "") {
		t.Fatal("unreachable")
	}
}

func TestUpdateStatusMDStaleSkip(t *testing.T) {
	e, _, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	original := "---\nproject: P\nstage: spec\nupdated: 2026-12-05T10:00:00-03:00\n---\n\n## Now\nnewer\n"
	path := writeStatus(t, repo, original)
	UpdateStatusMD(e, StatusManifest{
		Repo: repo, Kind: "build", Branch: "b",
		DispatchStart: time.Date(2026, 12, 4, 12, 0, 0, 0, time.FixedZone("-03", -3*3600)),
		WorkerSummary: "must not win",
	})
	data, _ := os.ReadFile(path)
	if string(data) != original {
		t.Fatalf("stale write happened:\n%s", data)
	}
}

func TestUpdateStatusMDRefusesSymlinks(t *testing.T) {
	e, _, _ := testEnv(t)
	outside := t.TempDir()
	outsideStatus := filepath.Join(outside, "status.md")
	if err := os.WriteFile(outsideStatus, []byte("do not touch"), 0o644); err != nil {
		t.Fatal(err)
	}

	repoA := filepath.Join(e.AllowlistRoot, "repo-a")
	if err := os.MkdirAll(repoA, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(repoA, ".jax-os")); err != nil {
		t.Fatal(err)
	}
	UpdateStatusMD(e, StatusManifest{Repo: repoA, Kind: "build", Branch: "b", WorkerSummary: "x"})
	if data, _ := os.ReadFile(outsideStatus); string(data) != "do not touch" {
		t.Fatalf("symlinked .jax-os was written: %s", data)
	}

	repoB := filepath.Join(e.AllowlistRoot, "repo-b")
	if err := os.MkdirAll(filepath.Join(repoB, ".jax-os"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outsideStatus, filepath.Join(repoB, ".jax-os", "status.md")); err != nil {
		t.Fatal(err)
	}
	UpdateStatusMD(e, StatusManifest{Repo: repoB, Kind: "build", Branch: "b", WorkerSummary: "y"})
	if data, _ := os.ReadFile(outsideStatus); string(data) != "do not touch" {
		t.Fatalf("symlinked status.md was written: %s", data)
	}
}

func TestUpdateStatusMDSkipsFIFO(t *testing.T) {
	e, out, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "repo-fifo")
	statusDir := filepath.Join(repo, ".jax-os")
	if err := os.MkdirAll(statusDir, 0o755); err != nil {
		t.Fatal(err)
	}
	fifoPath := filepath.Join(statusDir, "status.md")
	if err := unix.Mkfifo(fifoPath, 0o600); err != nil {
		t.Fatal(err)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		UpdateStatusMD(e, StatusManifest{Repo: repo, Kind: "build", Branch: "feat/fifo", WorkerSummary: "should skip"})
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("UpdateStatusMD blocked on FIFO status.md")
	}

	info, err := os.Lstat(fifoPath)
	if err != nil {
		t.Fatalf("FIFO missing after UpdateStatusMD: %v", err)
	}
	if info.Mode()&os.ModeNamedPipe == 0 {
		t.Fatalf("status.md mode = %v, expected FIFO to remain untouched", info.Mode())
	}
	if !strings.Contains(out.String(), "status.md: skipped") {
		t.Fatalf("expected skip notice, got %q", out.String())
	}
	lockPath := filepath.Join(repo, ".local", "runs", "locks", "status.lock")
	claim, err := configedit.ClaimLock(lockPath)
	if err != nil {
		t.Fatalf("status.lock was not released: %v", err)
	}
	_ = claim.Close()
}

func TestUpdateStatusMDConcurrentReadersNeverSeePartialFile(t *testing.T) {
	e, _, _ := testEnv(t)
	repo := filepath.Join(e.AllowlistRoot, "repo")
	writeStatus(t, repo, "---\nproject: P\nstage: spec\nupdated: 2026-01-01T00:00:00-03:00\n---\n\n## Now\nstart\n")
	path := filepath.Join(repo, ".jax-os", "status.md")

	stop := make(chan struct{})
	var wg sync.WaitGroup
	var bad error
	var mu sync.Mutex
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
			}
			data, err := os.ReadFile(path)
			if err != nil {
				mu.Lock()
				bad = err
				mu.Unlock()
				return
			}
			if len(data) == 0 || !bytes.HasPrefix(data, []byte("---\n")) || !bytes.Contains(data, []byte("\n## Now\n")) {
				mu.Lock()
				bad = &partialFileError{data: string(data)}
				mu.Unlock()
				return
			}
		}
	}()
	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.FixedZone("-03", -3*3600))
	for i := 0; i < 100; i++ {
		UpdateStatusMD(e, StatusManifest{
			Repo: repo, Kind: "build", Branch: "feat/x",
			DispatchStart: base.Add(time.Duration(i+1) * time.Second),
			WorkerSummary: "summary",
		})
	}
	close(stop)
	wg.Wait()
	if bad != nil {
		t.Fatalf("reader saw a partial file: %v", bad)
	}
}

type partialFileError struct{ data string }

func (p *partialFileError) Error() string { return "partial status.md: " + p.data }
