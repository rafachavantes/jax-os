package integrations

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/rafachavantes/jax-os/internal/host"
)

func TestParseGitHubRemote(t *testing.T) {
	ok := map[string][2]string{
		"git@github.com:owner/repo.git":     {"owner", "repo"},
		"git@github.com:owner/repo":         {"owner", "repo"},
		"https://github.com/owner/repo.git": {"owner", "repo"},
		"https://github.com/owner/repo/":    {"owner", "repo"},
		"  git@github.com:o/r.git\n":        {"o", "r"},
	}
	for raw, want := range ok {
		owner, repo, parsed := ParseGitHubRemote(raw)
		if !parsed || owner != want[0] || repo != want[1] {
			t.Fatalf("%q -> %q %q %v", raw, owner, repo, parsed)
		}
	}
	for _, raw := range []string{
		"https://evilgithub.com/owner/repo",
		"git@github.com.evil:owner/repo.git",
		"git@gitlab.com:owner/repo.git",
		"ssh://git@github.com/owner/repo",
		"",
	} {
		if _, _, parsed := ParseGitHubRemote(raw); parsed {
			t.Fatalf("%q must not parse", raw)
		}
	}
}

func prRow(number int, rollup, extra string) string {
	return fmt.Sprintf(`{"number":%d,"title":"T","isDraft":false,"url":"u","statusCheckRollup":%s,"updatedAt":"t"%s}`, number, rollup, extra)
}

func TestParsePrListRollupMatrix(t *testing.T) {
	cases := []struct {
		name       string
		rollup     string
		want       CiState
		mergeReady bool
	}{
		{"empty", `[]`, CiNone, true},
		{"check pending null", `[{"__typename":"CheckRun","conclusion":null}]`, CiPending, false},
		{"check pending empty string", `[{"__typename":"CheckRun","status":"IN_PROGRESS","conclusion":""}]`, CiPending, false},
		{"check pending absent", `[{"__typename":"CheckRun"}]`, CiPending, false},
		{"check non-string conclusion failing", `[{"__typename":"CheckRun","conclusion":123}]`, CiFailing, false},
		{"check green", `[{"__typename":"CheckRun","conclusion":"SUCCESS"}]`, CiGreen, true},
		{"check neutral", `[{"__typename":"CheckRun","conclusion":"NEUTRAL"}]`, CiGreen, true},
		{"check failing", `[{"__typename":"CheckRun","conclusion":"FAILURE"}]`, CiFailing, false},
		{"check unknown value", `[{"__typename":"CheckRun","conclusion":"WEIRD"}]`, CiFailing, false},
		{"status green", `[{"__typename":"StatusContext","state":"SUCCESS"}]`, CiGreen, true},
		{"status pending", `[{"__typename":"StatusContext","state":"PENDING"}]`, CiPending, false},
		{"status expected", `[{"__typename":"StatusContext","state":"EXPECTED"}]`, CiPending, false},
		{"status failing", `[{"__typename":"StatusContext","state":"ERROR"}]`, CiFailing, false},
		{"unknown typename", `[{"__typename":"Mystery","conclusion":"SUCCESS"}]`, CiFailing, false},
		{"legacy conclusion", `[{"conclusion":"SUCCESS"}]`, CiGreen, true},
		{"legacy state", `[{"state":"SUCCESS"}]`, CiGreen, true},
		{"neither shape", `[{"foo":1}]`, CiFailing, false},
		{"null member", `[null]`, CiFailing, false},
		{"worst wins failing", `[{"__typename":"CheckRun","conclusion":"SUCCESS"},{"__typename":"StatusContext","state":"FAILURE"}]`, CiFailing, false},
		{"worst wins pending", `[{"conclusion":"SUCCESS"},{"state":"PENDING"}]`, CiPending, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			prs, _, err := ParsePrListJSON([]byte("[" + prRow(1, tc.rollup, "") + "]"))
			if err != nil {
				t.Fatal(err)
			}
			if len(prs) != 1 || prs[0].CiState != tc.want || prs[0].MergeReady != tc.mergeReady {
				t.Fatalf("pr = %+v", prs)
			}
		})
	}
}

func TestParsePrListDraftNeverMergeReady(t *testing.T) {
	row := `{"number":1,"title":"T","isDraft":true,"url":"u","statusCheckRollup":[],"updatedAt":"t"}`
	prs, _, err := ParsePrListJSON([]byte("[" + row + "]"))
	if err != nil {
		t.Fatal(err)
	}
	if prs[0].MergeReady {
		t.Fatal("draft must not be merge-ready")
	}
}

func TestParsePrListFallbacks(t *testing.T) {
	row := prRow(7, `[]`, `,"author":{"login":"  octo  "},"reviewDecision":"APPROVED","mergeStateStatus":"CLEAN"`)
	prs, _, err := ParsePrListJSON([]byte("[" + row + "]"))
	if err != nil {
		t.Fatal(err)
	}
	if prs[0].Author != "octo" || prs[0].ReviewDecision != "APPROVED" || prs[0].MergeStateStatus != "CLEAN" {
		t.Fatalf("pr = %+v", prs[0])
	}

	prs, _, err = ParsePrListJSON([]byte("[" + prRow(8, `[]`, `,"reviewDecision":"WAT","mergeStateStatus":"WAT"`) + "]"))
	if err != nil {
		t.Fatal(err)
	}
	if prs[0].Author != "unknown author" || prs[0].ReviewDecision != "unknown/not reported" || prs[0].MergeStateStatus != "unknown" {
		t.Fatalf("fallbacks = %+v", prs[0])
	}

	prs, _, err = ParsePrListJSON([]byte("[" + prRow(9, `[]`, `,"author":"  "`) + "]"))
	if err != nil {
		t.Fatal(err)
	}
	if prs[0].Author != "unknown author" {
		t.Fatalf("blank author = %q", prs[0].Author)
	}
}

func TestParsePrListMalformed(t *testing.T) {
	cases := map[string]string{
		"not array":        `{"number":1}`,
		"null":             `null`,
		"row not object":   `[null]`,
		"missing title":    `[{"number":1,"isDraft":false,"url":"u","statusCheckRollup":[],"updatedAt":"t"}]`,
		"non-int number":   `[{"number":1.5,"title":"T","isDraft":false,"url":"u","statusCheckRollup":[],"updatedAt":"t"}]`,
		"string number":    `[{"number":"1","title":"T","isDraft":false,"url":"u","statusCheckRollup":[],"updatedAt":"t"}]`,
		"rollup not array": `[{"number":1,"title":"T","isDraft":false,"url":"u","statusCheckRollup":{},"updatedAt":"t"}]`,
		"bad draft":        `[{"number":1,"title":"T","isDraft":"no","url":"u","statusCheckRollup":[],"updatedAt":"t"}]`,
	}
	for name, raw := range cases {
		t.Run(name, func(t *testing.T) {
			if _, _, err := ParsePrListJSON([]byte(raw)); err == nil {
				t.Fatal("expected an error")
			}
		})
	}
}

func TestParsePrListTruncatedAtFifty(t *testing.T) {
	rows := make([]string, 0, 50)
	for i := 1; i <= 49; i++ {
		rows = append(rows, prRow(i, `[]`, ""))
	}
	if _, truncated, err := ParsePrListJSON([]byte("[" + strings.Join(rows, ",") + "]")); err != nil || truncated {
		t.Fatalf("49 rows truncated = %v (%v)", truncated, err)
	}
	rows = append(rows, prRow(50, `[]`, ""))
	prs, truncated, err := ParsePrListJSON([]byte("[" + strings.Join(rows, ",") + "]"))
	if err != nil || !truncated || len(prs) != 50 {
		t.Fatalf("50 rows = len:%d truncated:%v err:%v", len(prs), truncated, err)
	}
}

func TestPrResultWireShape(t *testing.T) {
	okRaw, err := json.Marshal(prOK(nil, false))
	if err != nil {
		t.Fatal(err)
	}
	if string(okRaw) != `{"ok":true,"prs":[],"truncated":false}` {
		t.Fatalf("ok shape = %s", okRaw)
	}
	errRaw, err := json.Marshal(prFailure("boom"))
	if err != nil {
		t.Fatal(err)
	}
	if string(errRaw) != `{"ok":false,"error":"boom"}` {
		t.Fatalf("error shape = %s", errRaw)
	}
}

type fakeCmdRunner struct {
	mu      sync.Mutex
	calls   []host.Command
	respond func(cmd host.Command) (host.CommandResult, error)
}

func (f *fakeCmdRunner) Run(_ context.Context, cmd host.Command) (host.CommandResult, error) {
	f.mu.Lock()
	f.calls = append(f.calls, cmd)
	f.mu.Unlock()
	return f.respond(cmd)
}

func (f *fakeCmdRunner) callsNamed(name string) []host.Command {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]host.Command, 0)
	for _, c := range f.calls {
		if c.Name == name {
			out = append(out, c)
		}
	}
	return out
}

func containsArg(args []string, want string) bool {
	for _, arg := range args {
		if arg == want {
			return true
		}
	}
	return false
}

func TestGetPrsForProjectsMineMemoizesViewerAndUsesProjectPath(t *testing.T) {
	runner := &fakeCmdRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		switch {
		case cmd.Name == "git":
			return host.CommandResult{Stdout: "git@github.com:owner/repo.git\n"}, nil
		case cmd.Name == "gh" && containsArg(cmd.Args, "api"):
			return host.CommandResult{Stdout: "viewer\n"}, nil
		case cmd.Name == "gh":
			return host.CommandResult{Stdout: `[]`}, nil
		}
		return host.CommandResult{}, errors.New("unexpected")
	}}
	root := "/repos"
	projects := []host.Project{
		{Dir: "alpha", Path: "parent/alpha"},
		{Dir: "beta"},
	}
	out := GetPrsForProjects(context.Background(), runner, root, projects, PrScopeMine)
	if len(out) != 2 {
		t.Fatalf("out = %+v", out)
	}
	for _, dir := range []string{"alpha", "beta"} {
		if !out[dir].OK || out[dir].Prs == nil || len(*out[dir].Prs) != 0 || out[dir].Truncated == nil || *out[dir].Truncated {
			t.Fatalf("%s = %+v", dir, out[dir])
		}
	}
	if got := len(runner.callsNamed("gh")); got != 3 {
		t.Fatalf("gh calls = %d", got)
	}
	apiCalls := 0
	for _, call := range runner.callsNamed("gh") {
		if containsArg(call.Args, "api") {
			apiCalls++
			continue
		}
		if !containsArg(call.Args, "--author") || !containsArg(call.Args, "viewer") {
			t.Fatalf("mine args = %v", call.Args)
		}
	}
	if apiCalls != 1 {
		t.Fatalf("viewer memoization = %d", apiCalls)
	}
	gitCalls := runner.callsNamed("git")
	var dirs []string
	for _, call := range gitCalls {
		if len(call.Args) >= 3 {
			dirs = append(dirs, call.Args[1])
		}
	}
	wantAlpha := filepath.Join(root, "parent/alpha")
	wantBeta := filepath.Join(root, "beta")
	if !containsArg(dirs, wantAlpha) || !containsArg(dirs, wantBeta) {
		t.Fatalf("git dirs = %v", dirs)
	}
}

func TestGetPrsForProjectsQuietEmptyAndIsolation(t *testing.T) {
	runner := &fakeCmdRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		if cmd.Name == "git" {
			switch cmd.Args[1] {
			case "/repos/nonGithub":
				return host.CommandResult{Stdout: "https://gitlab.com/o/r.git"}, nil
			case "/repos/noOrigin":
				return host.CommandResult{Stderr: "error: No such remote 'origin'"}, errors.New("exit status 2")
			case "/repos/broken":
				return host.CommandResult{Stderr: "fatal: not a git repository"}, errors.New("exit status 128")
			default:
				return host.CommandResult{Stdout: "git@github.com:o/r.git"}, nil
			}
		}
		if containsArg(cmd.Args, "api") {
			return host.CommandResult{Stdout: "viewer"}, nil
		}
		if containsArg(cmd.Args, "o/r") {
			return host.CommandResult{Stderr: "gh: boom"}, errors.New("exit status 1")
		}
		return host.CommandResult{}, errors.New("unexpected")
	}}
	projects := []host.Project{
		{Dir: "nonGithub"}, {Dir: "noOrigin"}, {Dir: "broken"}, {Dir: "failing"},
	}
	out := GetPrsForProjects(context.Background(), runner, "/repos", projects, PrScopeAll)
	for _, dir := range []string{"nonGithub", "noOrigin"} {
		if !out[dir].OK || out[dir].Prs == nil || len(*out[dir].Prs) != 0 {
			t.Fatalf("%s = %+v", dir, out[dir])
		}
	}
	if out["broken"].OK || out["broken"].Error == "" {
		t.Fatalf("broken = %+v", out["broken"])
	}
	if out["failing"].OK || out["failing"].Error != "gh: boom" {
		t.Fatalf("failing = %+v", out["failing"])
	}
	for _, call := range runner.callsNamed("gh") {
		if containsArg(call.Args, "api") {
			t.Fatal("all scope must not resolve the viewer")
		}
		if containsArg(call.Args, "--author") {
			t.Fatal("all scope must not filter by author")
		}
	}
}

func TestGetPrsForProjectsViewerFailureIsShared(t *testing.T) {
	runner := &fakeCmdRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		if cmd.Name == "git" {
			return host.CommandResult{Stdout: "git@github.com:o/r.git"}, nil
		}
		if containsArg(cmd.Args, "api") {
			return host.CommandResult{Stderr: "no session"}, errors.New("exit status 1")
		}
		return host.CommandResult{}, errors.New("pr list must not run")
	}}
	projects := []host.Project{{Dir: "a"}, {Dir: "b"}}
	out := GetPrsForProjects(context.Background(), runner, "/repos", projects, PrScopeMine)
	for _, dir := range []string{"a", "b"} {
		if out[dir].OK || out[dir].Error != "github identity unavailable" {
			t.Fatalf("%s = %+v", dir, out[dir])
		}
	}
	if got := len(runner.callsNamed("gh")); got != 1 {
		t.Fatalf("viewer failures must be memoized: %d calls", got)
	}
}

func TestGetPrsForProjectsSkipsConfirmedNonGitDirectProject(t *testing.T) {
	reposRoot := t.TempDir()
	const directPolicy = "## Deploy policy\n\n**Preset: `direct`**\n"
	for _, path := range []string{
		filepath.Join(reposRoot, "direct-nogit", "AGENTS.md"),
		filepath.Join(reposRoot, "direct-corrupt", "AGENTS.md"),
		filepath.Join(reposRoot, "parent-git", "nested-direct", "AGENTS.md"),
	} {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(directPolicy), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(reposRoot, "direct-corrupt", ".git"), []byte("not a gitdir\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(reposRoot, "parent-git", ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	runner := &fakeCmdRunner{respond: func(cmd host.Command) (host.CommandResult, error) {
		path := ""
		for i, arg := range cmd.Args {
			if arg == "-C" && i+1 < len(cmd.Args) {
				path = cmd.Args[i+1]
			}
		}
		if strings.Contains(path, "direct-corrupt") {
			return host.CommandResult{Stderr: "fatal: not a git repository"}, errors.New("exit status 128")
		}
		if cmd.Name == "git" {
			return host.CommandResult{Stdout: "git@github.com:o/r.git"}, nil
		}
		if containsArg(cmd.Args, "pr") {
			return host.CommandResult{Stdout: "[]"}, nil
		}
		return host.CommandResult{}, errors.New("unexpected")
	}}
	projects := []host.Project{
		{Dir: "direct-nogit"},
		{Dir: "direct-corrupt"},
		{Dir: "nested-direct", Path: "parent-git/nested-direct"},
	}
	out := GetPrsForProjects(context.Background(), runner, reposRoot, projects, PrScopeAll)
	direct := out["direct-nogit"]
	if !direct.OK || direct.Prs == nil || len(*direct.Prs) != 0 || *direct.Truncated {
		t.Fatalf("direct-nogit = %+v", direct)
	}
	for _, call := range runner.callsNamed("git") {
		for i, arg := range call.Args {
			if arg == "-C" && i+1 < len(call.Args) && strings.Contains(call.Args[i+1], "direct-nogit") {
				t.Fatal("git must not run for a confirmed non-git direct project")
			}
		}
	}
	if out["direct-corrupt"].OK {
		t.Fatal("corrupt .git project must still run the git probe and fail")
	}
	nested := out["nested-direct"]
	if !nested.OK || nested.Prs == nil || len(*nested.Prs) != 0 {
		t.Fatalf("nested-direct = %+v", nested)
	}
}
