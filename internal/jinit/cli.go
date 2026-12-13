package jinit

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

func newOptions(opts Options) (*options, error) {
	o := &options{
		lookup:        opts.LookupEnv,
		run:           opts.Run,
		now:           opts.Now,
		allowlistRoot: opts.AllowlistRoot,
		jaxosHome:     opts.JaxosHome,
		userHome:      opts.UserHome,
		githubEnabled: opts.GithubEnabled,
		stdout:        opts.Stdout,
		stderr:        opts.Stderr,
	}
	if o.lookup == nil {
		o.lookup = os.LookupEnv
	}
	if o.run == nil {
		o.run = execRun
	}
	if o.now == nil {
		o.now = time.Now
	}
	if o.stdout == nil {
		o.stdout = os.Stdout
	}
	if o.stderr == nil {
		o.stderr = os.Stderr
	}
	if o.userHome == "" {
		if home, err := os.UserHomeDir(); err == nil {
			o.userHome = home
		}
	}
	if o.jaxosHome == "" {
		if v, ok := o.lookup("JAXOS_HOME"); ok && v != "" {
			o.jaxosHome = v
		} else {
			o.jaxosHome = filepath.Join(o.userHome, ".jax-os")
		}
	}
	settings, err := core.ReadGeneralSettings(o.jaxosHome, o.userHome)
	if o.allowlistRoot == "" {
		root := filepath.Join(o.userHome, "repos")
		if err == nil && settings.ReposRoot != "" {
			root = settings.ReposRoot
		}
		o.allowlistRoot = root
	}
	resolved, err := resolvePath(o.allowlistRoot)
	if err != nil {
		return nil, err
	}
	o.allowlistRoot = resolved
	if o.githubEnabled == nil {
		o.githubEnabled = func() bool {
			current, err := core.ReadGeneralSettings(o.jaxosHome, o.userHome)
			return err == nil && current.Integrations.Github
		}
	}
	return o, nil
}

type refusal struct{ code string }

func (r *refusal) Error() string { return r.code }

func refusalCode(err error) string {
	var ref *refusal
	if errors.As(err, &ref) {
		return ref.code
	}
	return "command-failed"
}

type step struct {
	kind  string
	label string
}

type state struct {
	plan []step
	kept []string
}

func (s *state) record(kind, label string) {
	s.plan = append(s.plan, step{kind: kind, label: label})
}

func renderPlan(plan []step, dryRun bool) ([]string, []string) {
	created := []string{}
	ran := []string{}
	for _, item := range plan {
		text := item.label
		if dryRun {
			text = "would-" + item.kind + ": " + item.label
		}
		if item.kind == "create" {
			created = append(created, text)
		} else {
			ran = append(ran, text)
		}
	}
	return created, ran
}

type envelope struct {
	Path    string   `json:"path"`
	Created []string `json:"created"`
	Kept    []string `json:"kept"`
	Ran     []string `json:"ran"`
	Refused any      `json:"refused"`
	Head    any      `json:"head"`
}

func emit(w io.Writer, value envelope) {
	encoder := json.NewEncoder(w)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(value)
}

type parsed struct {
	path        string
	name        string
	preset      string
	stack       string
	threatModel string
	profile     string
	profileSet  bool
	noGit       bool
	hooksSet    bool
	subjectSet  bool
	remote      bool
	hooks       string
	subject     string
	dryRun      bool
}

func parseArgs(args []string) (*parsed, error) {
	fs := flag.NewFlagSet("jax-init", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	p := &parsed{}
	fs.StringVar(&p.path, "path", "", "target path")
	fs.StringVar(&p.name, "name", "", "project name")
	fs.StringVar(&p.preset, "preset", "", "branch preset")
	fs.StringVar(&p.stack, "stack", "", "stack")
	fs.StringVar(&p.threatModel, "threat-model", "", "threat model")
	fs.BoolVar(&p.remote, "remote", false, "create GitHub remote")
	fs.StringVar(&p.hooks, "hooks", "auto", "hook installation mode")
	fs.StringVar(&p.subject, "initial-commit-subject", "chore: bootstrap", "bootstrap commit subject")
	fs.StringVar(&p.profile, "profile", "", "local project profile")
	fs.BoolVar(&p.noGit, "no-git", false, "initialize without Git")
	fs.BoolVar(&p.dryRun, "dry-run", false, "plan only")
	if err := fs.Parse(args); err != nil {
		return nil, err
	}
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "profile":
			p.profileSet = true
		case "hooks":
			p.hooksSet = true
		case "initial-commit-subject":
			p.subjectSet = true
		}
	})
	if fs.NArg() > 0 {
		return nil, fmt.Errorf("unexpected argument %q", fs.Arg(0))
	}
	if p.path == "" || p.name == "" || p.preset == "" || p.stack == "" || p.threatModel == "" {
		return nil, errors.New("--path, --name, --preset, --stack and --threat-model are required")
	}
	if !containsValue(presets, p.preset) {
		return nil, fmt.Errorf("invalid --preset %q", p.preset)
	}
	if !containsValue(stacks, p.stack) {
		return nil, fmt.Errorf("invalid --stack %q", p.stack)
	}
	if !containsValue(threatModels, p.threatModel) {
		return nil, fmt.Errorf("invalid --threat-model %q", p.threatModel)
	}
	if !containsValue(hookModes, p.hooks) {
		return nil, fmt.Errorf("invalid --hooks %q", p.hooks)
	}
	return p, nil
}

func containsValue(values []string, value string) bool {
	for _, candidate := range values {
		if candidate == value {
			return true
		}
	}
	return false
}
