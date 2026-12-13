package jinit

import (
	"os"
	"path/filepath"
	"strings"
)

func (o *options) classifyTarget(canonical string, noGit bool) (string, error) {
	exists := false
	if _, err := os.Lstat(canonical); err == nil {
		exists = true
	}
	probeDir := canonical
	if !exists {
		ancestor, err := nearestExistingAncestor(canonical)
		if err != nil {
			return "", &refusal{code: "path-outside-allowlist"}
		}
		probeDir = ancestor
	}
	probe, err := o.probe([]string{"git", "rev-parse", "--show-toplevel"}, probeDir, "git rev-parse --show-toplevel")
	if err != nil {
		return "", err
	}
	toplevel := ""
	if probe.Code == 0 && strings.TrimSpace(probe.Stdout) != "" {
		top, err := resolvePath(strings.TrimSpace(probe.Stdout))
		if err != nil {
			return "", &refusal{code: "path-outside-allowlist"}
		}
		toplevel = top
	}
	if exists && toplevel != "" && toplevel == canonical {
		return "C", nil
	}
	isEmpty := true
	if exists {
		isEmpty, err = o.isEmptyForBootstrap(canonical)
		if err != nil {
			return "", err
		}
	}
	if exists && !isEmpty && !noGit {
		return "D", nil
	}
	if toplevel != "" {
		return "B", nil
	}
	if exists && !isEmpty {
		return "D", nil
	}
	return "A", nil
}

func (o *options) isEmptyForBootstrap(path string) (bool, error) {
	entries, err := os.ReadDir(path)
	if err != nil {
		return false, readerError("readdir")
	}
	for _, entry := range entries {
		if _, reserved := reservedTopLevel[entry.Name()]; !reserved {
			return false, nil
		}
	}
	return true, nil
}

func (o *options) setupRepo(canonical, class string, dryRun bool, st *state) error {
	if class == "C" {
		return nil
	}
	if !dryRun {
		if err := os.MkdirAll(canonical, 0o755); err != nil {
			return &refusal{code: "command-failed: mkdir"}
		}
		if _, err := o.runOK([]string{"git", "init", "-b", "main"}, canonical, "git init", "command-failed"); err != nil {
			return err
		}
	}
	st.record("run", "git init -b main")
	return nil
}

func (o *options) readBranch(canonical string) (string, error) {
	result, err := o.probe([]string{"git", "symbolic-ref", "--short", "-q", "HEAD"}, canonical, "git symbolic-ref HEAD")
	if err != nil {
		return "", err
	}
	if result.Code != 0 {
		return "HEAD", nil
	}
	return strings.TrimSpace(result.Stdout), nil
}

func (o *options) bootstrapBaseline(canonical, name, stack, branch, preset string, dryRun bool, st *state, hooksMode string, adopted bool) error {
	if adopted {
		if err := o.bootstrapAdoptionExcludes(canonical, dryRun, st); err != nil {
			return err
		}
	}
	if err := o.bootstrapHooks(canonical, hooksMode, dryRun, st); err != nil {
		return err
	}
	if !adopted {
		if err := o.bootstrapGitignore(canonical, stack, dryRun, st); err != nil {
			return err
		}
	}
	if err := o.bootstrapDirs(canonical, dryRun, st); err != nil {
		return err
	}
	if err := o.createOnly(canonical, ".local/handoff.md", []byte{}, st, dryRun); err != nil {
		return err
	}
	if err := o.createOnly(canonical, "CLAUDE.md", []byte("@AGENTS.md\n"), st, dryRun); err != nil {
		return err
	}
	seed := statusSeed(name, branch, preset, detectBuilder(o.lookup), o.now())
	return o.writeStatusSeed(canonical, seed, st, dryRun)
}

func (o *options) executeNoGit(canonical, class string, p *parsed, st *state) error {
	if err := o.validateNoGitPaths(canonical); err != nil {
		return err
	}
	if class == "A" && !p.dryRun {
		if err := os.MkdirAll(canonical, 0o755); err != nil {
			return &refusal{code: "command-failed: mkdir"}
		}
	}
	if err := o.bootstrapDirs(canonical, p.dryRun, st); err != nil {
		return err
	}
	if err := o.createOnly(canonical, ".local/handoff.md", []byte{}, st, p.dryRun); err != nil {
		return err
	}
	if err := o.createOnly(canonical, "CLAUDE.md", []byte("@AGENTS.md\n"), st, p.dryRun); err != nil {
		return err
	}
	seed := statusSeed(p.name, "", p.preset, detectBuilder(o.lookup), o.now())
	return o.writeStatusSeed(canonical, seed, st, p.dryRun)
}

func (o *options) bootstrapGitignore(canonical, stack string, dryRun bool, st *state) error {
	dest, err := o.resolveDest(canonical, ".gitignore")
	if err != nil {
		return err
	}
	entries := append(append([]string{}, gitignoreBase...), stackGitignore[stack]...)
	info, statErr := os.Lstat(dest)
	if statErr != nil {
		if !dryRun {
			var builder strings.Builder
			for _, entry := range entries {
				builder.WriteString(entry)
				builder.WriteString("\n")
			}
			if err := writeNew(dest, []byte(builder.String()), 0o644); err != nil {
				return readerError("gitignore")
			}
		}
		st.record("create", ".gitignore")
		return nil
	}
	if !info.Mode().IsRegular() {
		return readerError("gitignore")
	}
	raw, err := os.ReadFile(dest)
	if err != nil {
		return readerError("gitignore")
	}
	text := string(raw)
	lines := strings.Split(text, "\n")
	missing := make([]string, 0, len(entries))
	for _, entry := range entries {
		found := false
		for _, line := range lines {
			if line == entry {
				found = true
				break
			}
		}
		if !found {
			missing = append(missing, entry)
		}
	}
	if len(missing) == 0 {
		st.kept = append(st.kept, ".gitignore")
		return nil
	}
	if !dryRun {
		prefix := ""
		if text != "" && !strings.HasSuffix(text, "\n") {
			prefix = "\n"
		}
		fd, err := os.OpenFile(dest, os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return readerError("gitignore")
		}
		var builder strings.Builder
		builder.WriteString(prefix)
		for _, entry := range missing {
			builder.WriteString(entry)
			builder.WriteString("\n")
		}
		if _, err := fd.WriteString(builder.String()); err != nil {
			_ = fd.Close()
			return readerError("gitignore")
		}
		if err := fd.Close(); err != nil {
			return readerError("gitignore")
		}
	}
	st.record("create", ".gitignore")
	return nil
}

func (o *options) bootstrapDirs(canonical string, dryRun bool, st *state) error {
	for _, rel := range baselineDirs {
		dest, err := o.resolveDest(canonical, rel)
		if err != nil {
			return err
		}
		if _, err := os.Lstat(dest); err == nil {
			st.kept = append(st.kept, rel)
			continue
		}
		if !dryRun {
			if err := os.MkdirAll(dest, 0o755); err != nil {
				return readerError("mkdir " + rel)
			}
		}
		st.record("create", rel)
	}
	return nil
}

func (o *options) createOnly(canonical, rel string, data []byte, st *state, dryRun bool) error {
	dest, err := o.resolveDest(canonical, rel)
	if err != nil {
		return err
	}
	if _, err := os.Lstat(dest); err == nil {
		st.kept = append(st.kept, rel)
		return nil
	}
	if !dryRun {
		if err := writeNew(dest, data, 0o644); err != nil {
			return readerError(rel)
		}
	}
	st.record("create", rel)
	return nil
}

func (o *options) probeRef(canonical, ref string) (bool, error) {
	result, err := o.probe([]string{"git", "rev-parse", "--verify", "-q", ref}, canonical, "git rev-parse --verify "+ref)
	if err != nil {
		return false, err
	}
	return result.Code == 0, nil
}

func (o *options) bootstrapSequence(canonical, preset string, repoPending, dryRun bool, subject string, st *state) error {
	hasCommits := false
	var err error
	if !repoPending {
		hasCommits, err = o.probeRef(canonical, "HEAD")
		if err != nil {
			return err
		}
	}
	if !hasCommits {
		if !dryRun {
			if _, err := o.runOK([]string{"git", "add", "-A"}, canonical, "git add", "command-failed"); err != nil {
				return err
			}
			staged, err := o.runOK([]string{"git", "diff", "--cached", "--name-only", "-z"}, canonical, "git diff", "command-failed")
			if err != nil {
				return err
			}
			for _, rel := range strings.Split(staged.Stdout, "\x00") {
				if rel == "" {
					continue
				}
				if isSecretPath(rel) {
					return &refusal{code: "secret-detected: " + rel}
				}
			}
			if _, err := o.runOK([]string{"git", "commit", "-m", subject}, canonical, "git commit", "command-failed"); err != nil {
				return err
			}
		}
		st.record("run", "git add -A")
		st.record("run", `git commit -m "`+subject+`"`)
	}
	if _, staging := stagingPresets[preset]; staging {
		hasStaging := false
		if !repoPending {
			hasStaging, err = o.probeRef(canonical, "staging")
			if err != nil {
				return err
			}
		}
		if !hasStaging {
			if !dryRun {
				if _, err := o.runOK([]string{"git", "branch", "staging"}, canonical, "git branch staging", "command-failed"); err != nil {
					return err
				}
			}
			st.record("run", "git branch staging")
		}
	}
	return nil
}

func (o *options) freshRemoteAccount(canonical string, dryRun bool, st *state) (string, error) {
	account := "<account>"
	if !dryRun {
		if _, err := o.runOK([]string{"gh", "auth", "status"}, canonical, "gh auth", "remote-failed"); err != nil {
			return "", err
		}
		resolved, err := o.runOK([]string{"gh", "api", "user", "--jq", ".login"}, canonical, "gh api user", "remote-failed")
		if err != nil {
			return "", err
		}
		account = strings.TrimSpace(resolved.Stdout)
		if account == "" {
			return "", &refusal{code: "remote-failed: account-unresolved"}
		}
	}
	st.record("run", "gh api user")
	return account, nil
}

func (o *options) doRemote(canonical, preset string, dryRun bool, account, pathStr string, st *state) error {
	name := filepath.Base(pathStr)
	if !dryRun {
		if _, err := o.runOK(
			[]string{"gh", "repo", "create", account + "/" + name, "--private", "--source", canonical, "--remote", "origin"},
			canonical, "gh repo create", "remote-failed"); err != nil {
			return err
		}
	}
	st.record("run", "gh repo create "+account+"/"+name+" --private")
	if !dryRun {
		if _, err := o.runOK([]string{"git", "push", "-u", "origin", "main"}, canonical, "git push main", "remote-failed"); err != nil {
			return err
		}
	}
	st.record("run", "git push -u origin main")
	if _, staging := stagingPresets[preset]; staging {
		if !dryRun {
			if _, err := o.runOK([]string{"git", "push", "-u", "origin", "staging"}, canonical, "git push staging", "remote-failed"); err != nil {
				return err
			}
		}
		st.record("run", "git push -u origin staging")
		if !dryRun {
			if _, err := o.runOK([]string{"gh", "repo", "edit", "--default-branch", "staging"}, canonical, "gh repo edit", "remote-failed"); err != nil {
				return err
			}
		}
		st.record("run", "gh repo edit --default-branch staging")
	}
	return nil
}
