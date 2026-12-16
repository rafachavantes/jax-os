package flow

import (
	"fmt"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const usageText = `usage: jaxflow <command> [flags]

Commands:
  review --spec|--plan|--diff <target>
                           Dispatch a cold review
  build                    Dispatch a managed builder
  status <run_id>          Print a run's current state
  result <run_id>          Print a finished run's report
  cancel <run_id>          Kill a running run
  wait <run_id>            Block until a run finishes
  doctor                   Read-only health check
  mission                  Track the owner's active mission
  checkpoint list <run_id>
                           List a builder run's hidden checkpoint refs
  checkpoint diff <run_id> [from..to]
                           Diff checkpoints of a builder run
  checkpoint restore <run_id> <commit-id>
                           Restore a finished builder run's worktree
  pr open <branch>         Open a GitHub PR for a PR-preset delivery
  release                  Cut the staging -> production promotion PR
  merge <branch>           Merge an owner-approved branch
  record                   Record direct-workflow progress in status/report
`

func usageError(e *Env, message string) int {
	e.printErr("%s\n", message)
	e.printErr("%s", usageText)
	return REFUSED
}

func failRefusal(e *Env, err error) int {
	if refusal, ok := asRefusal(err); ok {
		e.printErr("%s\n", refusal.Code)
		if refusal.Hint != "" {
			e.printErr("%s\n", refusal.Hint)
		}
		return REFUSED
	}
	e.printErr("%s\n", err.Error())
	return 1
}

// RunCLI is the single dispatch path for `jaxos flow` and the `jaxflow` alias.
func RunCLI(argv []string, e *Env) int {
	if len(argv) == 0 {
		return usageError(e, "missing command")
	}
	if argv[0] == "--help" || argv[0] == "-h" {
		e.printLine("%s", usageText)
		return OK
	}
	if argv[0] == "--run-worker" {
		if len(argv) != 2 || !filepath.IsAbs(argv[1]) {
			e.printErr("run-worker requires one absolute manifest path\n")
			return REFUSED
		}
		return RunWorker(e, argv[1])
	}
	switch argv[0] {
	case "status":
		if len(argv) != 2 {
			return usageError(e, "status requires exactly one run_id")
		}
		text, err := RunStatus(e, argv[1])
		if err != nil {
			return failRefusal(e, err)
		}
		e.printLine("%s\n", text)
		return OK
	case "result":
		if len(argv) != 2 {
			return usageError(e, "result requires exactly one run_id")
		}
		text, err := RunResultCmd(e, argv[1])
		if err != nil {
			return failRefusal(e, err)
		}
		e.printLine("%s", text)
		return OK
	case "cancel":
		if len(argv) != 2 {
			return usageError(e, "cancel requires exactly one run_id")
		}
		text, err := RunCancel(e, argv[1])
		if err != nil {
			return failRefusal(e, err)
		}
		e.printLine("%s\n", text)
		return OK
	case "wait":
		return runWaitCLI(e, argv[1:])
	case "doctor":
		if len(argv) != 1 {
			return usageError(e, "doctor takes no arguments")
		}
		lines, code := RunDoctor(e, nil)
		for _, line := range lines {
			e.printLine("%s\n", line)
		}
		return code
	case "mission":
		return runMissionCLI(e, argv[1:])
	case "checkpoint":
		return runCheckpointCLI(e, argv[1:])
	case "pr":
		return runPRCLI(e, argv[1:])
	case "release":
		return runReleaseCLI(e, argv[1:])
	case "merge":
		return runMergeCLI(e, argv[1:])
	case "review":
		return runReviewCLI(e, argv[1:])
	case "build":
		return runBuildCLI(e, argv[1:])
	case "record":
		return runRecordCLI(e, argv[1:])
	default:
		return usageError(e, "unknown command: "+argv[0])
	}
}

type scanner struct {
	args        []string
	valueFlags  map[string]*string
	boolFlags   map[string]*bool
	positionals []string
}

func scanArgs(args []string, valueFlags map[string]*string, boolFlags map[string]*bool) ([]string, error) {
	scanner := &scanner{args: args, valueFlags: valueFlags, boolFlags: boolFlags}
	for i := 0; i < len(scanner.args); i++ {
		arg := scanner.args[i]
		if !strings.HasPrefix(arg, "--") {
			scanner.positionals = append(scanner.positionals, arg)
			continue
		}
		name, value, hasValue := strings.Cut(arg, "=")
		if target, ok := scanner.valueFlags[name]; ok {
			if !hasValue {
				i++
				if i >= len(scanner.args) {
					return nil, fmt.Errorf("%s requires a value", name)
				}
				value = scanner.args[i]
			}
			*target = value
			continue
		}
		if target, ok := scanner.boolFlags[name]; ok {
			if hasValue {
				return nil, fmt.Errorf("%s takes no value", name)
			}
			*target = true
			continue
		}
		return nil, fmt.Errorf("unknown flag: %s", name)
	}
	return scanner.positionals, nil
}

func validateFrom(from string) error {
	if from == "" {
		return nil
	}
	for _, allowed := range coreCallers() {
		if from == allowed {
			return nil
		}
	}
	return fmt.Errorf("--from must be one of claude, codex, agy, jaxos")
}

func coreCallers() []string { return []string{"claude", "codex", "agy", "jaxos"} }

func runWaitCLI(e *Env, args []string) int {
	timeoutText := "14280"
	positionals, err := scanArgs(args, map[string]*string{"--timeout": &timeoutText}, nil)
	if err != nil {
		return usageError(e, err.Error())
	}
	if len(positionals) != 1 {
		return usageError(e, "wait requires exactly one run_id")
	}
	timeout, err := strconv.Atoi(timeoutText)
	if err != nil {
		return usageError(e, "--timeout must be an integer")
	}
	text, waitErr := RunWait(e, positionals[0], time.Duration(timeout)*time.Second)
	if waitErr != nil {
		return failRefusal(e, waitErr)
	}
	e.printLine("%s\n", text)
	return OK
}

func runMissionCLI(e *Env, args []string) int {
	if len(args) == 0 {
		return usageError(e, "mission requires a subcommand")
	}
	switch args[0] {
	case "start":
		name, goal := "", ""
		autonomous := false
		var milestones []string
		remaining := args[1:]
		positionals, err := scanMilestones(remaining, &name, &goal, &milestones, &autonomous)
		if err != nil {
			return usageError(e, err.Error())
		}
		if len(positionals) > 0 {
			return usageError(e, "unexpected argument: "+positionals[0])
		}
		text, err := RunMissionStart(e, name, goal, milestones, autonomous)
		if err != nil {
			return failRefusal(e, err)
		}
		e.printLine("%s\n", text)
		return OK
	case "show":
		if len(args) != 1 {
			return usageError(e, "mission show takes no arguments")
		}
		text, err := RunMissionShow(e)
		if err != nil {
			return failRefusal(e, err)
		}
		e.printLine("%s\n", text)
		return OK
	case "status":
		if len(args) != 2 {
			return usageError(e, "mission status requires exactly one text argument")
		}
		if err := RunMissionStatus(e, args[1]); err != nil {
			return failRefusal(e, err)
		}
		return OK
	case "mark":
		if len(args) != 3 {
			return usageError(e, "mission mark requires <milestone> <state>")
		}
		if err := RunMissionMark(e, args[1], args[2]); err != nil {
			return failRefusal(e, err)
		}
		return OK
	case "done", "cancel":
		if len(args) != 1 {
			return usageError(e, "mission "+args[0]+" takes no arguments")
		}
		outcome := "done"
		if args[0] == "cancel" {
			outcome = "cancelled"
		}
		if err := RunMissionFinish(e, outcome); err != nil {
			return failRefusal(e, err)
		}
		return OK
	default:
		return usageError(e, "unknown mission subcommand: "+args[0])
	}
}

func scanMilestones(args []string, name, goal *string, milestones *[]string, autonomous *bool) ([]string, error) {
	var positionals []string
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if !strings.HasPrefix(arg, "--") {
			positionals = append(positionals, arg)
			continue
		}
		flag, value, hasValue := strings.Cut(arg, "=")
		switch flag {
		case "--autonomous":
			if hasValue {
				return nil, fmt.Errorf("--autonomous takes no value")
			}
			*autonomous = true
		case "--name", "--goal", "--milestone":
			if !hasValue {
				i++
				if i >= len(args) {
					return nil, fmt.Errorf("%s requires a value", flag)
				}
				value = args[i]
			}
			switch flag {
			case "--name":
				*name = value
			case "--goal":
				*goal = value
			default:
				*milestones = append(*milestones, value)
			}
		default:
			return nil, fmt.Errorf("unknown flag: %s", flag)
		}
	}
	return positionals, nil
}

func runPRCLI(e *Env, args []string) int {
	if len(args) == 0 || args[0] != "open" {
		return usageError(e, "pr requires the open subcommand")
	}
	var sha, target, title, bodyFile, from string
	positionals, err := scanArgs(args[1:],
		map[string]*string{"--sha": &sha, "--target": &target, "--title": &title, "--body-file": &bodyFile, "--from": &from}, nil)
	if err != nil {
		return usageError(e, err.Error())
	}
	if err := validateFrom(from); err != nil {
		return usageError(e, err.Error())
	}
	if len(positionals) != 1 {
		return usageError(e, "pr open requires exactly one branch")
	}
	if sha == "" || target == "" || title == "" {
		return usageError(e, "pr open requires --sha, --target, and --title")
	}
	result, err := RunPROpen(e, PROpenArgs{Branch: positionals[0], SHA: sha, Target: target, Title: title, BodyFile: bodyFile, From: from})
	if err != nil {
		return failRefusal(e, err)
	}
	e.printLine("%v\n", result["url"])
	return OK
}

func runReleaseCLI(e *Env, args []string) int {
	var from string
	positionals, err := scanArgs(args, map[string]*string{"--from": &from}, nil)
	if err != nil {
		return usageError(e, err.Error())
	}
	if len(positionals) > 0 {
		return usageError(e, "release takes no positional arguments")
	}
	if err := validateFrom(from); err != nil {
		return usageError(e, err.Error())
	}
	result, err := RunRelease(e, ReleaseArgs{From: from})
	if err != nil {
		return failRefusal(e, err)
	}
	e.printLine("%v\n", result["url"])
	e.printLine("snapshot: %s\n", strValueAny(result, "snapshot_sha"))
	e.printLine("next: jaxflow merge %s --sha %s --phase \"<title>\" --checks \"<cmd>\" --target <Production target>\n",
		strValueAny(result, "branch"), strValueAny(result, "snapshot_sha"))
	return OK
}

func strValueAny(m map[string]any, key string) string {
	if value, ok := m[key].(string); ok {
		return value
	}
	return fmt.Sprint(m[key])
}

func runMergeCLI(e *Env, args []string) int {
	var sha, phase, checks, target, from string
	recheck := false
	positionals, err := scanArgs(args,
		map[string]*string{"--sha": &sha, "--phase": &phase, "--checks": &checks, "--target": &target, "--from": &from},
		map[string]*bool{"--recheck": &recheck})
	if err != nil {
		return usageError(e, err.Error())
	}
	if err := validateFrom(from); err != nil {
		return usageError(e, err.Error())
	}
	if len(positionals) != 1 {
		return usageError(e, "merge requires exactly one branch")
	}
	if sha == "" || phase == "" || checks == "" || target == "" {
		return usageError(e, "merge requires --sha, --phase, --checks, and --target")
	}
	code, err := RunMerge(e, MergeArgs{
		Branch: positionals[0], SHA: sha, Phase: phase, Checks: checks,
		Target: target, From: from, Recheck: recheck,
	})
	if err != nil {
		return failRefusal(e, err)
	}
	return code
}
