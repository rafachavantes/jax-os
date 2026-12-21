package flow

func runReviewCLI(e *Env, args []string) int {
	var reviewArgs ReviewArgs
	positionals, err := scanArgs(args, map[string]*string{
		"--spec": &reviewArgs.Spec, "--plan": &reviewArgs.Plan, "--diff": &reviewArgs.Diff,
		"--focus": &reviewArgs.Focus, "--model": &reviewArgs.Model, "--effort": &reviewArgs.Effort,
		"--reviewer": &reviewArgs.Reviewer,
		"--phase":    &reviewArgs.Phase, "--from": &reviewArgs.From, "--since": &reviewArgs.Since,
		"--full": &reviewArgs.Full,
	}, map[string]*bool{
		"--no-callback": &reviewArgs.NoCallback, "--reverify": &reviewArgs.Reverify,
	})
	if err != nil {
		return usageError(e, err.Error())
	}
	if len(positionals) > 0 {
		return usageError(e, "unexpected argument: "+positionals[0])
	}
	if err := validateFrom(reviewArgs.From); err != nil {
		return usageError(e, err.Error())
	}
	targets := 0
	for _, value := range []string{reviewArgs.Spec, reviewArgs.Plan, reviewArgs.Diff} {
		if value != "" {
			targets++
		}
	}
	if targets != 1 {
		return usageError(e, "exactly one of --spec, --plan, or --diff is required")
	}
	var runID string
	if reviewArgs.Diff != "" {
		runID, err = DispatchDiffReview(e, reviewArgs)
	} else {
		runID, err = DispatchReview(e, reviewArgs)
	}
	if err != nil {
		return failRefusal(e, err)
	}
	e.printLine("%s\n", runID)
	return OK
}

func runBuildCLI(e *Env, args []string) int {
	var buildArgs BuildArgs
	positionals, err := scanArgs(args, map[string]*string{
		"--plan": &buildArgs.Plan, "--phase": &buildArgs.Phase, "--branch": &buildArgs.Branch,
		"--whitelist": &buildArgs.Whitelist, "--verify": &buildArgs.Verify, "--build": &buildArgs.Build,
		"--base": &buildArgs.Base, "--resume": &buildArgs.Resume, "--from": &buildArgs.From,
		"--builder": &buildArgs.Builder, "--model": &buildArgs.Model, "--effort": &buildArgs.Effort,
	}, map[string]*bool{
		"--fallback": &buildArgs.Fallback, "--no-callback": &buildArgs.NoCallback,
	})
	if err != nil {
		return usageError(e, err.Error())
	}
	if len(positionals) > 0 {
		return usageError(e, "unexpected argument: "+positionals[0])
	}
	if err := validateFrom(buildArgs.From); err != nil {
		return usageError(e, err.Error())
	}
	runID, runErr := DispatchBuild(e, buildArgs)
	if runErr != nil {
		return failRefusal(e, runErr)
	}
	e.printLine("%s\n", runID)
	return OK
}
