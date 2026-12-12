package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/files"
	"github.com/rafachavantes/jax-os/internal/flow"
	"github.com/rafachavantes/jax-os/internal/host"
	"github.com/rafachavantes/jax-os/internal/workflow"
)

func (s *Server) handleWorkflowAnswerPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, core.WorkflowRequestBytes)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	var decoded any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		writeErr(w, http.StatusOK, "invalid answer: input rejected")
		return
	}
	body, _ := decoded.(map[string]any)
	answer, err := workflow.ParseAnswerBody(body)
	if err != nil {
		writeErr(w, http.StatusOK, "invalid answer: "+err.Error())
		return
	}
	eventType, found, err := db.GetWorkflowEventType(r.Context(), s.opts.DB.Reader(), answer.QuestionEventID)
	if err != nil {
		writeErr(w, http.StatusOK, "answer claim failed")
		return
	}
	if !found || (eventType != "question" && eventType != "turn-stopped") {
		writeErr(w, http.StatusOK, "not-answerable")
		return
	}
	var claimed db.ClaimOutcome
	if eventType == "question" {
		claimed, err = db.ClaimStructuredAnswer(r.Context(), s.opts.DB.Writer(), answer, s.opts.Now())
	} else {
		claimed, err = db.ClaimFreeformAnswer(r.Context(), s.opts.DB.Writer(), answer, s.opts.Now())
	}
	if err != nil {
		writeErr(w, http.StatusOK, "answer claim failed")
		return
	}
	if !claimed.OK {
		writeErr(w, http.StatusOK, claimed.Reason)
		return
	}
	claim := claimed.Claim
	ownerName := ""
	if settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome); err == nil {
		ownerName = settings.OwnerName
	}
	prefix := "[Jax OS] "
	if ownerName != "" {
		prefix = "[Jax OS · " + ownerName + "] "
	}
	var injectErr error
	switch {
	case claim.Kind == "structured":
		opts := workflow.AnswerInjectOptions{Runner: s.hostRunner}
		if claim.Emitter == "agy-pretool" {
			opts.CommandGuard = workflow.IsAgyCommand
		}
		injectErr = workflow.InjectStructuredAnswer(r.Context(), *claim.Pane, *claim.TmuxIncarnation, claim.QuestionShapes, claim.Answers, opts)
	case claim.Emitter == "codex-stop":
		injectErr = workflow.CodexQueueMessage(r.Context(), s.hostRunner, *claim.HarnessSession, prefix+*claim.Text)
	case claim.Emitter == "agy-stop":
		injectErr = workflow.InjectFreeformTmux(r.Context(), *claim.Pane, prefix+*claim.Text, *claim.TmuxIncarnation,
			workflow.AnswerInjectOptions{Runner: s.hostRunner, CommandGuard: workflow.IsAgyCommand})
	default:
		if !workflow.IsAnswerWatcherAlive(s.opts.JaxosHome, *claim.HarnessSession, claim.QuestionEventID, s.opts.Now()) {
			injectErr = errors.New("answer watcher not live")
			break
		}
		injectErr = workflow.WriteAnswerLine(s.opts.JaxosHome, *claim.HarnessSession, claim.QuestionEventID, prefix+*claim.Text)
	}
	ok := injectErr == nil
	var bounded *string
	if injectErr != nil {
		message := "tmux answer injection failed"
		if workflow.InjectErrors[injectErr.Error()] {
			message = injectErr.Error()
		}
		bounded = &message
	}
	finCtx, finCancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer finCancel()
	if err := db.FinishAnswer(finCtx, s.opts.DB.Writer(), claim, ok, bounded, s.opts.Now()); err != nil {
		_, _ = db.FailAnswerFinalization(finCtx, s.opts.DB.Writer(), claim, s.opts.Now())
		writeErr(w, http.StatusOK, db.AnswerFinalizationError)
		return
	}
	if !ok {
		writeErr(w, http.StatusOK, *bounded)
		return
	}
	s.hubDataCache.Invalidate("hub")
	writeOK(w, map[string]any{
		"question_event_id": claim.QuestionEventID,
		"tool_use_id":       claim.ToolUseID,
		"mutation_id":       claim.MutationID,
		"kind":              claim.Kind,
	})
}

func (s *Server) handleWorkflowCancelPost(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, core.WorkflowRequestBytes)
	if !ok {
		return
	}
	runID, ok := decodeStrictString(obj["run_id"])
	if !ok || !core.RunIDRe.MatchString(runID) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	if s.opts.WorkflowExecutable == "" {
		writeErr(w, http.StatusOK, "jaxflow executable unavailable")
		return
	}
	argv := []string{"cancel", runID}
	var child workflow.ChildResult
	outcome := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": core.FormatTS(s.opts.Now()), "kind": "workflow-cancel", "argv": argv,
	}, func() (bool, error) {
		var err error
		child, err = workflow.RunJaxflowCancel(r.Context(), s.opts.WorkflowRunner, s.opts.WorkflowExecutable, runID)
		var rejected *workflow.RejectedError
		if errors.As(err, &rejected) {
			return false, &db.MutationRejectedError{Message: rejected.Message}
		}
		return true, err
	}, func(bool) map[string]any {
		return workflow.ChildDetails(child)
	}, func() map[string]any {
		return workflow.ChildDetails(child)
	}, s.opts.Now())
	if outcome.OK {
		s.hubDataCache.Invalidate("hub")
		writeOK(w, map[string]any{"run_id": runID, "outcome": workflow.LastLine(child.StdoutTail)})
		return
	}
	writeJSON(w, http.StatusOK, mutationFailureBody(outcome))
}

func (s *Server) handleWorkflowDispatchPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	raw, msg := readJSONCapped(r, core.WorkflowRequestBytes)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	obj, ok := parsePlainObject(raw)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	project, ok := decodeStrictString(obj["project"])
	if !ok || !core.ValidBasename(project) {
		writeErr(w, http.StatusOK, "unknown-project")
		return
	}
	scan, root, err := s.scanProjects(r.Context())
	if err != nil {
		writeErr(w, http.StatusOK, "project scan unavailable")
		return
	}
	matches := make([]host.Project, 0, 1)
	for _, candidate := range scan.Projects {
		if candidate.Dir == project {
			matches = append(matches, candidate)
		}
	}
	if len(matches) != 1 {
		writeErr(w, http.StatusOK, "unknown-project")
		return
	}
	rel := matches[0].Dir
	if matches[0].Path != "" {
		rel = matches[0].Path
	}
	cwd, err := files.ResolveWithin(root, rel)
	if err != nil {
		writeErr(w, http.StatusOK, "outside allowlist")
		return
	}
	var bodyAny map[string]any
	if err := json.Unmarshal(raw, &bodyAny); err != nil {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	argv, buildErr := workflow.BuildDispatchArgv(bodyAny, cwd)
	if buildErr != nil {
		if errors.Is(buildErr, workflow.ErrDispatchOutside) {
			writeErr(w, http.StatusOK, "outside allowlist")
			return
		}
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	command, _ := bodyAny["command"].(string)
	if s.opts.WorkflowExecutable == "" {
		writeErr(w, http.StatusOK, "jaxflow executable unavailable")
		return
	}
	redactedArgs := make([]string, len(argv))
	for i, arg := range argv {
		redactedArgs[i] = core.RedactSecrets(arg)
	}
	var child workflow.ChildResult
	outcome := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": core.FormatTS(s.opts.Now()), "kind": "workflow-dispatch", "project": project,
		"command": command, "argv": redactedArgs,
	}, func() (string, error) {
		var err error
		child, err = workflow.RunJaxflowDispatch(r.Context(), s.opts.WorkflowRunner, s.opts.WorkflowExecutable, cwd, argv)
		var rejected *workflow.RejectedError
		if errors.As(err, &rejected) {
			return "", &db.MutationRejectedError{Message: rejected.Message}
		}
		if err != nil {
			return "", err
		}
		runID := workflow.LastLine(child.StdoutTail)
		if !core.RunIDRe.MatchString(runID) {
			return "", errors.New("jaxflow printed no run id")
		}
		return runID, nil
	}, func(string) map[string]any {
		return workflow.ChildDetails(child)
	}, func() map[string]any {
		return workflow.ChildDetails(child)
	}, s.opts.Now())
	if outcome.OK {
		s.hubDataCache.Invalidate("hub")
		writeOK(w, map[string]any{"run_id": outcome.Value})
		return
	}
	writeJSON(w, http.StatusOK, mutationFailureBody(outcome))
}

func (s *Server) handleWorkflowStalenessCheckPost(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	panes := []host.LivePane{}
	tmuxSourceOK := true
	if s.opts.WorkflowTmuxPanes != nil {
		result, err := s.opts.WorkflowTmuxPanes(r.Context())
		if err != nil {
			tmuxSourceOK = false
		} else {
			panes = result
		}
	} else {
		result, err := host.ListLivePanes(r.Context(), s.hostRunner)
		if err != nil {
			tmuxSourceOK = false
		} else {
			panes = result
		}
	}
	var liveIncarnation *string
	if tmuxSourceOK && len(panes) > 0 {
		incarnation := panes[0].Incarnation
		liveIncarnation = &incarnation
	}
	livePaneIDs := make(map[string]struct{}, len(panes))
	for _, pane := range panes {
		livePaneIDs[pane.Pane] = struct{}{}
	}

	var codexSnapshot *core.CodexSnapshot
	if s.opts.WorkflowCodexSnapshot != nil {
		snapshot, err := s.opts.WorkflowCodexSnapshot(r.Context())
		if err == nil {
			codexSnapshot = snapshot
		}
	} else {
		snapshot, err := workflow.CollectCodexSnapshot(r.Context(), workflow.CodexSnapshotOptions{
			CodexHome: s.opts.CodexHome, OwnerCache: s.codexOwnerCache, Runner: s.hostRunner, Now: s.opts.Now,
		})
		if err == nil {
			codexSnapshot = snapshot
		}
	}

	webhookEnabled := s.webhookEnabled()
	classifierEnabled := s.classifierEnabled()
	result, err := db.EvaluateStaleness(r.Context(), s.opts.DB.Writer(), s.opts.Now(), livePaneIDs, liveIncarnation, codexSnapshot, tmuxSourceOK, webhookEnabled, classifierEnabled)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	alerted := 0
	for _, candidate := range result.Candidates {
		inserted, err := db.MaybeInsertStalenessAlert(r.Context(), s.opts.DB.Writer(), candidate, s.opts.Now(), webhookEnabled, classifierEnabled)
		if err != nil {
			writeCollectorErr(w, err)
			return
		}
		if inserted {
			alerted++
		}
	}
	writeOK(w, map[string]any{
		"checked": result.Checked, "alerted": alerted, "nullIncarnation": result.NullIncarn,
		"codexSourceOk": result.CodexSourceOK, "tmuxSourceOk": result.TmuxSourceOK,
	})
}

func (s *Server) handleWorkflowCheckpointRestorePost(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, core.WorkflowRequestBytes)
	if !ok {
		return
	}
	runID, ok := decodeStrictString(obj["run_id"])
	if !ok || !core.RunIDRe.MatchString(runID) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	ref, ok := decodeStrictString(obj["ref"])
	if !ok || ref == "" || core.UTF16Len(ref) > 256 || !flow.ValidCheckpointCommitID(ref) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	var refusalHint string
	outcome := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": core.FormatTS(s.opts.Now()), "kind": "checkpoint-restore", "run_id": runID, "ref": ref,
	}, func() (flow.CheckpointRestoreResult, error) {
		var res flow.CheckpointRestoreResult
		var err error
		if s.opts.CheckpointRestore != nil {
			res, err = s.opts.CheckpointRestore(runID, ref)
		} else {
			settings, settingsErr := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
			if settingsErr != nil {
				return flow.CheckpointRestoreResult{}, &db.MutationRejectedError{Message: "settings-unreadable"}
			}
			env := flow.DefaultEnv()
			env.JaxosHome = s.opts.JaxosHome
			env.UserHome = s.opts.UserHome
			env.DBPath = s.opts.DB.Path()
			env.Now = s.opts.Now
			env.AllowlistRoot = settings.ReposRoot
			res, err = flow.RestoreCheckpoint(env, runID, ref)
		}
		var refusal *flow.Refusal
		if errors.As(err, &refusal) {
			refusalHint = refusal.Hint
			return flow.CheckpointRestoreResult{}, &db.MutationRejectedError{Message: refusal.Code}
		}
		return res, err
	}, func(res flow.CheckpointRestoreResult) map[string]any {
		return map[string]any{
			"root_run_id": res.RootRunID, "ref": res.Ref, "commit_sha": res.CommitSHA,
			"worktree": res.Worktree, "branch": res.Branch,
		}
	}, nil, s.opts.Now())
	if outcome.OK {
		writeOK(w, outcome.Value)
		return
	}
	body := mutationFailureBody(outcome)
	if refusalHint != "" && outcome.Effect == core.MutationEffectNotApplied {
		body["hint"] = refusalHint
	}
	writeJSON(w, http.StatusOK, body)
}
