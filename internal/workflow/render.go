package workflow

import (
	"fmt"
	"strings"

	"github.com/rafachavantes/jax-os/internal/core"
)

// ForwardBody is the wire shape shared by the push webhook and the poll.
type ForwardBody struct {
	EventID int64          `json:"event_id"`
	Ts      string         `json:"ts"`
	Type    string         `json:"type"`
	Project string         `json:"project"`
	RunID   *string        `json:"run_id"`
	Role    string         `json:"role"`
	Source  string         `json:"source"`
	Emitter string         `json:"emitter"`
	Message string         `json:"message"`
	Payload map[string]any `json:"payload"`
}

func renderString(payload map[string]any, key string) string {
	s, _ := payload[key].(string)
	return s
}

func renderValue(value any) string {
	if value == nil {
		return ""
	}
	return fmt.Sprint(value)
}

// RenderMessage composes the one-line notification body for an event.
func RenderMessage(ev core.WorkflowEventRow, viewerURL, sessionName string) string {
	p := ev.Payload
	proj := ev.Project
	if sessionName != "" {
		proj = ev.Project + " · " + sessionName
	}
	viewer := "Open the tmux viewer in Jax OS."
	if viewerURL != "" {
		viewer = "Viewer: " + viewerURL
	}
	s := func(k string) string { return renderString(p, k) }
	switch ev.Type {
	case "run-started":
		return fmt.Sprintf("Project %s (phase %s): %s run started on %s.", proj, s("phase"), ev.Role, s("runtime"))
	case "run-finished":
		contractStatus := s("contract_status")
		if contractStatus == "cancelled" {
			return fmt.Sprintf("Project %s (phase %s): %s run cancelled: %s.", proj, s("phase"), ev.Role, s("summary"))
		}
		outcome := "no result"
		if ev.Role == "reviewer" {
			outcome = "no verdict"
			if contractStatus == "ok" && s("verdict") != "" {
				outcome = s("verdict")
			}
		} else if s("result") != "" {
			outcome = s("result")
		}
		stage := s("stage")
		diagnostic := s("diagnostic")
		stageDiag := ""
		if stage != "" || diagnostic != "" {
			stageDiag = " · " + stage + " — " + diagnostic
		}
		if contractStatus == "interrupted" {
			return fmt.Sprintf("Project %s (phase %s): %s run interrupted — %s%s.", proj, s("phase"), ev.Role, outcome, stageDiag)
		}
		reportFlag := ""
		if contractStatus == "missing" || contractStatus == "invalid" {
			reportFlag = " [report " + contractStatus + "]"
		}
		return fmt.Sprintf("Project %s (phase %s): %s run finished — %s%s, exit %s%s. Report at %s.",
			proj, s("phase"), ev.Role, outcome, stageDiag, renderValue(p["exit_code"]), reportFlag, s("report_path"))
	case "question":
		questions, _ := p["questions"].([]any)
		lines := make([]string, 0, len(questions))
		for i, raw := range questions {
			q, _ := isObj(raw)
			head := fmt.Sprintf("Q%d: %s", i+1, renderString(q, "question"))
			if multi, _ := q["multiSelect"].(bool); multi {
				head += " (choose one or more)"
			}
			opts, _ := q["options"].([]any)
			body := make([]string, 0, len(opts))
			for j, rawOpt := range opts {
				o, _ := isObj(rawOpt)
				line := fmt.Sprintf("  %d) %s", j+1, renderString(o, "label"))
				if desc := renderString(o, "description"); desc != "" {
					line += " — " + desc
				}
				body = append(body, line)
			}
			lines = append(lines, strings.Join(append([]string{head}, body...), "\n"))
		}
		return fmt.Sprintf("Project %s: the tech lead asks —\n%s\nReply to this message once, one line per question: \"1: 2\" or \"2: 1,3\"; text is also allowed after the colon.", proj, strings.Join(lines, "\n"))
	case "question-resolved":
		return fmt.Sprintf("Project %s: question %s resolved.", proj, s("tool_use_id"))
	case "attention-needed":
		return fmt.Sprintf("Project %s: the tech lead needs attention (%s). %s", proj, s("reason"), viewer)
	case "turn-stopped":
		proposal := ""
		if s("excerpt") != "" {
			proposal = " Proposal: " + s("excerpt")
		}
		return fmt.Sprintf("Project %s: tech lead turn ended.%s %s", proj, proposal, viewer)
	case "turn-started":
		return fmt.Sprintf("Project %s: tech lead turn started.", proj)
	case "tool-used":
		return fmt.Sprintf("Project %s: tool %s used.", proj, s("tool"))
	case "subagent-started":
		return fmt.Sprintf("Project %s: subagent %s started.", proj, s("agent_type"))
	case "subagent-stopped":
		return fmt.Sprintf("Project %s: subagent stopped.", proj)
	case "question-answered":
		if p["ok"] == true {
			return fmt.Sprintf("Project %s: answer injected for question #%s (ok).", proj, renderValue(p["question_event_id"]))
		}
		return fmt.Sprintf("Project %s: answer injected for question #%s (failed: %s).", proj, renderValue(p["question_event_id"]), s("error"))
	case "merge-approved":
		return fmt.Sprintf("Project %s (phase %s): %s merged into %s as %s, approved by %s.", proj, s("phase"), s("branch"), s("target"), s("merge_sha"), s("approved_by"))
	case "pr-opened":
		return fmt.Sprintf("Project %s: PR #%s opened (%s → %s). %s", proj, renderValue(p["pr_number"]), s("branch"), s("base"), s("pr_url"))
	case "gc-removed":
		return fmt.Sprintf("Project %s: worktree %s removed (branch %s, %s).", proj, s("worktree"), s("branch"), s("reason"))
	case "builder-launched":
		return fmt.Sprintf("Project %s: builder launched on %s (%s).", proj, s("runtime_model"), s("model"))
	case "mission-status-updated":
		return fmt.Sprintf("Project %s: mission status updated.", proj)
	case "mission-finished":
		return fmt.Sprintf("Project %s: mission finished.", proj)
	}
	return ""
}

// ToForwardBody projects one stored row into the shared forward shape.
func ToForwardBody(row core.WorkflowEventRow, viewerURL, sessionName string) ForwardBody {
	message := RenderMessage(row, viewerURL, sessionName)
	if row.Type == "question" || row.Type == "turn-stopped" || row.Type == "attention-needed" {
		message = fmt.Sprintf("Workflow event #%d\n%s", row.ID, message)
	}
	return ForwardBody{
		EventID: row.ID,
		Ts:      row.Ts,
		Type:    row.Type,
		Project: row.Project,
		RunID:   row.RunID,
		Role:    row.Role,
		Source:  row.Source,
		Emitter: row.Emitter,
		Message: message,
		Payload: core.ProjectPayload(row.Type, row.Payload),
	}
}
