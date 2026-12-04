package flow

import (
	"fmt"
	"strings"
)

func missionBaseURL(e *Env) string { return e.APIBaseURL + "/api/mission" }

func missionPost(e *Env, url string, payload map[string]any) (any, error) {
	status, decoded, err := e.post(url, payload)
	if err != nil {
		return nil, Refuse("mission-hub-unreachable")
	}
	if status < 200 || status >= 300 || decoded == nil || decoded["ok"] != true {
		if decoded != nil {
			if errorText, ok := decoded["error"].(string); ok && errorText != "" {
				return nil, Refuse(errorText)
			}
		}
		return nil, Refuse(fmt.Sprintf("mission-hub-rejected: %d", status))
	}
	return decoded["data"], nil
}

// RunMissionStart implements `mission start`.
func RunMissionStart(e *Env, name, goal string, milestones []string, autonomous bool) (string, error) {
	if len(milestones) == 0 {
		return "", Refuse("malformed milestone")
	}
	body := map[string]any{"name": name, "goal": goal, "milestones": milestones}
	if autonomous {
		body["autonomous"] = true
	}
	data, err := missionPost(e, missionBaseURL(e), body)
	if err != nil {
		return "", err
	}
	if m, ok := data.(map[string]any); ok {
		if id, ok := numericID(m["id"]); ok {
			return "mission " + id, nil
		}
	}
	return "mission started", nil
}

func numericID(v any) (string, bool) {
	switch n := v.(type) {
	case float64:
		if n == float64(int64(n)) {
			return fmt.Sprintf("%d", int64(n)), true
		}
		return fmt.Sprintf("%v", n), true
	case int64:
		return fmt.Sprintf("%d", n), true
	case int:
		return fmt.Sprintf("%d", n), true
	}
	return "", false
}

// RunMissionStatus implements `mission status <text>`.
func RunMissionStatus(e *Env, text string) error {
	_, err := missionPost(e, missionBaseURL(e)+"/status", map[string]any{"status_line": text})
	return err
}

// RunMissionMark implements `mission mark <milestone> <state>`.
func RunMissionMark(e *Env, milestone, state string) error {
	if state != "done" && state != "in-progress" {
		return Refuse("malformed state")
	}
	_, err := missionPost(e, missionBaseURL(e)+"/milestone", map[string]any{"milestone": milestone, "state": state})
	return err
}

// RunMissionFinish implements `mission done|cancel`.
func RunMissionFinish(e *Env, outcome string) error {
	_, err := missionPost(e, missionBaseURL(e)+"/finish", map[string]any{"outcome": outcome})
	return err
}

// RunMissionShow implements `mission show` (a failed GET is always
// mission-hub-unreachable, unlike the POST subcommands).
func RunMissionShow(e *Env) (string, error) {
	status, decoded, err := e.getURL(missionBaseURL(e) + "/current")
	if err != nil {
		return "", Refuse("mission-hub-unreachable")
	}
	if status < 200 || status >= 300 || decoded == nil || decoded["ok"] != true {
		return "", Refuse("mission-hub-unreachable")
	}
	return formatMissionShow(decoded["data"]), nil
}

func formatMissionShow(data any) string {
	if data == nil {
		return "no active mission"
	}
	m, ok := data.(map[string]any)
	if !ok {
		return "no active mission"
	}
	name := strValue(m, "name")
	goal := strValue(m, "goal")
	id, hasID := m["id"]
	if !hasID {
		id = "?"
	}
	mode := "normal"
	if autonomous, ok := m["autonomous"].(bool); ok && autonomous {
		mode = "autonomous"
	}
	lines := []string{
		name + ": " + goal,
		fmt.Sprintf("id: %v", id),
		"mode: " + mode,
		"status: " + strValue(m, "statusLine"),
	}
	marks := map[string]string{"done": "x", "in-progress": "~", "pending": " "}
	if milestones, ok := m["milestones"].([]any); ok {
		for _, item := range milestones {
			ms, ok := item.(map[string]any)
			if !ok {
				continue
			}
			mark := marks[strValue(ms, "state")]
			lines = append(lines, "  ["+mark+"] "+strValue(ms, "title"))
		}
	}
	return strings.Join(lines, "\n")
}
