package workflow

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/host"
)

type AnswerAction struct {
	Kind  string
	Key   string
	Value string
}

// BuildAnswerActions turns parsed answers into the tmux key sequence.
func BuildAnswerActions(answers []core.QuestionAnswer, shapes []core.QuestionShape) []AnswerAction {
	byNumber := make(map[int]core.QuestionAnswer, len(answers))
	for _, answer := range answers {
		byNumber[answer.QuestionNumber] = answer
	}
	downs := func(count int) []AnswerAction {
		actions := make([]AnswerAction, 0, count)
		for i := 0; i < count; i++ {
			actions = append(actions, AnswerAction{Kind: "key", Key: "Down"})
		}
		return actions
	}
	actions := make([]AnswerAction, 0)
	for i, question := range shapes {
		answer, ok := byNumber[i+1]
		if !ok {
			panic("validated answer missing")
		}
		if answer.Kind == "text" {
			actions = append(actions, downs(question.OptionCount)...)
			actions = append(actions, AnswerAction{Kind: "literal", Value: answer.Value})
			if question.MultiSelect {
				actions = append(actions, AnswerAction{Kind: "key", Key: "Down"})
			}
			actions = append(actions, AnswerAction{Kind: "key", Key: "Enter"})
			continue
		}
		values := append([]int(nil), answer.Values...)
		sort.Ints(values)
		if !question.MultiSelect {
			actions = append(actions, downs(values[0]-1)...)
			actions = append(actions, AnswerAction{Kind: "key", Key: "Enter"})
			continue
		}
		focused := 1
		for _, value := range values {
			actions = append(actions, downs(value-focused)...)
			actions = append(actions, AnswerAction{Kind: "key", Key: "Space"})
			focused = value
		}
		actions = append(actions, downs(question.OptionCount-focused+2)...)
		actions = append(actions, AnswerAction{Kind: "key", Key: "Enter"})
	}
	if len(shapes) > 1 || (len(shapes) == 1 && shapes[0].MultiSelect) {
		actions = append(actions, AnswerAction{Kind: "key", Key: "Enter"})
	}
	return actions
}

const KeyInterval = 200 * time.Millisecond

// InjectErrors is the whitelist of failure messages the answer route may echo.
var InjectErrors = map[string]bool{
	"pane target is not live":             true,
	"tmux answer injection failed":        true,
	"reply sent, confirmation key failed": true,
	"codex queue cli missing":             true,
	"codex queue failed":                  true,
	"codex queue timeout":                 true,
	"invalid harness session":             true,
	"answer watcher not live":             true,
}

type AnswerInjectOptions struct {
	Runner       host.CmdRunner
	Pause        func(time.Duration)
	CommandGuard func(string) bool
}

func (o AnswerInjectOptions) runner() host.CmdRunner {
	if o.Runner == nil {
		return host.ExecRunner{}
	}
	return o.Runner
}

func (o AnswerInjectOptions) pause() func(time.Duration) {
	if o.Pause == nil {
		return time.Sleep
	}
	return o.Pause
}

// IsAgyCommand reports whether the pane's current command is the agy TUI.
func IsAgyCommand(cmd string) bool {
	return strings.ToLower(filepath.Base(cmd)) == "agy"
}

func IsClaudeCommand(cmd string) bool {
	base := baseCommand(cmd)
	return base == "claude" || (len(base) >= 6 && base[:6] == "claude")
}

func IsCodexCommand(cmd string) bool {
	base := baseCommand(cmd)
	return base == "codex" || (len(base) >= 5 && base[:5] == "codex")
}

func baseCommand(cmd string) string {
	return strings.ToLower(filepath.Base(cmd))
}

func assertLivePane(ctx context.Context, runner host.CmdRunner, pane, incarnation string, commandGuard func(string) bool) error {
	if !core.PaneRe.MatchString(pane) {
		return errors.New("pane target is not live")
	}
	panes, err := host.ListLivePanes(ctx, runner)
	if err != nil {
		return err
	}
	for _, live := range panes {
		if live.Pane != pane || live.Incarnation != incarnation || live.PaneDead {
			continue
		}
		if commandGuard != nil && !commandGuard(live.CurrentCommand) {
			return errors.New("pane target is not live")
		}
		return nil
	}
	return errors.New("pane target is not live")
}

func tmuxSendKeys(ctx context.Context, runner host.CmdRunner, args ...string) error {
	_, err := runner.Run(ctx, host.Command{Name: "tmux", Args: args, Timeout: 5 * time.Second, MaxBytes: 1 << 20})
	return err
}

// InjectStructuredAnswer types the generated key sequence into the pane.
func InjectStructuredAnswer(ctx context.Context, pane, incarnation string, shapes []core.QuestionShape, answers []core.QuestionAnswer, opts AnswerInjectOptions) error {
	runner := opts.runner()
	if err := assertLivePane(ctx, runner, pane, incarnation, opts.CommandGuard); err != nil {
		return errors.New("pane target is not live")
	}
	for _, action := range BuildAnswerActions(answers, shapes) {
		var args []string
		if action.Kind == "literal" {
			args = []string{"send-keys", "-t", pane, "-l", "--", action.Value}
		} else {
			args = []string{"send-keys", "-t", pane, action.Key}
		}
		if err := tmuxSendKeys(ctx, runner, args...); err != nil {
			return errors.New("tmux answer injection failed")
		}
		opts.pause()(KeyInterval)
	}
	return nil
}

// InjectFreeformTmux normalizes newlines, sends one literal line, then Enter.
func InjectFreeformTmux(ctx context.Context, pane, text, incarnation string, opts AnswerInjectOptions) error {
	runner := opts.runner()
	if err := assertLivePane(ctx, runner, pane, incarnation, opts.CommandGuard); err != nil {
		return errors.New("pane target is not live")
	}
	clean := normalizeFreeform(text)
	if err := tmuxSendKeys(ctx, runner, "send-keys", "-t", pane, "-l", "--", clean); err != nil {
		return errors.New("tmux answer injection failed")
	}
	opts.pause()(KeyInterval)
	if err := tmuxSendKeys(ctx, runner, "send-keys", "-t", pane, "Enter"); err != nil {
		return errors.New("tmux answer injection failed")
	}
	return nil
}

func normalizeFreeform(text string) string {
	out := make([]byte, 0, len(text))
	for i := 0; i < len(text); i++ {
		if text[i] == '\r' || text[i] == '\n' {
			out = append(out, ' ')
			for i+1 < len(text) && (text[i+1] == '\r' || text[i+1] == '\n') {
				i++
			}
			continue
		}
		out = append(out, text[i])
	}
	return string(out)
}

const WatchDeadlineSeconds = 14280

// IsAnswerWatcherAlive checks the .armed marker's existence and age.
func IsAnswerWatcherAlive(jaxosHome, sessionID string, eventID int64, now time.Time) bool {
	if !core.UUIDRe.MatchString(sessionID) {
		return false
	}
	info, err := os.Stat(filepath.Join(jaxosHome, "callbacks", sessionID, "answer-"+formatEventID(eventID)+".armed"))
	if err != nil {
		return false
	}
	return now.Sub(info.ModTime()) < WatchDeadlineSeconds*time.Second
}

// WriteAnswerLine writes the answer mailbox file atomically.
func WriteAnswerLine(jaxosHome, sessionID string, eventID int64, text string) error {
	if !core.UUIDRe.MatchString(sessionID) {
		return errors.New("invalid harness session")
	}
	dir := filepath.Join(jaxosHome, "callbacks", sessionID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	dest := filepath.Join(dir, "answer-"+formatEventID(eventID)+".answer")
	tmp := dest + ".tmp"
	if err := os.WriteFile(tmp, []byte(text), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, dest)
}

func formatEventID(id int64) string {
	if id == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for id > 0 {
		i--
		buf[i] = byte('0' + id%10)
		id /= 10
	}
	return string(buf[i:])
}
