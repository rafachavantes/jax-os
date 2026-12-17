package setup

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

// CmdResult is one injected command's captured outcome.
type CmdResult struct {
	Stdout   string
	Stderr   string
	ExitCode int
	Err      error
}

// CmdRunner runs one command and captures its streams.
type CmdRunner func(ctx context.Context, name string, args ...string) CmdResult

// Options carries every host dependency the installer touches so tests stay in
// t.TempDir() and never reach the real host.
type Options struct {
	UserHome  string
	JaxosHome string
	PathEnv   string
	UserName  string

	LookupEnv     func(string) (string, bool)
	Executable    func() (string, error)
	Run           CmdRunner
	PortAvailable func(host string, port int) bool
	Health        func(url string) (int, []byte, error)
	Now           func() time.Time

	Stdin                 io.Reader
	Stdout                io.Writer
	Stderr                io.Writer
	IsTTY                 bool
	OverrideFailedPrereqs bool
	OnProgress            func(stage, status, detail string)
}

func (o Options) emitProgress(stage, status, detail string) {
	if o.OnProgress != nil {
		o.OnProgress(stage, status, detail)
	}
}

func (o Options) validateHomes(g *guard) error {
	if o.UserHome == "" {
		return errors.New("setup-refused: userHome is empty")
	}
	if err := checkText("userHome", o.UserHome); err != nil {
		return fmt.Errorf("setup-refused: %w", err)
	}
	if o.JaxosHome == "" {
		return errors.New("setup-refused: jaxosHome is empty")
	}
	if err := checkText("jaxosHome", o.JaxosHome); err != nil {
		return fmt.Errorf("setup-refused: %w", err)
	}
	if err := g.checkComponents(o.UserHome); err != nil {
		return err
	}
	return g.checkComponents(o.JaxosHome)
}

// DefaultOptions wires the real host.
func DefaultOptions() Options {
	userHome, _ := os.UserHomeDir()
	lookup := os.LookupEnv
	userName := lookupOr(lookup, "USER", lookupOr(lookup, "LOGNAME", ""))
	return Options{
		UserHome:      userHome,
		JaxosHome:     core.JaxosHome("", lookupOr(lookup, "JAXOS_HOME", ""), userHome),
		PathEnv:       os.Getenv("PATH"),
		UserName:      userName,
		LookupEnv:     lookup,
		Executable:    os.Executable,
		Run:           execRunner,
		PortAvailable: portAvailable,
		Health:        httpHealth,
		Now:           time.Now,
		Stdin:         os.Stdin,
		Stdout:        os.Stdout,
		Stderr:        os.Stderr,
		IsTTY:         stdinIsTTY(),
	}
}

func lookupOr(lookup func(string) (string, bool), key, fallback string) string {
	if lookup != nil {
		if value, ok := lookup(key); ok && value != "" {
			return value
		}
	}
	return fallback
}

func execRunner(ctx context.Context, name string, args ...string) CmdResult {
	cmd := exec.CommandContext(ctx, name, args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	result := CmdResult{Stdout: stdout.String(), Stderr: stderr.String(), Err: err}
	if cmd.ProcessState != nil {
		result.ExitCode = cmd.ProcessState.ExitCode()
	} else if err == nil {
		result.ExitCode = 0
	}
	return result
}

func portAvailable(host string, port int) bool {
	listener, err := net.Listen("tcp", fmt.Sprintf("%s:%d", host, port))
	if err != nil {
		return false
	}
	_ = listener.Close()
	return true
}

func httpHealth(url string) (int, []byte, error) {
	client := &http.Client{Timeout: time.Second}
	resp, err := client.Get(url)
	if err != nil {
		return 0, nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	if err != nil {
		return resp.StatusCode, nil, err
	}
	return resp.StatusCode, body, nil
}

func stdinIsTTY() bool {
	info, err := os.Stdin.Stat()
	if err != nil {
		return false
	}
	return info.Mode()&os.ModeCharDevice != 0
}
