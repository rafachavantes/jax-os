package setup

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
	"unicode"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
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

	Stdin  io.Reader
	Stdout io.Writer
	Stderr io.Writer
	IsTTY  bool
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

// Locales are the supported UI locales.
var Locales = []string{"pt-BR", "en-US"}

// AgentNames are the supported coding agents.
var AgentNames = []string{"claude", "codex", "opencode", "agy"}

// IntegrationNames are the optional Jax OS integrations.
var IntegrationNames = []string{"github", "linear", "webhook", "classifier", "ttyd", "vault"}

// SecretKeys is the allowlist of .env keys the installer may write.
var SecretKeys = []string{
	"LINEAR_API_KEY",
	"OPENCODE_GO_API_KEY",
	"NOTIFICATION_WEBHOOK_URL",
	"NOTIFICATION_WEBHOOK_SECRET",
	"TYPESAFE_API",
	"OPENROUTER_API_KEY_BUILDER",
	"TTYD_RO_URL",
	"TTYD_RW_URL",
}

// Config is the strict `--config` payload. Fields omitted by the user keep the
// DefaultConfig values, so a headless run still wires everything by default.
type Config struct {
	OwnerName      string            `json:"ownerName"`
	Locale         string            `json:"locale"`
	ReposRoot      string            `json:"reposRoot"`
	VaultPath      string            `json:"vaultPath"`
	Port           int               `json:"port"`
	Agents         []string          `json:"agents"`
	Integrations   []string          `json:"integrations"`
	Secrets        map[string]string `json:"secrets"`
	AgentSettings  *json.RawMessage  `json:"agentSettings"`
	InstallHooks   bool              `json:"installHooks"`
	InstallSkills  bool              `json:"installSkills"`
	InstallSystemd bool              `json:"installSystemd"`
	InstallShims   bool              `json:"installShims"`
}

// DefaultConfig is the headless baseline.
func DefaultConfig(userHome string) Config {
	return Config{
		Locale:         "en-US",
		ReposRoot:      filepath.Join(userHome, "repos"),
		Port:           3100,
		Secrets:        map[string]string{},
		InstallHooks:   true,
		InstallSkills:  true,
		InstallSystemd: true,
		InstallShims:   true,
	}
}

// DecodeConfig strictly decodes a JSON config over the defaults, rejecting
// unknown fields and trailing data.
func DecodeConfig(raw []byte, opts Options) (Config, error) {
	cfg := DefaultConfig(opts.UserHome)
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&cfg); err != nil {
		return Config{}, fmt.Errorf("config: %w", err)
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return Config{}, errors.New("config: trailing data after JSON object")
	}
	if err := cfg.Normalize(opts); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

// Normalize expands paths, fills defaults and validates the result.
func (c *Config) Normalize(opts Options) error {
	c.OwnerName = strings.TrimSpace(c.OwnerName)
	if c.Locale == "" {
		c.Locale = "en-US"
	}
	if c.ReposRoot == "" {
		c.ReposRoot = filepath.Join(opts.UserHome, "repos")
	}
	c.ReposRoot = expandHome(c.ReposRoot, opts.UserHome)
	if c.VaultPath != "" {
		c.VaultPath = expandHome(c.VaultPath, opts.UserHome)
	}
	if c.Secrets == nil {
		c.Secrets = map[string]string{}
	}
	if c.Agents == nil {
		c.Agents = DetectAgents(opts)
	}
	if c.VaultPath != "" && !containsValue(c.Integrations, "vault") {
		c.Integrations = append(c.Integrations, "vault")
	}
	return c.Validate()
}

// Validate checks every injected value before any write happens. Errors never
// include secret values, only key names.
func (c Config) Validate() error {
	if !containsValue(Locales, c.Locale) {
		return fmt.Errorf("config: locale must be one of %s", strings.Join(Locales, ", "))
	}
	if c.Port < 1 || c.Port > 65535 {
		return fmt.Errorf("config: port must be between 1 and 65535")
	}
	for name, value := range map[string]string{
		"ownerName": c.OwnerName,
		"reposRoot": c.ReposRoot,
		"vaultPath": c.VaultPath,
	} {
		if err := checkText(name, value); err != nil {
			return err
		}
	}
	for _, agent := range c.Agents {
		if !containsValue(AgentNames, agent) {
			return fmt.Errorf("config: unknown agent %q", agent)
		}
	}
	for _, integration := range c.Integrations {
		if !containsValue(IntegrationNames, integration) {
			return fmt.Errorf("config: unknown integration %q", integration)
		}
	}
	for key, value := range c.Secrets {
		if !containsValue(SecretKeys, key) {
			return fmt.Errorf("config: unknown secret key %q", key)
		}
		if strings.ContainsAny(value, "\r\n\x00") {
			return fmt.Errorf("config: secret %s must not contain newline, carriage return or NUL", key)
		}
	}
	if c.AgentSettings != nil {
		if _, err := agentsettings.DecodeAgentSettings(bytes.TrimSpace(*c.AgentSettings)); err != nil {
			return fmt.Errorf("config: invalid agentSettings: %w", err)
		}
	}
	return nil
}

func checkText(name, value string) error {
	if strings.ContainsRune(value, 0) {
		return fmt.Errorf("config: %s must not contain NUL", name)
	}
	for _, r := range value {
		if unicode.IsControl(r) {
			return fmt.Errorf("config: %s must not contain control characters", name)
		}
	}
	return nil
}

func expandHome(path, userHome string) string {
	if path == "~" {
		return userHome
	}
	if strings.HasPrefix(path, "~/") {
		return filepath.Join(userHome, path[2:])
	}
	return path
}

func containsValue(values []string, value string) bool {
	for _, candidate := range values {
		if candidate == value {
			return true
		}
	}
	return false
}

// DetectAgents returns the coding agents present on PathEnv or in their
// installer fallbacks.
func DetectAgents(opts Options) []string {
	detected := []string{}
	for _, name := range AgentNames {
		if core.IsCliPresent(name, opts.PathEnv, opts.UserHome) {
			detected = append(detected, name)
		}
	}
	return detected
}

// GeneralSettings maps the installer answers onto settings.json.
func (c Config) GeneralSettings() core.GeneralSettings {
	settings := core.DefaultSettings("")
	settings.OwnerName = c.OwnerName
	settings.Locale = c.Locale
	settings.ReposRoot = c.ReposRoot
	if c.VaultPath != "" {
		path := c.VaultPath
		settings.VaultPath = &path
	}
	settings.Integrations.Linear = containsValue(c.Integrations, "linear")
	settings.Integrations.Ttyd = containsValue(c.Integrations, "ttyd")
	settings.Integrations.Webhook = containsValue(c.Integrations, "webhook")
	settings.Integrations.Classifier = containsValue(c.Integrations, "classifier")
	settings.Integrations.Github = containsValue(c.Integrations, "github")
	settings.Integrations.Vault = c.VaultPath != ""
	settings.Integrations.Agents = core.AgentIntegrations{
		Claude:   containsValue(c.Agents, "claude"),
		Codex:    containsValue(c.Agents, "codex"),
		Opencode: containsValue(c.Agents, "opencode"),
		Agy:      containsValue(c.Agents, "agy"),
	}
	return settings
}

// Action is one planned or performed installation step. Detail never carries a
// secret value.
type Action struct {
	Kind   string
	Path   string
	Detail string
}

// Plan is the redacted record of what setup did (or would do).
type Plan struct {
	DryRun   bool
	Actions  []Action
	Warnings []string
}

func (p *Plan) Add(kind, path, detail string) {
	p.Actions = append(p.Actions, Action{Kind: kind, Path: path, Detail: detail})
}

func (p *Plan) Warn(message string) {
	p.Warnings = append(p.Warnings, message)
}

// Lines renders the plan one action per line.
func (p *Plan) Lines() []string {
	lines := make([]string, 0, len(p.Actions))
	for _, action := range p.Actions {
		prefix := action.Kind
		if p.DryRun {
			prefix = "would-" + prefix
		}
		line := prefix + ": " + action.Path
		if action.Detail != "" {
			line += " (" + action.Detail + ")"
		}
		lines = append(lines, line)
	}
	return lines
}

func loadConfigFile(path string) ([]byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("config: %w", err)
	}
	return raw, nil
}

// Warnings reports non-blocking configuration hazards.
func (c Config) Warnings() []string {
	if c.Port == 3000 {
		return []string{"config: port 3000 collides with the common dev-server default"}
	}
	return nil
}
