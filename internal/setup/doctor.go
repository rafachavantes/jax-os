package setup

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"strconv"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/flow"
)

// DoctorCard is the post-install health table plus the Tailscale connect card.
type DoctorCard struct {
	Lines        []string
	ExitCode     int
	TailnetHost  string
	ServeCommand string
	ConnectURL   string
}

// BuildDoctor runs the read-only doctor against the freshly installed paths.
func BuildDoctor(opts Options, cfg Config, preflight Preflight) DoctorCard {
	lookup := func(key string) string {
		if opts.LookupEnv == nil {
			return ""
		}
		value, _ := opts.LookupEnv(key)
		return value
	}
	environment := &flow.Env{
		LookupEnv:  lookup,
		UserHome:   opts.UserHome,
		JaxosHome:  opts.JaxosHome,
		RepoRoot:   filepath.Dir(opts.JaxosHome),
		APIBaseURL: fmt.Sprintf("http://127.0.0.1:%d", cfg.Port),
		Executable: opts.Executable,
		Which: func(name string) string {
			return ResolveTool(name, opts.PathEnv, opts.UserHome)
		},
	}
	health := opts.Health
	if health == nil {
		health = httpHealth
	}
	doctorOpts := &flow.DoctorOptions{
		LookupEnv:  lookup,
		Which:      environment.Which,
		Home:       opts.UserHome,
		RepoRoot:   environment.RepoRoot,
		EnvStatus:  func() core.EnvFileState { return core.EnvFileStatus(opts.JaxosHome) },
		Settings:   cfg.GeneralSettings(),
		SettingsOK: true,
		Executable: opts.Executable,
		Get: func(url string) (int, map[string]any, error) {
			status, body, err := health(url)
			if err != nil {
				return status, nil, err
			}
			var payload map[string]any
			if err := json.Unmarshal(body, &payload); err != nil {
				return status, nil, err
			}
			return status, payload, nil
		},
	}
	lines, code := flow.RunDoctor(environment, doctorOpts)
	host := preflight.TailnetHost
	card := DoctorCard{
		Lines:        lines,
		ExitCode:     code,
		TailnetHost:  host,
		ServeCommand: "tailscale serve --bg --https=8443 http://127.0.0.1:" + strconv.Itoa(cfg.Port),
	}
	if host != "" {
		card.ConnectURL = "https://" + host + ":8443"
	} else {
		card.ConnectURL = "https://<tailnet-host>:8443"
	}
	return card
}
