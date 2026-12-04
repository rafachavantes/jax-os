package agentsettings

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/rafachavantes/jax-os/internal/configedit"
)

// Paths carries every native file this package touches.
type Paths struct {
	Settings      string
	Lock          string
	Env           string
	Auth          string
	OpenCodeJSON  string
	OpenCodeJSONC string
	OpenCodeDir   string
	JaxosHome     string
}

// DefaultPaths derives the fixed managed locations.
func DefaultPaths(jaxosHome, userHome string) Paths {
	dataHome := os.Getenv("XDG_DATA_HOME")
	if dataHome == "" {
		dataHome = filepath.Join(userHome, ".local", "share")
	}
	opencodeDir := filepath.Join(userHome, ".config", "opencode")
	return Paths{
		Settings:      filepath.Join(jaxosHome, "agent-settings.json"),
		Lock:          filepath.Join(jaxosHome, "agent-settings.lock"),
		Env:           filepath.Join(jaxosHome, ".env"),
		Auth:          filepath.Join(dataHome, "opencode", "auth.json"),
		OpenCodeJSON:  filepath.Join(opencodeDir, "opencode.json"),
		OpenCodeJSONC: filepath.Join(opencodeDir, "opencode.jsonc"),
		OpenCodeDir:   opencodeDir,
		JaxosHome:     jaxosHome,
	}
}

// checkSymlinkParents rejects any symlinked ancestor, optionally tolerating
// components that do not exist yet.
func checkSymlinkParents(path string, allowMissing bool) error {
	current := filepath.Dir(path)
	for {
		info, err := os.Lstat(current)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) && allowMissing {
				if current == filepath.Dir(current) {
					return nil
				}
				current = filepath.Dir(current)
				continue
			}
			return configedit.Refuse("agent-settings-permissions")
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return configedit.Refuse("agent-settings-symlink")
		}
		if current == filepath.Dir(current) {
			return nil
		}
		current = filepath.Dir(current)
	}
}

// ReadSettings reads and validates agent-settings.json, returning (nil, nil)
// when the file is absent.
func ReadSettings(path string) (*AgentSettings, error) {
	info, err := os.Lstat(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			if err := checkSymlinkParents(path, true); err != nil {
				return nil, err
			}
			return nil, nil
		}
		return nil, configedit.Refuse("agent-settings-permissions")
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return nil, configedit.Refuse("agent-settings-symlink")
	}
	if !info.Mode().IsRegular() {
		return nil, configedit.Refuse("agent-settings-not-file")
	}
	if info.Mode().Perm() != 0o600 || info.Sys().(*syscall.Stat_t).Uid != uint32(os.Getuid()) {
		return nil, configedit.Refuse("agent-settings-permissions")
	}
	if err := checkSymlinkParents(path, false); err != nil {
		return nil, err
	}
	raw, err := configedit.ReadFileProtected(path)
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, nil
	}
	return DecodeAgentSettings(raw)
}

// SourceSet is the loaded pair of OpenCode config documents.
type SourceSet struct {
	Texts   map[string]*string
	Values  map[string]map[string]any
	Ordered map[string]configedit.Object
}

// LoadSources reads and parses opencode.json/opencode.jsonc.
func LoadSources(paths Paths) (*SourceSet, error) {
	set := &SourceSet{
		Texts:   map[string]*string{},
		Values:  map[string]map[string]any{},
		Ordered: map[string]configedit.Object{},
	}
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		path := paths.OpenCodeJSON
		if name == "opencode.jsonc" {
			path = paths.OpenCodeJSONC
		}
		raw, err := configedit.ReadFileCapped(path, SourceCap, "agent-settings")
		if err != nil {
			return nil, err
		}
		if raw == nil {
			set.Texts[name] = nil
			set.Values[name] = nil
			set.Ordered[name] = nil
			continue
		}
		text := string(raw)
		value, err := configedit.ParseJSONObject(text, name == "opencode.jsonc")
		if err != nil {
			return nil, err
		}
		ordered, err := configedit.ParseJSONObjectOrdered(text, name == "opencode.jsonc")
		if err != nil {
			return nil, err
		}
		set.Texts[name] = &text
		set.Values[name] = value
		set.Ordered[name] = ordered
	}
	return set, nil
}

// SourceTokens computes the editor source revision tokens.
func SourceTokens(paths Paths) (SourceRevisions, error) {
	var sources SourceRevisions
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		path := paths.OpenCodeJSON
		if name == "opencode.jsonc" {
			path = paths.OpenCodeJSONC
		}
		token, err := configedit.SourceToken(path, SourceCap, "agent-settings")
		if err != nil {
			return SourceRevisions{}, err
		}
		if name == "opencode.json" {
			sources.OpenCodeJSON = token
		} else {
			sources.OpenCodeJSONC = token
		}
	}
	return sources, nil
}

// EditorRevision reads the optimistic concurrency token.
func EditorRevisionOf(paths Paths) (EditorRevision, error) {
	settings, err := ReadSettings(paths.Settings)
	if err != nil {
		return EditorRevision{}, err
	}
	sources, err := SourceTokens(paths)
	if err != nil {
		return EditorRevision{}, err
	}
	revision := "absent"
	if settings != nil {
		revision = settings.Revision
	}
	return EditorRevision{Settings: revision, Sources: sources}, nil
}

func parseEnvText(text string) map[string]string {
	out := map[string]string{}
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") || !strings.Contains(line, "=") {
			continue
		}
		key, value, _ := strings.Cut(line, "=")
		key = strings.TrimSpace(key)
		value = strings.TrimSpace(value)
		if _, exists := out[key]; exists {
			continue
		}
		if len(value) >= 2 && (value[0] == '"' || value[0] == '\'') && value[len(value)-1] == value[0] {
			value = value[1 : len(value)-1]
		}
		out[key] = value
	}
	return out
}

// ReadEnvFile reads $JAXOS_HOME/.env values. Strict mode mirrors the builder
// credential reader: missing or unreadable files are a permissions refusal.
func ReadEnvFile(path string, strict bool) (map[string]string, error) {
	info, err := os.Lstat(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) && !strict {
			return map[string]string{}, nil
		}
		return nil, configedit.Refuse("agent-settings-permissions")
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return nil, configedit.Refuse("agent-settings-symlink")
	}
	if !info.Mode().IsRegular() {
		return nil, configedit.Refuse("agent-settings-not-file")
	}
	if info.Mode().Perm() != 0o600 || info.Sys().(*syscall.Stat_t).Uid != uint32(os.Getuid()) {
		return nil, configedit.Refuse("agent-settings-permissions")
	}
	raw, err := configedit.ReadFileCapped(path, SettingsCap, "agent-settings")
	if err != nil {
		return nil, err
	}
	if raw == nil {
		return map[string]string{}, nil
	}
	return parseEnvText(string(raw)), nil
}

func envFileValue(path, name string) (string, error) {
	values, err := ReadEnvFile(path, false)
	if err != nil {
		return "", err
	}
	return values[name], nil
}

type authEntry struct {
	kind string
	key  string
}

func readAuthFile(path string) (string, map[string]authEntry) {
	raw, err := configedit.ReadFileCapped(path, SourceCap, "agent-settings")
	if err != nil {
		return "unreadable", nil
	}
	if raw == nil {
		return "missing", nil
	}
	parsed, err := configedit.ParseJSONObject(string(raw), false)
	if err != nil {
		return "unreadable", nil
	}
	entries := map[string]authEntry{}
	for cid, value := range parsed {
		row, ok := value.(map[string]any)
		if !ok {
			continue
		}
		kind, _ := row["type"].(string)
		if kind == "oauth" {
			entries[cid] = authEntry{kind: "oauth"}
		} else if kind == "api" {
			if key, ok := row["key"].(string); ok && key != "" {
				entries[cid] = authEntry{kind: "api-key", key: key}
			}
		}
	}
	return "ok", entries
}

// ReadCredential resolves a provider credential, never returning it over HTTP.
func ReadCredential(paths Paths, binding CredentialRef, connection string) (string, error) {
	if binding.Kind == "env" {
		envName := binding.Env
		if !IsValidCredentialEnvName(envName) {
			return "", malformed()
		}
		values, err := ReadEnvFile(paths.Env, true)
		if err != nil {
			return "", err
		}
		value := values[envName]
		if value == "" {
			return "", malformed()
		}
		return value, nil
	}
	if binding.Kind != "native" {
		return "", malformed()
	}
	set, err := LoadSources(paths)
	if err != nil {
		return "", err
	}
	native := sourceNative(set, connection)
	options, _ := native["options"].(map[string]any)
	key, hasKey := options["apiKey"]
	if hasKey {
		if name, ok := envRefName(key); ok {
			values, err := ReadEnvFile(paths.Env, false)
			if err != nil {
				return "", err
			}
			if value := values[name]; value != "" {
				return value, nil
			}
			return "", malformed()
		}
		if text, ok := key.(string); ok && text != "" {
			return text, nil
		}
	}
	status, entries := readAuthFile(paths.Auth)
	if status == "ok" {
		if entry, ok := entries[connection]; ok && entry.kind == "api-key" && entry.key != "" {
			return entry.key, nil
		}
	}
	return "", malformed()
}

func envRefName(value any) (string, bool) {
	switch v := value.(type) {
	case string:
		trimmed := strings.TrimSpace(v)
		if strings.HasPrefix(trimmed, "{env:") && strings.HasSuffix(trimmed, "}") {
			return strings.TrimSuffix(strings.TrimPrefix(trimmed, "{env:"), "}"), true
		}
	case map[string]any:
		if name, ok := v["env"].(string); ok {
			return name, true
		}
	}
	return "", false
}

func sourceNative(set *SourceSet, connection string) map[string]any {
	native := map[string]any{}
	for _, name := range []string{"opencode.json", "opencode.jsonc"} {
		value := set.Values[name]
		if value == nil {
			continue
		}
		providers, _ := value["provider"].(map[string]any)
		row, _ := providers[connection].(map[string]any)
		if row != nil {
			native = row
		}
	}
	return native
}
