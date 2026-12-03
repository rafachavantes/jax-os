package core

import (
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"golang.org/x/sys/unix"
)

// PreloadEnvKeys are the keys jaxos serve loads from $JAXOS_HOME/.env at boot.
var PreloadEnvKeys = []string{
	"LINEAR_API_KEY",
	"OPENCODE_GO_API_KEY",
	"TYPESAFE_API",
	"TTYD_RO_URL",
	"TTYD_RW_URL",
}

type EnvFileState string

const (
	EnvFileOK         EnvFileState = "ok"
	EnvFileMissing    EnvFileState = "missing"
	EnvFileNotRegular EnvFileState = "not-regular"
	EnvFileWrongOwner EnvFileState = "wrong-owner"
	EnvFileBadMode    EnvFileState = "bad-mode"
)

// JaxosHome resolves the state directory: CLI flag > non-empty JAXOS_HOME >
// <userHome>/.jax-os.
func JaxosHome(cliOverride, envJaxosHome, userHome string) string {
	if cliOverride != "" {
		return cliOverride
	}
	if envJaxosHome != "" {
		return envJaxosHome
	}
	return filepath.Join(userHome, ".jax-os")
}

func envFilePath(home string) string { return filepath.Join(home, ".env") }

// EnvFileStatus mirrors src/server/envFile.ts's lstat-based secure check.
func EnvFileStatus(home string) EnvFileState {
	info, err := os.Lstat(envFilePath(home))
	if err != nil {
		return EnvFileMissing
	}
	if !info.Mode().IsRegular() {
		return EnvFileNotRegular
	}
	if st, ok := info.Sys().(*syscall.Stat_t); ok {
		if st.Uid != uint32(unix.Geteuid()) {
			return EnvFileWrongOwner
		}
	}
	if info.Mode().Perm() != 0o600 {
		return EnvFileBadMode
	}
	return EnvFileOK
}

// ParseEnvValue scans top-to-bottom for the first line starting with
// "<key>=", trims with the ECMAScript whitespace set, and strips at most one
// pair of surrounding double quotes.
func ParseEnvValue(text, key string) (string, bool) {
	prefix := key + "="
	for _, line := range strings.Split(text, "\n") {
		if !strings.HasPrefix(line, prefix) {
			continue
		}
		v := TrimJSWhitespace(line[len(prefix):])
		if len(v) >= 2 && v[0] == '"' && v[len(v)-1] == '"' {
			v = v[1 : len(v)-1]
		}
		return v, true
	}
	return "", false
}

func readEnvText(home string) (string, bool) {
	if EnvFileStatus(home) != EnvFileOK {
		return "", false
	}
	b, err := os.ReadFile(envFilePath(home))
	if err != nil {
		return "", false
	}
	return string(b), true
}

// EnvSnapshot is the startup preload: process env (non-empty) wins, then
// $JAXOS_HOME/.env.
type EnvSnapshot struct {
	values map[string]string
}

// PreloadEnv fills the snapshot without overwriting non-empty process env
// values and skips the file entirely unless EnvFileStatus is "ok".
func PreloadEnv(home string, lookupEnv func(string) (string, bool)) *EnvSnapshot {
	text, fileOK := readEnvText(home)
	s := &EnvSnapshot{values: make(map[string]string, len(PreloadEnvKeys))}
	for _, key := range PreloadEnvKeys {
		if v, ok := lookupEnv(key); ok && v != "" {
			s.values[key] = v
			continue
		}
		if fileOK {
			if v, ok := ParseEnvValue(text, key); ok {
				s.values[key] = v
			}
		}
	}
	return s
}

func (s *EnvSnapshot) Get(key string) string {
	if s == nil {
		return ""
	}
	return s.values[key]
}

// HotReadVarWith resolves one var per call: an explicitly present process
// env value (even "") wins; otherwise read $JAXOS_HOME/.env fresh. The bool
// reports a non-empty resolved value.
func HotReadVarWith(home, key string, lookup func(string) (string, bool)) (string, bool) {
	if v, ok := lookup(key); ok {
		return v, v != ""
	}
	text, fileOK := readEnvText(home)
	if !fileOK {
		return "", false
	}
	v, _ := ParseEnvValue(text, key)
	return v, v != ""
}

// WebhookConfiguredWith reports whether both webhook vars resolve non-empty
// using hot-read precedence.
func WebhookConfiguredWith(home string, lookup func(string) (string, bool)) bool {
	url, _ := HotReadVarWith(home, "NOTIFICATION_WEBHOOK_URL", lookup)
	secret, _ := HotReadVarWith(home, "NOTIFICATION_WEBHOOK_SECRET", lookup)
	return url != "" && secret != ""
}
