package core

import (
	"os"
	"path/filepath"

	"golang.org/x/sys/unix"
)

func executableFile(path string) bool {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return false
	}
	return unix.Access(path, unix.X_OK) == nil
}

// IsCliPresent mirrors src/server/collectors/cli-presence.ts: a regular
// executable on PATH, plus the opencode/agy installer fallbacks.
func IsCliPresent(name, pathEnv, userHome string) bool {
	for _, dir := range filepath.SplitList(pathEnv) {
		if dir == "" {
			continue
		}
		if executableFile(filepath.Join(dir, name)) {
			return true
		}
	}
	switch name {
	case "opencode":
		return executableFile(filepath.Join(userHome, ".opencode", "bin", "opencode"))
	case "agy":
		return executableFile(filepath.Join(userHome, ".local", "bin", "agy"))
	}
	return false
}
