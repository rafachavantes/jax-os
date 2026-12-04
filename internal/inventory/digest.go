package inventory

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strconv"
	"syscall"

	"github.com/rafachavantes/jax-os/internal/agentsettings"
	"github.com/rafachavantes/jax-os/internal/configedit"
)

func sourceBytes(roots Roots, executor Executor) ([]byte, error) {
	switch executor {
	case ExecutorClaude:
		return readBytes(filepath.Join(roots.ClaudeDir, "settings.json"))
	case ExecutorCodex:
		return readBytes(filepath.Join(roots.CodexDir, "config.toml"))
	case ExecutorOpenCode:
		overlay := filepath.Join(roots.OpenCodeDir, "opencode.jsonc")
		if _, err := os.Lstat(overlay); err == nil {
			return readBytes(overlay)
		}
		return readBytes(filepath.Join(roots.OpenCodeDir, "opencode.json"))
	case ExecutorAgy:
		return readBytes(filepath.Join(roots.AgyDir, "config.json"))
	}
	return nil, nil
}

func executorSourcePath(roots Roots, executor Executor) string {
	switch executor {
	case ExecutorClaude:
		return filepath.Join(roots.ClaudeDir, "settings.json")
	case ExecutorCodex:
		return filepath.Join(roots.CodexDir, "config.toml")
	case ExecutorOpenCode:
		if _, err := os.Lstat(filepath.Join(roots.OpenCodeDir, "opencode.jsonc")); err == nil {
			return filepath.Join(roots.OpenCodeDir, "opencode.jsonc")
		}
		return filepath.Join(roots.OpenCodeDir, "opencode.json")
	case ExecutorAgy:
		return filepath.Join(roots.AgyDir, "config.json")
	}
	return ""
}

func pathFingerprint(path string) ([]byte, error) {
	info, err := os.Lstat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return []byte("absent"), nil
		}
		return nil, configedit.Refuse("inventory-permissions")
	}
	if info.Mode()&os.ModeSymlink != 0 {
		target, err := os.Readlink(path)
		if err != nil {
			return nil, configedit.Refuse("inventory-permissions")
		}
		return append([]byte("link:"), []byte(target)...), nil
	}
	if info.Mode().IsRegular() {
		raw, err := readBytes(path)
		if err != nil {
			return nil, err
		}
		if raw == nil {
			return []byte("absent"), nil
		}
		return raw, nil
	}
	if info.IsDir() {
		digest := sha256.New()
		digest.Write([]byte("dir\x00"))
		digest.Write([]byte(strconv.FormatUint(uint64(infoSysIno(info)), 10)))
		digest.Write([]byte("\x00"))
		digest.Write([]byte(strconv.FormatUint(uint64(infoSysDev(info)), 10)))
		digest.Write([]byte("\x00"))
		names, err := children(path, nil)
		if err != nil {
			return nil, err
		}
		for _, name := range names {
			child := filepath.Join(path, name)
			digest.Write([]byte(name))
			digest.Write([]byte("\x00"))
			childInfo, err := os.Lstat(child)
			if err != nil {
				digest.Write([]byte("gone\x00"))
				continue
			}
			digest.Write([]byte(strconv.FormatUint(uint64(infoSysIno(childInfo)), 10)))
			digest.Write([]byte("\x00"))
			digest.Write([]byte(strconv.FormatUint(uint64(childInfo.Mode()), 10)))
			digest.Write([]byte("\x00"))
			digest.Write([]byte(strconv.FormatInt(childInfo.Size(), 10)))
			digest.Write([]byte("\x00"))
		}
		return digest.Sum(nil), nil
	}
	return nil, configedit.Refuse("inventory-not-file")
}

func infoSysIno(info os.FileInfo) uint64 {
	if sys, ok := info.Sys().(*syscall.Stat_t); ok {
		return sys.Ino
	}
	return 0
}

func infoSysDev(info os.FileInfo) uint64 {
	if sys, ok := info.Sys().(*syscall.Stat_t); ok {
		return uint64(sys.Dev)
	}
	return 0
}

func revisionWithSource(roots Roots, item Item, source []byte) string {
	raw := []byte("absent")
	sourcePath := executorSourcePath(roots, item.Executor)
	if item.Path != "" {
		if sourcePath != "" && filepath.Clean(item.Path) == filepath.Clean(sourcePath) {
			if source != nil {
				raw = source
			}
		} else {
			if fingerprint, err := pathFingerprint(item.Path); err == nil {
				raw = fingerprint
			}
		}
	}
	parts := [][]byte{
		[]byte("inventory-v2"),
		[]byte(item.Executor),
		[]byte(item.Kind),
		[]byte(item.Registration),
		raw,
	}
	if source != nil {
		parts = append(parts, source)
	} else {
		parts = append(parts, []byte("absent"))
	}
	digest := sha256.Sum256(joinParts(parts))
	return hex.EncodeToString(digest[:])
}

func joinParts(parts [][]byte) []byte {
	out := []byte{}
	for i, part := range parts {
		if i > 0 {
			out = append(out, 0)
		}
		out = append(out, part...)
	}
	return out
}

// RevisionFor computes an item's native revision digest.
func RevisionFor(roots Roots, item Item) string {
	source, err := sourceBytes(roots, item.Executor)
	if err != nil {
		return ""
	}
	return revisionWithSource(roots, item, source)
}

func openCodeSourceFromSet(set *agentsettings.SourceSet) []byte {
	if set == nil {
		return nil
	}
	if text := set.Texts["opencode.jsonc"]; text != nil {
		return []byte(*text)
	}
	if text := set.Texts["opencode.json"]; text != nil {
		return []byte(*text)
	}
	return nil
}

// revisionFromOpenCodeSet computes an OpenCode item's revision digest directly
// from an already-loaded SourceSet snapshot without re-reading config files.
func revisionFromOpenCodeSet(roots Roots, item Item, set *agentsettings.SourceSet) string {
	source := openCodeSourceFromSet(set)
	raw := []byte("absent")
	if item.Path != "" {
		clean := filepath.Clean(item.Path)
		jsonPath := filepath.Clean(filepath.Join(roots.OpenCodeDir, "opencode.json"))
		jsoncPath := filepath.Clean(filepath.Join(roots.OpenCodeDir, "opencode.jsonc"))
		switch clean {
		case jsonPath:
			if set != nil && set.Texts["opencode.json"] != nil {
				raw = []byte(*set.Texts["opencode.json"])
			}
		case jsoncPath:
			if set != nil && set.Texts["opencode.jsonc"] != nil {
				raw = []byte(*set.Texts["opencode.jsonc"])
			}
		default:
			if fingerprint, err := pathFingerprint(item.Path); err == nil {
				raw = fingerprint
			}
		}
	}
	parts := [][]byte{
		[]byte("inventory-v2"),
		[]byte(item.Executor),
		[]byte(item.Kind),
		[]byte(item.Registration),
		raw,
	}
	if source != nil {
		parts = append(parts, source)
	} else {
		parts = append(parts, []byte("absent"))
	}
	digest := sha256.Sum256(joinParts(parts))
	return hex.EncodeToString(digest[:])
}

// ManagedDisableDigestFrom digests a checked post-disable candidate.
func ManagedDisableDigestFrom(executor Executor, kind Kind, registration string, raw []byte) string {
	parts := [][]byte{[]byte("managed-disable-v1"), []byte(executor), []byte(kind), []byte(registration)}
	if raw == nil {
		parts = append(parts, []byte("absent"))
	} else {
		parts = append(parts, raw)
	}
	digest := sha256.Sum256(joinParts(parts))
	return hex.EncodeToString(digest[:])
}

// ManagedDisableDigest digests the relevant native source post-disable.
func ManagedDisableDigest(roots Roots, executor Executor, kind Kind, registration string) string {
	raw, _ := sourceBytes(roots, executor)
	return ManagedDisableDigestFrom(executor, kind, registration, raw)
}
