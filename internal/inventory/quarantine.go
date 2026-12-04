package inventory

import (
	"errors"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"

	"github.com/rafachavantes/jax-os/internal/configedit"
	"golang.org/x/sys/unix"
)

func insideScope(target string, scopes []string) bool {
	for _, scope := range scopes {
		if target == scope || strings.HasPrefix(target, scope+string(filepath.Separator)) {
			return true
		}
	}
	return false
}

func checkOutsideManagedScope(roots Roots, target string) error {
	resolved, err := filepath.EvalSymlinks(target)
	if err != nil {
		return configedit.Refuse("inventory-permissions")
	}
	scopes := []string{}
	for _, path := range []string{
		filepath.Join(roots.ClaudeDir, "skills"),
		filepath.Join(roots.CodexDir, "skills"),
		filepath.Join(roots.OpenCodeDir, "plugin"),
	} {
		scope, err := filepath.EvalSymlinks(path)
		if err != nil {
			scope = path
		}
		scopes = append(scopes, scope)
	}
	if !insideScope(resolved, scopes) {
		return configedit.Refuse("inventory-outside-scope")
	}
	return nil
}

func checkNoKnownReference(roots Roots, target string) error {
	real, err := filepath.EvalSymlinks(target)
	if err != nil {
		return configedit.Refuse("inventory-permissions")
	}
	known := []string{
		filepath.Join(roots.ClaudeDir, "skills"),
		filepath.Join(roots.ClaudeDir, "plugins", "cache"),
		filepath.Join(roots.CodexDir, "skills"),
		filepath.Join(roots.OpenCodeDir, "skills"),
		filepath.Join(roots.OpenCodeDir, "plugin"),
	}
	seen := 0
	var walk func(dir string) error
	walk = func(dir string) error {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return configedit.Refuse("inventory-permissions")
		}
		for _, entry := range entries {
			seen++
			if seen > ownershipWalkCap {
				return configedit.Refuse("inventory-too-large")
			}
			child := filepath.Join(dir, entry.Name())
			if child == target {
				continue
			}
			info, err := os.Lstat(child)
			if err != nil {
				return configedit.Refuse("inventory-permissions")
			}
			if info.Mode()&os.ModeSymlink != 0 {
				resolved, err := filepath.EvalSymlinks(child)
				if err != nil {
					if errors.Is(err, os.ErrNotExist) {
						continue
					}
					return configedit.Refuse("inventory-permissions")
				}
				if resolved == real || strings.HasPrefix(resolved, real+string(filepath.Separator)) {
					return configedit.Refuse("inventory-shared-origin")
				}
				continue
			}
			if info.IsDir() {
				if err := walk(child); err != nil {
					return err
				}
			}
		}
		return nil
	}
	for _, base := range known {
		info, err := os.Stat(base)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			return configedit.Refuse("inventory-permissions")
		}
		if !info.IsDir() {
			return configedit.Refuse("inventory-permissions")
		}
		if err := walk(base); err != nil {
			return err
		}
	}
	return nil
}

func checkSymlinkFreeTree(root string) error {
	if _, err := os.Lstat(root); err != nil {
		return configedit.Refuse("inventory-permissions")
	}
	seen := 0
	dirInos := map[[2]uint64]bool{}
	stack := []string{root}
	for len(stack) > 0 {
		current := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		info, err := os.Lstat(current)
		if err != nil {
			return configedit.Refuse("inventory-permissions")
		}
		seen++
		if seen > ownershipWalkCap {
			return configedit.Refuse("inventory-too-large")
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return configedit.Refuse("inventory-symlink")
		}
		stat, ok := info.Sys().(*syscall.Stat_t)
		if !ok || stat.Uid != uint32(os.Getuid()) {
			return configedit.Refuse("inventory-permissions")
		}
		if info.IsDir() {
			key := [2]uint64{uint64(stat.Dev), stat.Ino}
			if dirInos[key] {
				return configedit.Refuse("inventory-shared-origin")
			}
			dirInos[key] = true
			entries, err := os.ReadDir(current)
			if err != nil {
				return configedit.Refuse("inventory-permissions")
			}
			names := make([]string, 0, len(entries))
			for _, entry := range entries {
				names = append(names, entry.Name())
			}
			sort.Strings(names)
			for i := len(names) - 1; i >= 0; i-- {
				stack = append(stack, filepath.Join(current, names[i]))
			}
			continue
		}
		if info.Mode().IsRegular() {
			if stat.Nlink > 1 {
				return configedit.Refuse("inventory-shared-origin")
			}
			continue
		}
		return configedit.Refuse("inventory-not-file")
	}
	return nil
}

func ownershipProof(roots Roots, target string) error {
	if err := checkOutsideManagedScope(roots, target); err != nil {
		return err
	}
	if err := checkNoKnownReference(roots, target); err != nil {
		return err
	}
	return checkSymlinkFreeTree(target)
}

func quarantine(roots Roots, item Item, operationID, expectedRevision string) (string, error) {
	target := item.Path
	var info unix.Stat_t
	if err := unix.Lstat(target, &info); err != nil {
		return "", configedit.Refuse("inventory-permissions")
	}
	if info.Mode&unix.S_IFMT == unix.S_IFLNK {
		return "", configedit.Refuse("inventory-symlink")
	}
	if info.Mode&unix.S_IFMT != unix.S_IFDIR && info.Mode&unix.S_IFMT != unix.S_IFREG {
		return "", configedit.Refuse("inventory-not-file")
	}
	if err := ownershipProof(roots, target); err != nil {
		return "", err
	}
	destDir := filepath.Join(roots.JaxOS, "removed-tools", operationID)
	dest := filepath.Join(destDir, filepath.Base(target))
	claim, err := inventoryClaim(roots)
	if err != nil {
		return "", err
	}
	defer func() { _ = claim.Close() }()
	if RevisionFor(roots, item) != expectedRevision {
		return "", configedit.Refuse("inventory-source-changed")
	}
	if err := ownershipProof(roots, target); err != nil {
		return "", err
	}
	var now unix.Stat_t
	if err := unix.Lstat(target, &now); err != nil {
		return "", configedit.Refuse("inventory-permissions")
	}
	if now.Ino != info.Ino || now.Dev != info.Dev || now.Mode != info.Mode {
		return "", configedit.Refuse("inventory-source-changed")
	}
	parentFD, err := configedit.OpenDirNoFollow(filepath.Dir(target), false)
	if err != nil {
		return "", err
	}
	defer func() { _ = unix.Close(parentFD) }()
	if err := configedit.RequireSameDirectory(parentFD, filepath.Dir(target)); err != nil {
		return "", err
	}
	removedParent := filepath.Dir(destDir)
	removedFD, err := configedit.OpenDirNoFollow(removedParent, true)
	if err != nil {
		return "", err
	}
	defer func() { _ = unix.Close(removedFD) }()
	if err := configedit.RequireSameDirectory(removedFD, removedParent); err != nil {
		return "", err
	}
	if err := unix.Mkdirat(removedFD, filepath.Base(destDir), 0o700); err != nil {
		if errors.Is(err, unix.EEXIST) {
			return "", configedit.Refuse("inventory-destination-exists")
		}
		return "", configedit.Refuse("inventory-permissions")
	}
	destFD, err := configedit.OpenDirNoFollow(destDir, false)
	if err != nil {
		return "", err
	}
	defer func() { _ = unix.Close(destFD) }()
	if err := configedit.RequireSameDirectory(destFD, destDir); err != nil {
		return "", err
	}
	if err := configedit.RequireSameDirectory(parentFD, filepath.Dir(target)); err != nil {
		return "", err
	}
	name := filepath.Base(target)
	if err := unix.Renameat2(parentFD, name, destFD, name, unix.RENAME_NOREPLACE); err != nil {
		if errors.Is(err, unix.EXDEV) {
			return "", configedit.Refuse("inventory-cross-device")
		}
		if errors.Is(err, unix.EEXIST) || errors.Is(err, unix.ENOTEMPTY) {
			return "", configedit.Refuse("inventory-destination-exists")
		}
		return "", configedit.Refuse("inventory-permissions")
	}
	_ = unix.Fsync(destFD)
	_ = unix.Fsync(parentFD)
	_ = unix.Fsync(removedFD)
	return dest, nil
}
