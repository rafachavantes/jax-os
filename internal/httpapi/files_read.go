package httpapi

import (
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strconv"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/files"
)

// resolveFileRoots reads settings fresh per request and applies the repos
// fallback when the settings file is unreadable or malformed.
func (s *Server) resolveFileRoots() (files.Roots, bool) {
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	if err != nil {
		return files.Roots{Repos: filepath.Join(s.opts.UserHome, "repos"), Vault: nil}, false
	}
	vaultUsable := settings.Integrations.Vault && settings.VaultPath != nil && *settings.VaultPath != ""
	return files.Roots{Repos: settings.ReposRoot, Vault: settings.VaultPath}, vaultUsable
}

func rootBase(roots files.Roots, root files.Root) (string, bool) {
	switch root {
	case files.RootRepos:
		return roots.Repos, true
	case files.RootVault:
		if roots.Vault != nil {
			return *roots.Vault, true
		}
	}
	return "", false
}

// fileRequestRoot validates the root query parameter and the vault gate.
func (s *Server) fileRequestRoot(w http.ResponseWriter, r *http.Request) (files.Roots, files.Root, string, bool) {
	rootRaw := r.URL.Query().Get("root")
	if !files.IsValidRoot(rootRaw) {
		writeErr(w, http.StatusOK, "bad root")
		return files.Roots{}, "", "", false
	}
	roots, vaultUsable := s.resolveFileRoots()
	root := files.Root(rootRaw)
	if files.GateVaultRoot(root, vaultUsable) {
		writeErr(w, http.StatusOK, "disabled")
		return files.Roots{}, "", "", false
	}
	base, ok := rootBase(roots, root)
	if !ok {
		writeErr(w, http.StatusOK, "disabled")
		return files.Roots{}, "", "", false
	}
	return roots, root, base, true
}

func (s *Server) handleFilesTree(w http.ResponseWriter, r *http.Request) {
	_, _, base, ok := s.fileRequestRoot(w, r)
	if !ok {
		return
	}
	rel := r.URL.Query().Get("rel")
	if !files.ValidRel(rel, true) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	listing, err := files.ListDirAt(r.Context(), base, rel)
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, listing)
}

func (s *Server) handleFilesRead(w http.ResponseWriter, r *http.Request) {
	_, _, base, ok := s.fileRequestRoot(w, r)
	if !ok {
		return
	}
	rel := r.URL.Query().Get("rel")
	if !files.ValidRel(rel, false) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	result, err := files.ReadFileAt(base, rel)
	if err != nil {
		writeErr(w, http.StatusOK, "read failed")
		return
	}
	writeOK(w, result)
}

func writeRawReadError(w http.ResponseWriter, err error) {
	if errors.Is(err, files.ErrTooLarge) {
		writeErr(w, http.StatusOK, "too large")
		return
	}
	writeErr(w, http.StatusOK, "read failed")
}

func setInlineRawHeaders(w http.ResponseWriter, contentType string) {
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Security-Policy", "default-src 'none'; sandbox")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Disposition", "inline")
}

func streamFileRange(w http.ResponseWriter, file *os.File, start, length int64) {
	buf := make([]byte, files.StreamChunkSize)
	offset := start
	remaining := length
	for remaining > 0 {
		want := int64(len(buf))
		if remaining < want {
			want = remaining
		}
		n, err := file.ReadAt(buf[:want], offset)
		if n > 0 {
			if _, writeErr := w.Write(buf[:n]); writeErr != nil {
				return
			}
			offset += int64(n)
			remaining -= int64(n)
		}
		if err != nil {
			return
		}
	}
}

func (s *Server) handleFilesRaw(w http.ResponseWriter, r *http.Request) {
	_, _, base, ok := s.fileRequestRoot(w, r)
	if !ok {
		return
	}
	rel := r.URL.Query().Get("rel")
	if !files.ValidRel(rel, false) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}

	if imgMime, isImage := files.ImageMIME(rel); isImage {
		data, err := files.ReadRawPreviewAt(base, rel)
		if err != nil {
			writeRawReadError(w, err)
			return
		}
		setInlineRawHeaders(w, imgMime)
		w.Header().Set("Content-Length", strconv.Itoa(len(data)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(data)
		return
	}

	mediaMime, _, capBytes, isMedia := files.MediaMIME(rel)
	if !isMedia {
		writeErr(w, http.StatusOK, "unsupported type")
		return
	}
	verified, err := files.OpenVerifiedRegularAt(base, rel, capBytes)
	if err != nil {
		if errors.Is(err, files.ErrTooLarge) {
			writeErr(w, http.StatusRequestEntityTooLarge, "too large")
			return
		}
		writeErr(w, http.StatusOK, "read failed")
		return
	}
	defer func() { _ = verified.Close() }()

	rangeValues, rangePresent := r.Header["Range"]
	rng, satisfiable := files.ParseRange(rangeValues, rangePresent, verified.Size)
	if !satisfiable {
		w.Header().Del("Content-Type")
		w.Header().Set("Content-Range", "bytes */"+strconv.FormatInt(verified.Size, 10))
		w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
		return
	}

	setInlineRawHeaders(w, mediaMime)
	w.Header().Set("Accept-Ranges", "bytes")
	if rng != nil {
		length := rng.End - rng.Start + 1
		w.Header().Set("Content-Range", "bytes "+strconv.FormatInt(rng.Start, 10)+"-"+strconv.FormatInt(rng.End, 10)+"/"+strconv.FormatInt(verified.Size, 10))
		w.Header().Set("Content-Length", strconv.FormatInt(length, 10))
		w.WriteHeader(http.StatusPartialContent)
		streamFileRange(w, verified.File, rng.Start, length)
		return
	}
	w.Header().Set("Content-Length", strconv.FormatInt(verified.Size, 10))
	w.WriteHeader(http.StatusOK)
	streamFileRange(w, verified.File, 0, verified.Size)
}

func (s *Server) handleFilesDownload(w http.ResponseWriter, r *http.Request) {
	_, _, base, ok := s.fileRequestRoot(w, r)
	if !ok {
		return
	}
	rel := r.URL.Query().Get("rel")
	if !files.ValidRel(rel, false) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	verified, err := files.OpenVerifiedRegularAt(base, rel, 0)
	if err != nil {
		writeErr(w, http.StatusOK, "read failed")
		return
	}
	defer func() { _ = verified.Close() }()
	disposition, err := files.ContentDisposition(filepath.Base(rel))
	if err != nil {
		writeErr(w, http.StatusOK, "read failed")
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Content-Length", strconv.FormatInt(verified.Size, 10))
	w.Header().Set("Content-Disposition", disposition)
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusOK)
	streamFileRange(w, verified.File, 0, verified.Size)
}

func (s *Server) handleFilesZip(w http.ResponseWriter, r *http.Request) {
	_, root, base, ok := s.fileRequestRoot(w, r)
	if !ok {
		return
	}
	rel := r.URL.Query().Get("rel")
	if !files.ValidRel(rel, true) || !files.StrictRel(rel, true) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	plan, err := files.PlanZipAt(base, rel)
	if err != nil {
		if errors.Is(err, files.ErrZipTooLarge) {
			writeErr(w, http.StatusOK, "zip-too-large")
			return
		}
		writeErr(w, http.StatusOK, "zip unavailable")
		return
	}
	folderName := string(root)
	if rel != "" {
		folderName = filepath.Base(rel)
	}
	disposition, err := files.ContentDisposition(folderName + ".zip")
	if err != nil {
		writeErr(w, http.StatusOK, "zip unavailable")
		return
	}
	w.Header().Set("Content-Type", "application/zip")
	w.Header().Set("Content-Disposition", disposition)
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("X-Secrets-Excluded", strconv.Itoa(plan.SecretsExcluded))
	w.Header().Set("X-Zip-Entries", strconv.Itoa(len(plan.Entries)))
	w.WriteHeader(http.StatusOK)
	_ = files.StreamZip(w, plan.Entries, s.opts.Now())
}
