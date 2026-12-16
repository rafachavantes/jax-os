package httpapi

import (
	"bytes"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"syscall"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
	"github.com/rafachavantes/jax-os/internal/files"
)

const (
	writeJSONCap  = 16 * 1024 * 1024
	uploadBodyCap = files.UploadCap + 64*1024
)

var (
	hexHashRe       = regexp.MustCompile(`^[a-fA-F0-9]{64}$`)
	contentLengthRe = regexp.MustCompile(`^\d+$`)
)

// mapFileEffect translates files-layer errors into the audited mutation
// rejection contract (src/server/mutations.ts fileEffect).
func mapFileEffect(err error) error {
	if err == nil {
		return nil
	}
	var rejected *files.RejectedError
	if errors.As(err, &rejected) {
		return &db.MutationRejectedError{Message: rejected.Message}
	}
	switch {
	case errors.Is(err, files.ErrDestExists), errors.Is(err, syscall.EEXIST):
		return &db.MutationRejectedError{Message: "already exists"}
	case errors.Is(err, syscall.ENOTEMPTY):
		return &db.MutationRejectedError{Message: "directory not empty"}
	case errors.Is(err, files.ErrChangedOnDisk):
		return &db.MutationRejectedError{Message: "changed on disk"}
	case errors.Is(err, files.ErrOutsideAllowlist):
		return &db.MutationRejectedError{Message: "outside allowlist"}
	case errors.Is(err, files.ErrBadName):
		return &db.MutationRejectedError{Message: "bad name"}
	case errors.Is(err, files.ErrSymlinkSource):
		return &db.MutationRejectedError{Message: "symlink source"}
	case errors.Is(err, syscall.ENOENT), errors.Is(err, syscall.ENOTDIR), errors.Is(err, syscall.EACCES),
		errors.Is(err, syscall.EPERM), errors.Is(err, syscall.EISDIR):
		return &db.MutationRejectedError{Message: "file operation refused"}
	}
	return err
}

func mutationPathApplied[T any](out db.RunMutationOutcome[T]) bool {
	return out.OK || out.Effect == core.MutationEffectApplied
}

func mutationFailureBody[T any](out db.RunMutationOutcome[T]) map[string]any {
	return map[string]any{
		"ok":     false,
		"code":   string(out.Code),
		"effect": string(out.Effect),
		"audit":  string(out.Audit),
		"error":  out.Error,
	}
}

// writeRoot resolves and gates a validated root field after payload checks.
func (s *Server) writeRoot(w http.ResponseWriter, rootRaw string) (string, files.Root, bool) {
	roots, vaultUsable := s.resolveFileRoots()
	root := files.Root(rootRaw)
	if files.GateVaultRoot(root, vaultUsable) {
		writeErr(w, http.StatusOK, "disabled")
		return "", "", false
	}
	base, ok := rootBase(roots, root)
	if !ok {
		writeErr(w, http.StatusOK, "disabled")
		return "", "", false
	}
	return base, root, true
}

func (s *Server) mutationTimestamp() string {
	return core.FormatTS(s.opts.Now())
}

func (s *Server) handleFilesWrite(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, writeJSONCap)
	if !ok {
		return
	}
	rootRaw, rootOK := decodeStrictString(obj["root"])
	rel, relOK := decodeStrictString(obj["rel"])
	content, contentOK := decodeStrictString(obj["content"])
	baseHash, hashOK := decodeStrictString(obj["baseHash"])
	if !rootOK || !files.IsValidRoot(rootRaw) || !relOK || !files.ValidRel(rel, false) ||
		!contentOK || len(content) > files.ReadCap || !hashOK || !hexHashRe.MatchString(baseHash) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	base, root, ok := s.writeRoot(w, rootRaw)
	if !ok {
		return
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": "file-edit", "root": string(root), "rel": rel,
	}, func() (string, error) {
		hash, err := files.WriteFileAt(base, rel, []byte(content), strings.ToLower(baseHash))
		if err != nil {
			return "", mapFileEffect(err)
		}
		return hash, nil
	}, nil, nil, s.opts.Now())
	if out.OK {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "hash": out.Value})
		return
	}
	body := mutationFailureBody(out)
	if out.Value != "" {
		body["hash"] = out.Value
	}
	writeJSON(w, http.StatusOK, body)
}

func (s *Server) handleFilesCreate(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, smallJSONCap)
	if !ok {
		return
	}
	rootRaw, rootOK := decodeStrictString(obj["root"])
	relParentDir, relOK := decodeStrictString(obj["relParentDir"])
	basename, nameOK := decodeStrictString(obj["basename"])
	kind, kindOK := decodeStrictString(obj["kind"])
	if !rootOK || !files.IsValidRoot(rootRaw) || !relOK || !files.ValidRel(relParentDir, true) ||
		!nameOK || !files.ValidBasename(basename) || !kindOK || (kind != "file" && kind != "folder") {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	base, root, ok := s.writeRoot(w, rootRaw)
	if !ok {
		return
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": "file-create", "root": string(root),
		"relParentDir": relParentDir, "basename": basename, "entryKind": kind,
	}, func() (struct{}, error) {
		if err := files.CreateEntryAt(base, relParentDir, basename, kind); err != nil {
			return struct{}{}, mapFileEffect(err)
		}
		return struct{}{}, nil
	}, nil, nil, s.opts.Now())
	if mutationPathApplied(out) {
		s.filesIndexCache.Clear()
	}
	if out.OK {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
		return
	}
	writeJSON(w, http.StatusOK, mutationFailureBody(out))
}

func (s *Server) handleFilesRename(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, smallJSONCap)
	if !ok {
		return
	}
	rootRaw, rootOK := decodeStrictString(obj["root"])
	relFrom, fromOK := decodeStrictString(obj["relFrom"])
	relTo, toOK := decodeStrictString(obj["relTo"])
	lastSlash := strings.LastIndex(relTo, "/")
	toBase := relTo
	if lastSlash >= 0 {
		toBase = relTo[lastSlash+1:]
	}
	if !rootOK || !files.IsValidRoot(rootRaw) || !fromOK || !files.ValidRel(relFrom, false) ||
		!toOK || !files.ValidRel(relTo, false) || !files.ValidBasename(toBase) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	base, root, ok := s.writeRoot(w, rootRaw)
	if !ok {
		return
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": "file-rename", "root": string(root), "from": relFrom, "to": relTo,
	}, func() (struct{}, error) {
		if err := files.RenameEntryAt(base, relFrom, relTo); err != nil {
			return struct{}{}, mapFileEffect(err)
		}
		return struct{}{}, nil
	}, nil, nil, s.opts.Now())
	if mutationPathApplied(out) {
		s.filesIndexCache.Clear()
	}
	if out.OK {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
		return
	}
	writeJSON(w, http.StatusOK, mutationFailureBody(out))
}

func (s *Server) handleFilesDelete(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, smallJSONCap)
	if !ok {
		return
	}
	rootRaw, rootOK := decodeStrictString(obj["root"])
	rel, relOK := decodeStrictString(obj["rel"])
	if !rootOK || !files.IsValidRoot(rootRaw) || !relOK || !files.ValidRel(rel, false) || !files.StrictRel(rel, false) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	base, root, ok := s.writeRoot(w, rootRaw)
	if !ok {
		return
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": "file-delete", "root": string(root), "rel": rel,
	}, func() (files.TrashResult, error) {
		result, err := files.TrashEntryAt(base, rel, s.opts.Now())
		if err != nil {
			return files.TrashResult{}, mapFileEffect(err)
		}
		return result, nil
	}, func(value files.TrashResult) map[string]any {
		return map[string]any{"trashRel": value.TrashRel}
	}, nil, s.opts.Now())
	if mutationPathApplied(out) {
		s.filesIndexCache.Clear()
	}
	if out.OK {
		s.sweepExpiredTrash(r, base, root)
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "trashRel": out.Value.TrashRel})
		return
	}
	body := mutationFailureBody(out)
	if out.Value.TrashRel != "" {
		body["trashRel"] = out.Value.TrashRel
	}
	writeJSON(w, http.StatusOK, body)
}

func (s *Server) sweepExpiredTrash(r *http.Request, base string, root files.Root) {
	expired, err := files.SweepTrashAt(base, s.opts.Now())
	if err != nil {
		return
	}
	for _, entry := range expired {
		out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
			"ts": s.mutationTimestamp(), "kind": "trash-sweep", "root": string(root), "trashRel": entry.TrashRel,
		}, func() (struct{}, error) {
			if err := files.RemoveExpiredTrashEntryAt(entry.AbsPath); err != nil {
				return struct{}{}, mapFileEffect(err)
			}
			return struct{}{}, nil
		}, nil, nil, s.opts.Now())
		if !out.OK {
			break
		}
	}
}

func (s *Server) handleFilesTrashRestore(w http.ResponseWriter, r *http.Request) {
	obj, ok := readJSONObject(w, r, smallJSONCap)
	if !ok {
		return
	}
	rootRaw, rootOK := decodeStrictString(obj["root"])
	trashRel, trashOK := decodeStrictString(obj["trashRel"])
	_, origRel, parsedOK := files.ParseTrashRel(trashRel)
	if !rootOK || !files.IsValidRoot(rootRaw) || !trashOK || !parsedOK || !files.ValidRel(origRel, false) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	base, root, ok := s.writeRoot(w, rootRaw)
	if !ok {
		return
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": "file-trash-restore", "root": string(root), "trashRel": trashRel,
	}, func() (files.RestoreResult, error) {
		result, err := files.RestoreTrashEntryAt(base, trashRel)
		if err != nil {
			return files.RestoreResult{}, mapFileEffect(err)
		}
		return result, nil
	}, nil, nil, s.opts.Now())
	if mutationPathApplied(out) {
		s.filesIndexCache.Clear()
	}
	if out.OK {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "restoredRel": out.Value.RestoredRel})
		return
	}
	body := mutationFailureBody(out)
	if out.Value.RestoredRel != "" {
		body["restoredRel"] = out.Value.RestoredRel
	}
	writeJSON(w, http.StatusOK, body)
}

func (s *Server) handleFilesUpload(w http.ResponseWriter, r *http.Request) {
	if !requireSameOrigin(w, r) {
		return
	}
	declared := r.Header.Get("Content-Length")
	if declared == "" && r.ContentLength > 0 {
		declared = strconv.FormatInt(r.ContentLength, 10)
	}
	if !contentLengthRe.MatchString(declared) {
		writeErr(w, http.StatusOK, "invalid content length")
		return
	}
	length, err := strconv.ParseInt(declared, 10, 64)
	if err != nil || length <= 0 || length > uploadBodyCap {
		writeErr(w, http.StatusOK, "invalid content length")
		return
	}
	body, msg := readBodyCapped(r, uploadBodyCap)
	if msg != "" {
		writeErr(w, http.StatusOK, msg)
		return
	}
	mediaType, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mediaType != "multipart/form-data" || params["boundary"] == "" {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	reader := multipart.NewReader(bytes.NewReader(body), params["boundary"])
	var rootRaw, relParentDir, filename string
	var data []byte
	var haveRoot, haveRel, haveFile bool
	for {
		part, nextErr := reader.NextPart()
		if errors.Is(nextErr, io.EOF) {
			break
		}
		if nextErr != nil {
			writeErr(w, http.StatusOK, "invalid payload")
			return
		}
		switch part.FormName() {
		case "root":
			if !haveRoot {
				value, readErr := io.ReadAll(part)
				if readErr != nil {
					writeErr(w, http.StatusOK, "invalid payload")
					return
				}
				rootRaw = string(value)
				haveRoot = true
			}
		case "relParentDir":
			if !haveRel {
				value, readErr := io.ReadAll(part)
				if readErr != nil {
					writeErr(w, http.StatusOK, "invalid payload")
					return
				}
				relParentDir = string(value)
				haveRel = true
			}
		case "file":
			if !haveFile {
				filename = part.FileName()
				value, readErr := io.ReadAll(part)
				if readErr != nil {
					writeErr(w, http.StatusOK, "invalid payload")
					return
				}
				data = value
				haveFile = filename != ""
			}
		}
	}
	if !haveRoot || !files.IsValidRoot(rootRaw) || !files.ValidRel(relParentDir, true) ||
		!haveFile || len(data) > files.UploadCap || !files.ValidBasename(filename) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	base, root, ok := s.writeRoot(w, rootRaw)
	if !ok {
		return
	}
	out := db.RunMutation(r.Context(), s.opts.DB.Writer(), db.MutationEntry{
		"ts": s.mutationTimestamp(), "kind": "file-upload", "root": string(root),
		"relParentDir": relParentDir, "basename": filename,
	}, func() (struct{}, error) {
		if err := files.UploadFileAt(base, relParentDir, filename, data); err != nil {
			return struct{}{}, mapFileEffect(err)
		}
		return struct{}{}, nil
	}, nil, nil, s.opts.Now())
	if mutationPathApplied(out) {
		s.filesIndexCache.Clear()
	}
	if out.OK {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
		return
	}
	writeJSON(w, http.StatusOK, mutationFailureBody(out))
}
