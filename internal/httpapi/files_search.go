package httpapi

import (
	"context"
	"errors"
	"net/http"

	"github.com/rafachavantes/jax-os/internal/files"
)

type searchWire struct {
	OK        bool              `json:"ok"`
	Data      []files.SearchHit `json:"data"`
	Truncated bool              `json:"truncated"`
}

type contentSearchWire struct {
	OK        bool               `json:"ok"`
	Data      []files.ContentHit `json:"data"`
	Truncated bool               `json:"truncated"`
}

type indexWire struct {
	OK             bool             `json:"ok"`
	Data           []files.IndexHit `json:"data"`
	Truncated      bool             `json:"truncated"`
	TruncatedRoots []string         `json:"truncatedRoots"`
	BuiltAt        string           `json:"builtAt"`
}

func isRequestCancelled(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

func validSearchQuery(q string) bool {
	return len(q) <= 256
}

func (s *Server) handleFilesSearch(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query().Get("q")
	if !validSearchQuery(q) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	roots, vaultUsable := s.resolveFileRoots()
	scope, ok := files.ParseScope(r.URL.Query().Get("scope"), roots.Repos)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	gated, ok := files.GateVaultScope(scope, vaultUsable)
	if !ok {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	result, err := files.SearchByName(r.Context(), roots, gated, q)
	if err != nil {
		if isRequestCancelled(err) {
			writeErr(w, http.StatusOK, "search cancelled")
			return
		}
		writeErr(w, http.StatusOK, "file search unavailable")
		return
	}
	writeJSON(w, http.StatusOK, searchWire{OK: true, Data: result.Hits, Truncated: result.Truncated})
}

func (s *Server) handleFilesContentSearch(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query().Get("q")
	if !validSearchQuery(q) {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	roots, vaultUsable := s.resolveFileRoots()
	scope, ok := files.ParseScope(r.URL.Query().Get("scope"), roots.Repos)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	gated, ok := files.GateVaultScope(scope, vaultUsable)
	if !ok {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	result, err := files.SearchContent(r.Context(), roots, gated, q, "rg")
	if err != nil {
		if isRequestCancelled(err) {
			writeErr(w, http.StatusOK, "search cancelled")
			return
		}
		writeErr(w, http.StatusOK, "content search unavailable")
		return
	}
	writeJSON(w, http.StatusOK, contentSearchWire{OK: true, Data: result.Hits, Truncated: result.Truncated})
}

func (s *Server) handleFilesIndex(w http.ResponseWriter, r *http.Request) {
	roots, vaultUsable := s.resolveFileRoots()
	scope, ok := files.ParseScope(r.URL.Query().Get("scope"), roots.Repos)
	if !ok {
		writeErr(w, http.StatusOK, "invalid payload")
		return
	}
	gated, ok := files.GateVaultScope(scope, vaultUsable)
	if !ok {
		writeErr(w, http.StatusOK, "disabled")
		return
	}
	key := files.IndexCacheKey(roots, gated)
	result, err := s.filesIndexCache.GetOrCompute(r.Context(), key, func(ctx context.Context) (files.IndexResult, error) {
		return files.BuildIndexUncached(ctx, roots, gated, s.opts.Now())
	})
	if err != nil {
		if isRequestCancelled(err) {
			writeErr(w, http.StatusOK, "search cancelled")
			return
		}
		writeCollectorErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, indexWire{
		OK:             true,
		Data:           result.Data,
		Truncated:      result.Truncated,
		TruncatedRoots: result.TruncatedRoots,
		BuiltAt:        result.BuiltAt,
	})
}
