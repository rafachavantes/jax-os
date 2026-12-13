package httpapi

import (
	"context"
	"net/http"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/integrations"
)

func (s *Server) handleMissionPrs(w http.ResponseWriter, r *http.Request) {
	scope := integrations.PrScopeMine
	if r.URL.Query().Get("scope") == "all" {
		scope = integrations.PrScopeAll
	}
	settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome)
	if err != nil || !settings.Integrations.Github {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok": true, "data": map[string]integrations.PrResult{},
		})
		return
	}
	scan, root, err := s.scanProjects(r.Context())
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	cacheKey := root + "\x00" + string(scope) + "\x00" + projectSetFingerprint(scan.Projects)
	results, err := s.prsCache.GetOrCompute(r.Context(), cacheKey, func(ctx context.Context) (map[string]integrations.PrResult, error) {
		res := integrations.GetPrsForProjects(ctx, s.hostRunner, root, scan.Projects, scope)
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return res, nil
	})
	if err != nil {
		writeCollectorErr(w, err)
		return
	}
	writeOK(w, results)
}

func (s *Server) handleTokensSubscriptions(w http.ResponseWriter, r *http.Request) {
	enabled := core.SubscriptionIntegrations{}
	if settings, err := core.ReadGeneralSettings(s.opts.JaxosHome, s.opts.UserHome); err == nil {
		enabled = settings.Integrations.EffectiveSubscriptions()
	}
	writeOK(w, s.subsCollector.Collect(r.Context(), enabled))
}
