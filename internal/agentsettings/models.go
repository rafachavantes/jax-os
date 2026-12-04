package agentsettings

import (
	"context"
	"encoding/json"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/rafachavantes/jax-os/internal/core"
)

const modelCatalogCap = 16 * 1024 * 1024

// ModelLister discovers one connection's built-in model catalog.
type ModelLister func(ctx context.Context, connection string) map[string]map[string]any

// SnapshotOptions injects the environment lookup and the optional built-in
// model catalog discovery.
type SnapshotOptions struct {
	LookupEnv   func(string) (string, bool)
	Context     context.Context
	ModelLister ModelLister
}

// MutationOptions injects context and optional built-in model catalog
// discovery for preview and apply operations.
type MutationOptions struct {
	Context     context.Context
	ModelLister ModelLister
}

var effortRank = map[string]int{
	"none":    0,
	"minimal": 1,
	"low":     2,
	"medium":  3,
	"high":    4,
	"xhigh":   5,
	"max":     6,
}

func sortEfforts(efforts []string) {
	sort.Slice(efforts, func(i, j int) bool {
		ri, oki := effortRank[efforts[i]]
		rj, okj := effortRank[efforts[j]]
		switch {
		case oki && okj:
			return ri < rj
		case oki:
			return true
		case okj:
			return false
		default:
			return efforts[i] < efforts[j]
		}
	})
}

func modelNPM(entry map[string]any) string {
	if entry == nil {
		return ""
	}
	if npm, ok := entry["npm"].(string); ok && npm != "" {
		return npm
	}
	if api, ok := entry["api"].(map[string]any); ok {
		if npm, ok := api["npm"].(string); ok && npm != "" {
			return npm
		}
	}
	return ""
}

var modelCatalogCache = core.NewSingleFlightCache[string, map[string]map[string]any](30*time.Second, 32)

func invalidateModelCatalog() { modelCatalogCache.Clear() }

func jsonInt(value any) (int64, bool) {
	switch v := value.(type) {
	case float64:
		if v != float64(int64(v)) {
			return 0, false
		}
		return int64(v), true
	case int64:
		return v, true
	case int:
		return int64(v), true
	case json.Number:
		parsed, err := v.Int64()
		return parsed, err == nil
	default:
		return 0, false
	}
}

func safeModelMeta(mid string, entry map[string]any) map[string]any {
	if entry == nil {
		return nil
	}
	out := map[string]any{"id": mid}
	if id, ok := entry["id"].(string); ok {
		out["id"] = id
	}
	if api, ok := entry["api"].(map[string]any); ok {
		if npm, ok := api["npm"].(string); ok {
			out["npm"] = npm
		}
	}
	if name, ok := entry["name"].(string); ok {
		out["name"] = name
	}
	if limit, ok := entry["limit"].(map[string]any); ok {
		contextSize, contextOK := jsonInt(limit["context"])
		outputSize, outputOK := jsonInt(limit["output"])
		if contextOK && outputOK {
			out["limit"] = map[string]any{"context": contextSize, "output": outputSize}
		}
	}
	if variants, ok := entry["variants"].(map[string]any); ok {
		out["variants"] = variants
	}
	if reasoning, ok := entry["reasoning"].(bool); ok {
		out["reasoning"] = reasoning
	}
	if toolCall, ok := entry["tool_call"].(bool); ok {
		out["tool_call"] = toolCall
	} else if capabilities, ok := entry["capabilities"].(map[string]any); ok {
		if toolCall, ok := capabilities["toolcall"].(bool); ok {
			out["tool_call"] = toolCall
		}
	}
	return out
}

// ParseVerboseModels scans `opencode models <cid> --verbose --pure` output,
// skipping non-JSON model-name header lines before and between objects.
func ParseVerboseModels(text string) map[string]map[string]any {
	if len(text) > modelCatalogCap {
		return map[string]map[string]any{}
	}
	out := map[string]map[string]any{}
	offset := 0
	for {
		index := strings.IndexByte(text[offset:], '{')
		if index < 0 {
			return out
		}
		start := offset + index
		decoder := json.NewDecoder(strings.NewReader(text[start:]))
		var value any
		if err := decoder.Decode(&value); err != nil {
			return map[string]map[string]any{}
		}
		offset = start + int(decoder.InputOffset())
		entry, ok := value.(map[string]any)
		if !ok {
			return map[string]map[string]any{}
		}
		id, ok := entry["id"].(string)
		if !ok {
			return map[string]map[string]any{}
		}
		if safe := safeModelMeta(id, entry); safe != nil {
			out[id] = safe
		}
	}
}

func catalogNPM(models map[string]map[string]any) string {
	found := ""
	for _, model := range models {
		npm := modelNPM(model)
		if npm == "" {
			return ""
		}
		if found == "" {
			found = npm
		} else if found != npm {
			return ""
		}
	}
	return found
}

// discoverCatalogs runs the bounded concurrent model discovery.
func discoverCatalogs(ctx context.Context, lister ModelLister, root string, cids []string) map[string]map[string]map[string]any {
	out := map[string]map[string]map[string]any{}
	if lister == nil || len(cids) == 0 {
		return out
	}
	if ctx == nil {
		ctx = context.Background()
	}
	var mu sync.Mutex
	var group sync.WaitGroup
	semaphore := make(chan struct{}, 4)
	for _, connection := range cids {
		connection := connection
		group.Add(1)
		go func() {
			defer group.Done()
			semaphore <- struct{}{}
			defer func() { <-semaphore }()
			key := root + "\x1f" + connection
			models, err := modelCatalogCache.GetOrCompute(ctx, key, func(context.Context) (map[string]map[string]any, error) {
				discovered := lister(ctx, connection)
				if discovered == nil {
					discovered = map[string]map[string]any{}
				}
				return discovered, nil
			})
			if err != nil {
				return
			}
			mu.Lock()
			out[connection] = models
			mu.Unlock()
		}()
	}
	group.Wait()
	return out
}

func catalogModelIDs(models map[string]map[string]any) []string {
	ids := make([]string, 0, len(models))
	for id := range models {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}
