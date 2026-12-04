package integrations

import (
	"encoding/json"
	"math"
	"sort"
	"strings"
	"time"
)

func jsonObject(v any) map[string]any {
	m, _ := v.(map[string]any)
	if m == nil {
		return map[string]any{}
	}
	return m
}

func jsonFloat(v any) (float64, bool) {
	f, ok := v.(float64)
	if !ok || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	return f, true
}

func jsonString(v any) (string, bool) {
	s, ok := v.(string)
	return s, ok
}

func jsonStringPtr(v any) *string {
	if s, ok := v.(string); ok {
		return &s
	}
	return nil
}

func roundPercent(v float64) int {
	return int(math.Round(v))
}

func pickField(o map[string]any, a, b string) any {
	if v, ok := o[a]; ok {
		return v
	}
	return o[b]
}

func claudeWindow(w any) *RateWindow {
	o, ok := w.(map[string]any)
	if !ok {
		return nil
	}
	u, ok := jsonFloat(o["utilization"])
	if !ok {
		return nil
	}
	resets := jsonStringPtr(o["resetsAt"])
	if resets == nil {
		resets = jsonStringPtr(o["resets_at"])
	}
	return &RateWindow{UsedPercent: roundPercent(u), ResetsAt: resets}
}

// ParseClaudeUsage maps the Anthropic OAuth usage payload.
func ParseClaudeUsage(j any, plan *string) ProviderUsage {
	o := jsonObject(j)
	models := make([]ModelUsage, 0)
	opus := claudeWindow(pickField(o, "sevenDayOpus", "seven_day_opus"))
	sonnet := claudeWindow(pickField(o, "sevenDaySonnet", "seven_day_sonnet"))
	if limits, ok := o["limits"].([]any); ok {
		for _, raw := range limits {
			e := jsonObject(raw)
			var name string
			nameOK := false
			if model, ok := jsonObject(e["scope"])["model"].(map[string]any); ok {
				name, nameOK = jsonString(model["display_name"])
			}
			pct, pctOK := jsonFloat(e["percent"])
			if e["kind"] == "weekly_scoped" && nameOK && name != "" && pctOK {
				models = append(models, ModelUsage{
					Name: name,
					Weekly: RateWindow{
						UsedPercent: roundPercent(pct),
						ResetsAt:    jsonStringPtr(e["resets_at"]),
					},
				})
			}
		}
	}
	legacy := func(name string, weekly *RateWindow) {
		if weekly == nil {
			return
		}
		for _, m := range models {
			if m.Name == name {
				return
			}
		}
		models = append(models, ModelUsage{Name: name, Weekly: *weekly})
	}
	legacy("Opus", opus)
	legacy("Sonnet", sonnet)
	return ProviderUsage{
		Provider: "anthropic",
		Plan:     plan,
		FiveHour: claudeWindow(pickField(o, "fiveHour", "five_hour")),
		Weekly:   claudeWindow(pickField(o, "sevenDay", "seven_day")),
		Models:   models,
	}
}

// ParseCodexUsage maps the ChatGPT wham/usage payload.
func ParseCodexUsage(j any) ProviderUsage {
	o := jsonObject(j)
	rl := jsonObject(o["rate_limit"])
	var fiveHour, weekly *RateWindow
	assign := func(w any, fallback string) {
		win, ok := w.(map[string]any)
		if !ok {
			return
		}
		pct, ok := jsonFloat(win["used_percent"])
		if !ok {
			pct, ok = jsonFloat(win["usage_percent"])
		}
		if !ok {
			return
		}
		var resetsAt *string
		if reset, ok := jsonFloat(win["reset_at"]); ok {
			stamp := time.UnixMilli(int64(reset * 1000)).UTC().Format("2006-01-02T15:04:05.000Z")
			resetsAt = &stamp
		}
		window := &RateWindow{UsedPercent: roundPercent(pct), ResetsAt: resetsAt}
		isWeek := fallback == "week"
		if secs, ok := jsonFloat(win["limit_window_seconds"]); ok {
			isWeek = secs >= 604800
		}
		if isWeek {
			if weekly == nil {
				weekly = window
			}
		} else if fiveHour == nil {
			fiveHour = window
		}
	}
	assign(rl["primary_window"], "five")
	assign(rl["secondary_window"], "week")
	return ProviderUsage{
		Provider: "codex",
		Plan:     jsonStringPtr(o["plan_type"]),
		FiveHour: fiveHour,
		Weekly:   weekly,
		Models:   []ModelUsage{},
	}
}

func goWindow(w any) *RateWindow {
	o, ok := w.(map[string]any)
	if !ok {
		return nil
	}
	pct, ok := jsonFloat(o["percent"])
	if !ok {
		return nil
	}
	return &RateWindow{UsedPercent: roundPercent(pct), ResetsAt: jsonStringPtr(o["resetsAt"])}
}

// ParseOpenCodeGoUsage maps the OpenCode GO usage payload (monthly only here).
func ParseOpenCodeGoUsage(j any) ProviderUsage {
	usage := jsonObject(jsonObject(j)["usage"])
	return ProviderUsage{
		Provider: "opencode",
		Plan:     nil,
		FiveHour: goWindow(usage["rolling"]),
		Weekly:   goWindow(usage["weekly"]),
		Monthly:  goWindow(usage["monthly"]),
		Models:   []ModelUsage{},
	}
}

type geminiCandidate struct {
	remaining float64
	resetsAt  *string
}

// ParseGeminiUsage picks the minimum remaining fraction per model family.
func ParseGeminiUsage(j any, plan *string) ProviderUsage {
	modelsRoot := jsonObject(jsonObject(j)["models"])
	keys := make([]string, 0, len(modelsRoot))
	for key := range modelsRoot {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	var gemini, other *geminiCandidate
	for _, key := range keys {
		entry := jsonObject(modelsRoot[key])
		quota, ok := entry["quotaInfo"].(map[string]any)
		if !ok {
			continue
		}
		fraction, ok := jsonFloat(quota["remainingFraction"])
		if !ok {
			continue
		}
		candidate := geminiCandidate{
			remaining: math.Min(1, math.Max(0, fraction)),
			resetsAt:  jsonStringPtr(quota["resetTime"]),
		}
		if strings.HasPrefix(key, "gemini") {
			if gemini == nil || candidate.remaining < gemini.remaining {
				c := candidate
				gemini = &c
			}
		} else if other == nil || candidate.remaining < other.remaining {
			c := candidate
			other = &c
		}
	}
	toWindow := func(c *geminiCandidate) RateWindow {
		return RateWindow{
			UsedPercent: roundPercent((1 - c.remaining) * 100),
			ResetsAt:    c.resetsAt,
		}
	}
	var fiveHour *RateWindow
	models := make([]ModelUsage, 0, 2)
	if gemini != nil {
		window := toWindow(gemini)
		fiveHour = &window
		models = append(models, ModelUsage{Name: "Gemini", Weekly: window})
	}
	if other != nil {
		models = append(models, ModelUsage{Name: "Claude / GPT", Weekly: toWindow(other)})
	}
	return ProviderUsage{
		Provider: "gemini",
		Plan:     plan,
		FiveHour: fiveHour,
		Weekly:   nil,
		Models:   models,
	}
}

func parseClaudePlan(raw []byte) *string {
	var root any
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil
	}
	oauth, ok := jsonObject(root)["claudeAiOauth"].(map[string]any)
	if !ok {
		return nil
	}
	return jsonStringPtr(oauth["subscriptionType"])
}

func parseCodexAccountID(raw []byte) *string {
	var root any
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil
	}
	tokens, ok := jsonObject(root)["tokens"].(map[string]any)
	if !ok {
		return nil
	}
	return jsonStringPtr(tokens["account_id"])
}

func parseGeminiPlan(j any) *string {
	o := jsonObject(j)
	tier := jsonObject(o["paidTier"])
	if name := jsonStringPtr(tier["name"]); name != nil {
		return name
	}
	return jsonStringPtr(jsonObject(o["currentTier"])["name"])
}
