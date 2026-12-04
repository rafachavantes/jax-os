package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"sort"
)

// GetNativeSourceStatuses returns the persisted per-source coverage rows.
func GetNativeSourceStatuses(ctx context.Context, reader *DbReader) ([]SourceCoverage, error) {
	out := []SourceCoverage{}
	err := reader.query(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx,
			"SELECT source, state, last_refresh, warnings, files_done, files_total FROM native_usage_sources ORDER BY source")
		if err != nil {
			return err
		}
		defer func() { _ = rows.Close() }()
		for rows.Next() {
			var source, state, warnings string
			var lastRefresh sql.NullInt64
			var filesDone, filesTotal int64
			if err := rows.Scan(&source, &state, &lastRefresh, &warnings, &filesDone, &filesTotal); err != nil {
				return err
			}
			status := SourceCoverage{Source: source, State: state, Warnings: parseWarningList(warnings)}
			if lastRefresh.Valid {
				value := lastRefresh.Int64
				status.LastRefresh = &value
			}
			if filesTotal > 0 {
				status.Progress = &SourceProgress{FilesDone: filesDone, FilesTotal: filesTotal}
			}
			out = append(out, status)
		}
		return rows.Err()
	})
	return out, err
}

func parseWarningList(raw string) []string {
	out := []string{}
	var parsed []any
	if err := json.Unmarshal([]byte(raw), &parsed); err != nil {
		return out
	}
	for _, value := range parsed {
		if text, ok := value.(string); ok {
			out = append(out, text)
		}
	}
	return out
}

// QueryTokensUsage builds the rolled-up snapshot for the requested window.
func QueryTokensUsage(ctx context.Context, reader *DbReader, params UsageQueryParams, nowSec int64) (*NativeUsageSnapshot, error) {
	startDay := ""
	endDay := ""
	if params.From != nil && params.To != nil {
		startDay = *params.From
		endDay = *params.To
	} else {
		period := params.Range
		startDay = dayOf(nowSec - int64(period-1)*86400)
		endDay = dayOf(nowSec)
	}

	var snapshot *NativeUsageSnapshot
	err := reader.query(ctx, func(conn *sql.Conn) error {
		var err error
		if params.From != nil && params.To != nil {
			var earliest sql.NullString
			if err := conn.QueryRowContext(ctx, "SELECT MIN(day) FROM native_usage_days").Scan(&earliest); err != nil {
				return err
			}
			if earliest.Valid && startDay < earliest.String {
				if earliest.String <= endDay {
					startDay = earliest.String
				} else {
					startDay = endDay
				}
			}
		}
		snapshot, err = buildUsageSnapshot(ctx, conn, startDay, endDay, params, nowSec)
		return err
	})
	if err != nil {
		return nil, err
	}
	return snapshot, nil
}

func buildUsageSnapshot(ctx context.Context, conn *sql.Conn, startDay, endDay string, params UsageQueryParams, nowSec int64) (*NativeUsageSnapshot, error) {
	where, paramsAll := usageFilterWhere(startDay, endDay, params)

	totals, err := queryUsageTotals(ctx, conn, where, paramsAll)
	if err != nil {
		return nil, err
	}
	dailyRows, err := queryUsageDailyRows(ctx, conn, where, paramsAll)
	if err != nil {
		return nil, err
	}
	facetRows, err := queryUsageFacetRows(ctx, conn, where, paramsAll)
	if err != nil {
		return nil, err
	}
	daily, err := buildDailySeries(startDay, endDay, dailyRows)
	if err != nil {
		return nil, err
	}
	agg, err := aggregateUsageFacets(facetRows)
	if err != nil {
		return nil, err
	}
	sessions, err := queryUsageSessions(ctx, conn, where, paramsAll)
	if err != nil {
		return nil, err
	}
	filters, err := queryUsageFilterOptions(ctx, conn)
	if err != nil {
		return nil, err
	}
	var earliest sql.NullString
	if err := conn.QueryRowContext(ctx, "SELECT MIN(day) FROM native_usage_days").Scan(&earliest); err != nil {
		return nil, err
	}
	projectTotals, err := queryUsageProjectTotals(ctx, conn)
	if err != nil {
		return nil, err
	}
	sourceByHarness, err := querySourceCoverageMap(ctx, conn)
	if err != nil {
		return nil, err
	}

	sources := make([]SourceCoverage, 0, len(UsageHarnesses))
	for _, harness := range UsageHarnesses {
		status, ok := sourceByHarness[harness]
		if !ok {
			status = SourceCoverage{Source: harness, State: "indexing", Warnings: []string{}}
		}
		sources = append(sources, status)
	}
	warnings := collectSnapshotWarnings(sources, sessions.diagnosticSessions, totals.identityConflict)

	inputTotal, err := checkedAdd(0, int64OrZero(totals.allInput))
	if err != nil {
		return nil, err
	}
	outputTotal, err := checkedAdd(0, int64OrZero(totals.allOutput))
	if err != nil {
		return nil, err
	}
	tokensTotal, err := checkedAdd(inputTotal, outputTotal)
	if err != nil {
		return nil, err
	}
	detailCacheRead, err := nullableDetail(totals.cacheRead)
	if err != nil {
		return nil, err
	}
	detailCacheWrite, err := nullableDetail(totals.cacheWrite)
	if err != nil {
		return nil, err
	}
	detailReasoning, err := nullableDetail(totals.reasoning)
	if err != nil {
		return nil, err
	}
	totalCost, costCurrency, measured := resolveSingleCurrencyCost(agg.totalCostByCurrency, agg.totalCostItems)
	byModel, byAgent, byProject, err := buildSortedSlices(agg)
	if err != nil {
		return nil, err
	}

	cutoffDay := dayOf(nowSec - 90*86400)
	var projectTotalsSince *string
	if earliest.Valid {
		cutoffDay = earliest.String
		value := earliest.String
		projectTotalsSince = &value
	}
	indexing := false
	for _, source := range sources {
		if source.State == "indexing" {
			indexing = true
			break
		}
	}

	return &NativeUsageSnapshot{
		Period:                  len(daily),
		StartDay:                startDay,
		EndDay:                  endDay,
		TotalInput:              inputTotal,
		TotalOutput:             outputTotal,
		TotalTokens:             tokensTotal,
		TotalCacheRead:          detailCacheRead,
		TotalCacheWrite:         detailCacheWrite,
		TotalReasoning:          detailReasoning,
		TotalCost:               totalCost,
		CostCurrency:            costCurrency,
		CostCoverage:            CostCoverage{Measured: measured, Total: totals.items, UnknownUnit: agg.unknownUnit},
		Daily:                   daily,
		ByModel:                 byModel,
		ByAgent:                 byAgent,
		ByProject:               byProject,
		ProjectTotals:           projectTotals,
		ProjectTotalsSince:      projectTotalsSince,
		Sessions:                SessionsSummary{Lead: sessions.lead, Child: sessions.child},
		Sources:                 sources,
		Filters:                 filters,
		MixedProjectionSessions: sessions.diagnosticSessions,
		ExcludedV1Items:         sessions.diagnosticItems,
		History:                 UsageHistoryInfo{CutoffDay: cutoffDay, Indexing: indexing, IncludesCurrentPartialDay: true},
		Warnings:                warnings,
	}, nil
}

func collectSnapshotWarnings(sources []SourceCoverage, diagnosticSessions int64, identityConflict sql.NullInt64) []string {
	warningSet := map[string]struct{}{}
	for _, status := range sources {
		for _, warning := range status.Warnings {
			warningSet[warning] = struct{}{}
		}
	}
	if diagnosticSessions > 0 {
		warningSet["mixed-projection"] = struct{}{}
	}
	if identityConflict.Valid && identityConflict.Int64 == 1 {
		warningSet["identity-conflict"] = struct{}{}
	}
	warnings := make([]string, 0, len(warningSet))
	for warning := range warningSet {
		warnings = append(warnings, warning)
	}
	sort.Strings(warnings)
	return warnings
}
