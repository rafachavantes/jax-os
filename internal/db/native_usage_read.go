package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"sort"
	"time"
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

type usageFacetRow struct {
	agent        string
	model        string
	project      string
	costCurrency sql.NullString
	costPresent  int64
	items        int64
	allInput     sql.NullInt64
	allOutput    sql.NullInt64
	costSum      sql.NullFloat64
}

type usageSliceAcc struct {
	name           string
	items          int64
	allInput       int64
	allOutput      int64
	costByCurrency map[string]float64
}

func emptySliceAcc(name string) *usageSliceAcc {
	return &usageSliceAcc{name: name, costByCurrency: map[string]float64{}}
}

func addToSlice(acc *usageSliceAcc, row usageFacetRow) error {
	var err error
	if acc.items, err = checkedAdd(acc.items, row.items); err != nil {
		return err
	}
	input := int64(0)
	if row.allInput.Valid {
		input = row.allInput.Int64
	}
	if acc.allInput, err = checkedAdd(acc.allInput, input); err != nil {
		return err
	}
	output := int64(0)
	if row.allOutput.Valid {
		output = row.allOutput.Int64
	}
	if acc.allOutput, err = checkedAdd(acc.allOutput, output); err != nil {
		return err
	}
	if row.costPresent != 1 || !row.costCurrency.Valid || row.costCurrency.String == "" {
		return nil
	}
	currency := row.costCurrency.String
	sum := 0.0
	if row.costSum.Valid {
		sum = row.costSum.Float64
	}
	next, err := checkedMoney(acc.costByCurrency[currency], sum)
	if err != nil {
		return err
	}
	acc.costByCurrency[currency] = next
	return nil
}

func sliceFrom(acc *usageSliceAcc) (UsageSlice, error) {
	currencies := make([]string, 0, len(acc.costByCurrency))
	for currency := range acc.costByCurrency {
		currencies = append(currencies, currency)
	}
	slice := UsageSlice{Name: acc.name, AllInput: acc.allInput, AllOutput: acc.allOutput, Items: acc.items}
	tokens, err := checkedAdd(acc.allInput, acc.allOutput)
	if err != nil {
		return UsageSlice{}, err
	}
	slice.Tokens = tokens
	if len(currencies) == 1 {
		cost := acc.costByCurrency[currencies[0]]
		currency := currencies[0]
		slice.Cost = &cost
		slice.Currency = &currency
	}
	return slice, nil
}

func daysBetween(startDay, endDay string) []string {
	start, err := time.Parse("2006-01-02", startDay)
	if err != nil {
		return nil
	}
	end, err := time.Parse("2006-01-02", endDay)
	if err != nil {
		return nil
	}
	out := []string{}
	for current := start; !current.After(end); current = current.AddDate(0, 0, 1) {
		out = append(out, current.Format("2006-01-02"))
	}
	return out
}

func sortedDistinct(values []string) []string {
	seen := map[string]struct{}{}
	out := make([]string, 0, len(values))
	for _, value := range values {
		if _, ok := seen[value]; ok {
			continue
		}
		seen[value] = struct{}{}
		out = append(out, value)
	}
	sort.Slice(out, func(i, j int) bool { return compareUTF16(out[i], out[j]) < 0 })
	return out
}

func nullableDetail(value sql.NullInt64) (*int64, error) {
	if !value.Valid {
		return nil, nil
	}
	checked, err := checkedAdd(0, value.Int64)
	if err != nil {
		return nil, err
	}
	return &checked, nil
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
		if params.From == nil || params.To == nil {
			// Presets never clamp: history starts at the preset boundary.
		} else {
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
	filterSQL := ""
	filterParams := []any{}
	if params.Agent != nil && *params.Agent != "" {
		filterSQL += " AND d.agent = ?"
		filterParams = append(filterParams, *params.Agent)
	}
	if params.Model != nil {
		if *params.Model == UnknownModelFilter {
			filterSQL += " AND d.model = ''"
		} else {
			filterSQL += " AND d.model = ?"
			filterParams = append(filterParams, *params.Model)
		}
	}
	if params.Project != nil {
		if *params.Project == NoProjectFilter {
			filterSQL += " AND d.project = ''"
		} else {
			filterSQL += " AND d.project = ?"
			filterParams = append(filterParams, *params.Project)
		}
	}
	where := "d.day >= ? AND d.day <= ?" + filterSQL
	paramsAll := append([]any{startDay, endDay}, filterParams...)

	var totalItems int64
	var totalInput, totalOutput, totalCacheRead, totalCacheWrite, totalReasoning, identityConflict sql.NullInt64
	err := conn.QueryRowContext(ctx,
		`SELECT COALESCE(SUM(d.items), 0) AS items, SUM(d.all_input) AS all_input, SUM(d.all_output) AS all_output,
		        SUM(d.cache_read) AS cache_read, SUM(d.cache_write) AS cache_write,
		        SUM(d.reasoning) AS reasoning, MAX(d.identity_conflict) AS identity_conflict
		   FROM native_usage_days d
		  WHERE `+where, paramsAll...).Scan(
		&totalItems, &totalInput, &totalOutput, &totalCacheRead, &totalCacheWrite, &totalReasoning, &identityConflict)
	if err != nil {
		return nil, err
	}

	type dailyRow struct {
		day    string
		input  sql.NullInt64
		output sql.NullInt64
	}
	dailyRows := []dailyRow{}
	rows, err := conn.QueryContext(ctx,
		`SELECT d.day AS day, SUM(d.all_input) AS all_input, SUM(d.all_output) AS all_output
		   FROM native_usage_days d
		  WHERE `+where+`
		  GROUP BY d.day`, paramsAll...)
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var row dailyRow
		if err := rows.Scan(&row.day, &row.input, &row.output); err != nil {
			_ = rows.Close()
			return nil, err
		}
		dailyRows = append(dailyRows, row)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	_ = rows.Close()

	facetRows := []usageFacetRow{}
	rows, err = conn.QueryContext(ctx,
		`SELECT d.agent AS agent, d.model AS model, d.project AS project, d.cost_currency AS cost_currency,
		        d.cost_present AS cost_present, SUM(d.items) AS items, SUM(d.all_input) AS all_input,
		        SUM(d.all_output) AS all_output, SUM(d.cost_sum) AS cost_sum
		   FROM native_usage_days d
		  WHERE `+where+`
		  GROUP BY d.agent, d.model, d.project, d.cost_currency, d.cost_present`, paramsAll...)
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var row usageFacetRow
		if err := rows.Scan(&row.agent, &row.model, &row.project, &row.costCurrency,
			&row.costPresent, &row.items, &row.allInput, &row.allOutput, &row.costSum); err != nil {
			_ = rows.Close()
			return nil, err
		}
		facetRows = append(facetRows, row)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	_ = rows.Close()

	daily := make([]DailyUsagePoint, 0)
	bucketByDate := map[string]int{}
	for _, date := range daysBetween(startDay, endDay) {
		bucketByDate[date] = len(daily)
		daily = append(daily, DailyUsagePoint{Date: date})
	}
	for _, row := range dailyRows {
		index, ok := bucketByDate[row.day]
		if !ok {
			continue
		}
		input, err := checkedAdd(daily[index].Input, int64OrZero(row.input))
		if err != nil {
			return nil, err
		}
		output, err := checkedAdd(daily[index].Output, int64OrZero(row.output))
		if err != nil {
			return nil, err
		}
		tokens, err := checkedAdd(input, output)
		if err != nil {
			return nil, err
		}
		daily[index].Input = input
		daily[index].Output = output
		daily[index].Tokens = tokens
	}

	agents := map[string]*usageSliceAcc{}
	models := map[string]*usageSliceAcc{}
	projects := map[string]*usageSliceAcc{}
	totalCostByCurrency := map[string]float64{}
	totalCostItems := map[string]int64{}
	var unknownUnit int64
	for _, row := range facetRows {
		items, err := checkedAdd(0, row.items)
		if err != nil {
			return nil, err
		}
		modelName := row.model
		if modelName == "" {
			modelName = UnknownModelFilter
		}
		projectName := row.project
		if projectName == "" {
			projectName = NoProjectFilter
		}
		facet := row
		if row.costCurrency.Valid && row.costCurrency.String == "" {
			facet.costCurrency = sql.NullString{}
		}
		agentAcc, ok := agents[row.agent]
		if !ok {
			agentAcc = emptySliceAcc(row.agent)
			agents[row.agent] = agentAcc
		}
		if err := addToSlice(agentAcc, facet); err != nil {
			return nil, err
		}
		modelAcc, ok := models[modelName]
		if !ok {
			modelAcc = emptySliceAcc(modelName)
			models[modelName] = modelAcc
		}
		if err := addToSlice(modelAcc, facet); err != nil {
			return nil, err
		}
		projectAcc, ok := projects[projectName]
		if !ok {
			projectAcc = emptySliceAcc(projectName)
			projects[projectName] = projectAcc
		}
		if err := addToSlice(projectAcc, facet); err != nil {
			return nil, err
		}
		if row.costPresent != 1 {
			continue
		}
		if !row.costCurrency.Valid || row.costCurrency.String == "" {
			unknownUnit, err = checkedAdd(unknownUnit, items)
			if err != nil {
				return nil, err
			}
			continue
		}
		currency := row.costCurrency.String
		sum, err := checkedMoney(totalCostByCurrency[currency], float64OrZero(row.costSum))
		if err != nil {
			return nil, err
		}
		totalCostByCurrency[currency] = sum
		totalCostItems[currency], err = checkedAdd(totalCostItems[currency], items)
		if err != nil {
			return nil, err
		}
	}

	var lead, child int64
	if err := conn.QueryRowContext(ctx,
		`SELECT COUNT(DISTINCT d.session_id) FROM native_usage_session_days d
		  WHERE `+where+` AND d.canonical = 1 AND d.is_child = 0`, paramsAll...).Scan(&lead); err != nil {
		return nil, err
	}
	if err := conn.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM (
		   SELECT 1 FROM native_usage_session_days d
		    WHERE `+where+` AND d.canonical = 1 AND d.is_child = 1
		    GROUP BY d.session_id, d.child_id
		 )`, paramsAll...).Scan(&child); err != nil {
		return nil, err
	}

	var diagnosticItems, diagnosticSessions int64
	if err := conn.QueryRowContext(ctx,
		`SELECT COALESCE(SUM(d.v1_gap_items), 0) AS items, COUNT(DISTINCT d.session_id) AS sessions
		   FROM native_usage_session_days d
		  WHERE `+where+` AND d.v1_gap_items > 0`, paramsAll...).Scan(&diagnosticItems, &diagnosticSessions); err != nil {
		return nil, err
	}

	optionAgent := []string{}
	optionModel := []string{}
	optionProject := []string{}
	rows, err = conn.QueryContext(ctx, "SELECT DISTINCT d.agent AS agent, d.model AS model, d.project AS project FROM native_usage_days d")
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var agent, model, project string
		if err := rows.Scan(&agent, &model, &project); err != nil {
			_ = rows.Close()
			return nil, err
		}
		optionAgent = append(optionAgent, agent)
		optionModel = append(optionModel, model)
		optionProject = append(optionProject, project)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	_ = rows.Close()

	agentNames := sortedDistinct(optionAgent)
	modelNames := make([]string, 0, len(optionModel))
	for _, name := range sortedDistinct(optionModel) {
		if name == "" {
			name = UnknownModelFilter
		}
		modelNames = append(modelNames, name)
	}
	projectNames := []string{}
	hasNoProject := false
	for _, name := range optionProject {
		if name == "" {
			hasNoProject = true
			continue
		}
		projectNames = append(projectNames, name)
	}
	projectNames = sortedDistinct(projectNames)
	if hasNoProject {
		projectNames = append(projectNames, NoProjectFilter)
	}

	var earliest sql.NullString
	if err := conn.QueryRowContext(ctx, "SELECT MIN(day) FROM native_usage_days").Scan(&earliest); err != nil {
		return nil, err
	}

	projectTotalRows := []struct {
		project   string
		allInput  sql.NullInt64
		allOutput sql.NullInt64
	}{}
	rows, err = conn.QueryContext(ctx,
		`SELECT d.project AS project, SUM(d.all_input) AS all_input, SUM(d.all_output) AS all_output
		   FROM native_usage_days d
		  GROUP BY d.project`)
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var row struct {
			project   string
			allInput  sql.NullInt64
			allOutput sql.NullInt64
		}
		if err := rows.Scan(&row.project, &row.allInput, &row.allOutput); err != nil {
			_ = rows.Close()
			return nil, err
		}
		projectTotalRows = append(projectTotalRows, row)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	_ = rows.Close()

	projectTotals := make([]ProjectTotal, 0, len(projectTotalRows))
	for _, row := range projectTotalRows {
		input, err := checkedAdd(0, int64OrZero(row.allInput))
		if err != nil {
			return nil, err
		}
		output, err := checkedAdd(0, int64OrZero(row.allOutput))
		if err != nil {
			return nil, err
		}
		tokens, err := checkedAdd(input, output)
		if err != nil {
			return nil, err
		}
		name := row.project
		if name == "" {
			name = NoProjectFilter
		}
		projectTotals = append(projectTotals, ProjectTotal{Name: name, Tokens: tokens, AllInput: input, AllOutput: output})
	}
	sentinel := NoProjectFilter
	sort.SliceStable(projectTotals, func(i, j int) bool {
		return compareSlices(projectTotals[i].Name, projectTotals[i].Tokens,
			projectTotals[j].Name, projectTotals[j].Tokens, &sentinel) < 0
	})

	sourceByHarness := map[string]SourceCoverage{}
	rows, err = conn.QueryContext(ctx,
		"SELECT source, state, last_refresh, warnings, files_done, files_total FROM native_usage_sources ORDER BY source")
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var source, state, warnings string
		var lastRefresh sql.NullInt64
		var filesDone, filesTotal int64
		if err := rows.Scan(&source, &state, &lastRefresh, &warnings, &filesDone, &filesTotal); err != nil {
			_ = rows.Close()
			return nil, err
		}
		status := SourceCoverage{Source: source, State: state, Warnings: parseWarningList(warnings)}
		if lastRefresh.Valid {
			value := lastRefresh.Int64
			status.LastRefresh = &value
		}
		if filesTotal > 0 {
			status.Progress = &SourceProgress{FilesDone: filesDone, FilesTotal: filesTotal}
		}
		sourceByHarness[source] = status
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return nil, err
	}
	_ = rows.Close()

	sources := make([]SourceCoverage, 0, len(UsageHarnesses))
	for _, harness := range UsageHarnesses {
		status, ok := sourceByHarness[harness]
		if !ok {
			status = SourceCoverage{Source: harness, State: "indexing", Warnings: []string{}}
		}
		sources = append(sources, status)
	}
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

	inputTotal, err := checkedAdd(0, int64OrZero(totalInput))
	if err != nil {
		return nil, err
	}
	outputTotal, err := checkedAdd(0, int64OrZero(totalOutput))
	if err != nil {
		return nil, err
	}
	tokensTotal, err := checkedAdd(inputTotal, outputTotal)
	if err != nil {
		return nil, err
	}
	detailCacheRead, err := nullableDetail(totalCacheRead)
	if err != nil {
		return nil, err
	}
	detailCacheWrite, err := nullableDetail(totalCacheWrite)
	if err != nil {
		return nil, err
	}
	detailReasoning, err := nullableDetail(totalReasoning)
	if err != nil {
		return nil, err
	}
	currencies := make([]string, 0, len(totalCostByCurrency))
	for currency := range totalCostByCurrency {
		currencies = append(currencies, currency)
	}
	var totalCost *float64
	var costCurrency *string
	measured := int64(0)
	if len(currencies) == 1 {
		value := totalCostByCurrency[currencies[0]]
		totalCost = &value
		currency := currencies[0]
		costCurrency = &currency
		measured = totalCostItems[currency]
	}

	byModel := make([]UsageSlice, 0, len(models))
	for _, acc := range models {
		slice, err := sliceFrom(acc)
		if err != nil {
			return nil, err
		}
		byModel = append(byModel, slice)
	}
	modelSentinel := UnknownModelFilter
	sort.SliceStable(byModel, func(i, j int) bool {
		return compareSlices(byModel[i].Name, byModel[i].Tokens, byModel[j].Name, byModel[j].Tokens, &modelSentinel) < 0
	})
	byAgent := make([]UsageSlice, 0, len(agents))
	for _, acc := range agents {
		slice, err := sliceFrom(acc)
		if err != nil {
			return nil, err
		}
		byAgent = append(byAgent, slice)
	}
	sort.SliceStable(byAgent, func(i, j int) bool {
		return compareSlices(byAgent[i].Name, byAgent[i].Tokens, byAgent[j].Name, byAgent[j].Tokens, nil) < 0
	})
	byProject := make([]UsageSlice, 0, len(projects))
	for _, acc := range projects {
		slice, err := sliceFrom(acc)
		if err != nil {
			return nil, err
		}
		byProject = append(byProject, slice)
	}
	sort.SliceStable(byProject, func(i, j int) bool {
		return compareSlices(byProject[i].Name, byProject[i].Tokens, byProject[j].Name, byProject[j].Tokens, &sentinel) < 0
	})

	cutoff := dayOf(nowSec - 90*86400)
	cutoffDay := cutoff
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
		CostCoverage:            CostCoverage{Measured: measured, Total: totalItems, UnknownUnit: unknownUnit},
		Daily:                   daily,
		ByModel:                 byModel,
		ByAgent:                 byAgent,
		ByProject:               byProject,
		ProjectTotals:           projectTotals,
		ProjectTotalsSince:      projectTotalsSince,
		Sessions:                SessionsSummary{Lead: lead, Child: child},
		Sources:                 sources,
		Filters:                 UsageFilterOptions{Agents: agentNames, Models: modelNames, Projects: projectNames},
		MixedProjectionSessions: diagnosticSessions,
		ExcludedV1Items:         diagnosticItems,
		History:                 UsageHistoryInfo{CutoffDay: cutoffDay, Indexing: indexing, IncludesCurrentPartialDay: true},
		Warnings:                warnings,
	}, nil
}

func int64OrZero(value sql.NullInt64) int64 {
	if value.Valid {
		return value.Int64
	}
	return 0
}

func float64OrZero(value sql.NullFloat64) float64 {
	if value.Valid {
		return value.Float64
	}
	return 0
}
