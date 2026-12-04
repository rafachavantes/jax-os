package db

import (
	"context"
	"database/sql"
	"sort"
)

type usageTotalsRow struct {
	items            int64
	allInput         sql.NullInt64
	allOutput        sql.NullInt64
	cacheRead        sql.NullInt64
	cacheWrite       sql.NullInt64
	reasoning        sql.NullInt64
	identityConflict sql.NullInt64
}

type usageDailyRow struct {
	day    string
	input  sql.NullInt64
	output sql.NullInt64
}

type usageSessionCounts struct {
	lead               int64
	child              int64
	diagnosticItems    int64
	diagnosticSessions int64
}

func usageFilterWhere(startDay, endDay string, params UsageQueryParams) (string, []any) {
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
	return where, paramsAll
}

func queryUsageTotals(ctx context.Context, conn *sql.Conn, where string, args []any) (usageTotalsRow, error) {
	var row usageTotalsRow
	err := conn.QueryRowContext(ctx,
		`SELECT COALESCE(SUM(d.items), 0) AS items, SUM(d.all_input) AS all_input, SUM(d.all_output) AS all_output,
		        SUM(d.cache_read) AS cache_read, SUM(d.cache_write) AS cache_write,
		        SUM(d.reasoning) AS reasoning, MAX(d.identity_conflict) AS identity_conflict
		   FROM native_usage_days d
		  WHERE `+where, args...).Scan(
		&row.items, &row.allInput, &row.allOutput, &row.cacheRead, &row.cacheWrite, &row.reasoning, &row.identityConflict)
	return row, err
}

func queryUsageDailyRows(ctx context.Context, conn *sql.Conn, where string, args []any) ([]usageDailyRow, error) {
	dailyRows := []usageDailyRow{}
	rows, err := conn.QueryContext(ctx,
		`SELECT d.day AS day, SUM(d.all_input) AS all_input, SUM(d.all_output) AS all_output
		   FROM native_usage_days d
		  WHERE `+where+`
		  GROUP BY d.day`, args...)
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var row usageDailyRow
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
	return dailyRows, nil
}

func queryUsageFacetRows(ctx context.Context, conn *sql.Conn, where string, args []any) ([]usageFacetRow, error) {
	facetRows := []usageFacetRow{}
	rows, err := conn.QueryContext(ctx,
		`SELECT d.agent AS agent, d.model AS model, d.project AS project, d.cost_currency AS cost_currency,
		        d.cost_present AS cost_present, SUM(d.items) AS items, SUM(d.all_input) AS all_input,
		        SUM(d.all_output) AS all_output, SUM(d.cost_sum) AS cost_sum
		   FROM native_usage_days d
		  WHERE `+where+`
		  GROUP BY d.agent, d.model, d.project, d.cost_currency, d.cost_present`, args...)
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
	return facetRows, nil
}

func queryUsageSessions(ctx context.Context, conn *sql.Conn, where string, args []any) (usageSessionCounts, error) {
	var counts usageSessionCounts
	if err := conn.QueryRowContext(ctx,
		`SELECT COUNT(DISTINCT d.session_id) FROM native_usage_session_days d
		  WHERE `+where+` AND d.canonical = 1 AND d.is_child = 0`, args...).Scan(&counts.lead); err != nil {
		return counts, err
	}
	if err := conn.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM (
		   SELECT 1 FROM native_usage_session_days d
		    WHERE `+where+` AND d.canonical = 1 AND d.is_child = 1
		    GROUP BY d.session_id, d.child_id
		 )`, args...).Scan(&counts.child); err != nil {
		return counts, err
	}
	if err := conn.QueryRowContext(ctx,
		`SELECT COALESCE(SUM(d.v1_gap_items), 0) AS items, COUNT(DISTINCT d.session_id) AS sessions
		   FROM native_usage_session_days d
		  WHERE `+where+` AND d.v1_gap_items > 0`, args...).Scan(&counts.diagnosticItems, &counts.diagnosticSessions); err != nil {
		return counts, err
	}
	return counts, nil
}

func queryUsageFilterOptions(ctx context.Context, conn *sql.Conn) (UsageFilterOptions, error) {
	optionAgent := []string{}
	optionModel := []string{}
	optionProject := []string{}
	rows, err := conn.QueryContext(ctx, "SELECT DISTINCT d.agent AS agent, d.model AS model, d.project AS project FROM native_usage_days d")
	if err != nil {
		return UsageFilterOptions{}, err
	}
	for rows.Next() {
		var agent, model, project string
		if err := rows.Scan(&agent, &model, &project); err != nil {
			_ = rows.Close()
			return UsageFilterOptions{}, err
		}
		optionAgent = append(optionAgent, agent)
		optionModel = append(optionModel, model)
		optionProject = append(optionProject, project)
	}
	if err := rows.Err(); err != nil {
		_ = rows.Close()
		return UsageFilterOptions{}, err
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
	return UsageFilterOptions{Agents: agentNames, Models: modelNames, Projects: projectNames}, nil
}

func queryUsageProjectTotals(ctx context.Context, conn *sql.Conn) ([]ProjectTotal, error) {
	type projectTotalRow struct {
		project   string
		allInput  sql.NullInt64
		allOutput sql.NullInt64
	}
	projectTotalRows := []projectTotalRow{}
	rows, err := conn.QueryContext(ctx,
		`SELECT d.project AS project, SUM(d.all_input) AS all_input, SUM(d.all_output) AS all_output
		   FROM native_usage_days d
		  GROUP BY d.project`)
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		var row projectTotalRow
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
	return projectTotals, nil
}

func querySourceCoverageMap(ctx context.Context, conn *sql.Conn) (map[string]SourceCoverage, error) {
	sourceByHarness := map[string]SourceCoverage{}
	rows, err := conn.QueryContext(ctx,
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
	return sourceByHarness, nil
}
