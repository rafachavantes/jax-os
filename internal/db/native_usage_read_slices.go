package db

import (
	"database/sql"
	"sort"
	"time"
)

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

type usageFacetAgg struct {
	agents              map[string]*usageSliceAcc
	models              map[string]*usageSliceAcc
	projects            map[string]*usageSliceAcc
	totalCostByCurrency map[string]float64
	totalCostItems      map[string]int64
	unknownUnit         int64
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

func buildDailySeries(startDay, endDay string, dailyRows []usageDailyRow) ([]DailyUsagePoint, error) {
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
	return daily, nil
}

func aggregateUsageFacets(facetRows []usageFacetRow) (usageFacetAgg, error) {
	agg := usageFacetAgg{
		agents:              map[string]*usageSliceAcc{},
		models:              map[string]*usageSliceAcc{},
		projects:            map[string]*usageSliceAcc{},
		totalCostByCurrency: map[string]float64{},
		totalCostItems:      map[string]int64{},
	}
	for _, row := range facetRows {
		items, err := checkedAdd(0, row.items)
		if err != nil {
			return agg, err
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
		agentAcc, ok := agg.agents[row.agent]
		if !ok {
			agentAcc = emptySliceAcc(row.agent)
			agg.agents[row.agent] = agentAcc
		}
		if err := addToSlice(agentAcc, facet); err != nil {
			return agg, err
		}
		modelAcc, ok := agg.models[modelName]
		if !ok {
			modelAcc = emptySliceAcc(modelName)
			agg.models[modelName] = modelAcc
		}
		if err := addToSlice(modelAcc, facet); err != nil {
			return agg, err
		}
		projectAcc, ok := agg.projects[projectName]
		if !ok {
			projectAcc = emptySliceAcc(projectName)
			agg.projects[projectName] = projectAcc
		}
		if err := addToSlice(projectAcc, facet); err != nil {
			return agg, err
		}
		if row.costPresent != 1 {
			continue
		}
		if !row.costCurrency.Valid || row.costCurrency.String == "" {
			agg.unknownUnit, err = checkedAdd(agg.unknownUnit, items)
			if err != nil {
				return agg, err
			}
			continue
		}
		currency := row.costCurrency.String
		sum, err := checkedMoney(agg.totalCostByCurrency[currency], float64OrZero(row.costSum))
		if err != nil {
			return agg, err
		}
		agg.totalCostByCurrency[currency] = sum
		agg.totalCostItems[currency], err = checkedAdd(agg.totalCostItems[currency], items)
		if err != nil {
			return agg, err
		}
	}
	return agg, nil
}

func resolveSingleCurrencyCost(totalCostByCurrency map[string]float64, totalCostItems map[string]int64) (*float64, *string, int64) {
	if len(totalCostByCurrency) != 1 {
		return nil, nil, 0
	}
	for currency, value := range totalCostByCurrency {
		cost := value
		curr := currency
		return &cost, &curr, totalCostItems[currency]
	}
	return nil, nil, 0
}

func buildSortedSlices(agg usageFacetAgg) ([]UsageSlice, []UsageSlice, []UsageSlice, error) {
	byModel := make([]UsageSlice, 0, len(agg.models))
	for _, acc := range agg.models {
		slice, err := sliceFrom(acc)
		if err != nil {
			return nil, nil, nil, err
		}
		byModel = append(byModel, slice)
	}
	modelSentinel := UnknownModelFilter
	sort.SliceStable(byModel, func(i, j int) bool {
		return compareSlices(byModel[i].Name, byModel[i].Tokens, byModel[j].Name, byModel[j].Tokens, &modelSentinel) < 0
	})

	byAgent := make([]UsageSlice, 0, len(agg.agents))
	for _, acc := range agg.agents {
		slice, err := sliceFrom(acc)
		if err != nil {
			return nil, nil, nil, err
		}
		byAgent = append(byAgent, slice)
	}
	sort.SliceStable(byAgent, func(i, j int) bool {
		return compareSlices(byAgent[i].Name, byAgent[i].Tokens, byAgent[j].Name, byAgent[j].Tokens, nil) < 0
	})

	byProject := make([]UsageSlice, 0, len(agg.projects))
	for _, acc := range agg.projects {
		slice, err := sliceFrom(acc)
		if err != nil {
			return nil, nil, nil, err
		}
		byProject = append(byProject, slice)
	}
	projectSentinel := NoProjectFilter
	sort.SliceStable(byProject, func(i, j int) bool {
		return compareSlices(byProject[i].Name, byProject[i].Tokens, byProject[j].Name, byProject[j].Tokens, &projectSentinel) < 0
	})
	return byModel, byAgent, byProject, nil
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
