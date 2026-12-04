package db

import "database/sql"

func counterTuple(item NativeUsageItem) []int64 {
	return []int64{
		derefInt64(item.Details.Output),
		derefInt64(item.Details.Input),
		derefInt64(item.Details.CacheRead),
		derefInt64(item.Details.CacheWrite),
		derefInt64(item.Details.Reasoning),
	}
}

func derefInt64(value *int64) int64 {
	if value == nil {
		return 0
	}
	return *value
}

func compareTuples(a, b []int64) int {
	length := len(a)
	if len(b) > length {
		length = len(b)
	}
	for i := 0; i < length; i++ {
		av, bv := int64(0), int64(0)
		if i < len(a) {
			av = a[i]
		}
		if i < len(b) {
			bv = b[i]
		}
		if av != bv {
			if av > bv {
				return 1
			}
			return -1
		}
	}
	return 0
}

func attributionKey(item NativeUsageItem) [4]any {
	qualifier := "lead"
	if item.IsChild {
		qualifier = "child"
	}
	child := ""
	if item.ChildID != nil {
		child = *item.ChildID
	}
	return [4]any{item.Ts, item.SessionID, child, qualifier}
}

func compareAttribution(a, b [4]any) int {
	for i := 0; i < len(a); i++ {
		switch av := a[i].(type) {
		case int64:
			bv := b[i].(int64)
			if av != bv {
				if av < bv {
					return -1
				}
				return 1
			}
		case string:
			bv := b[i].(string)
			if cmp := compareUTF16(av, bv); cmp != 0 {
				return cmp
			}
		}
	}
	return 0
}

func earliestAttribution(a, b NativeUsageItem) NativeUsageItem {
	if compareAttribution(attributionKey(a), attributionKey(b)) <= 0 {
		return a
	}
	return b
}

func mergeCwd(a, b *string) *string {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	if compareUTF16(*a, *b) <= 0 {
		return a
	}
	return b
}

// MergeNativeItem is the deterministic, order-independent merge for a repeated
// native identity.
func MergeNativeItem(a, b NativeUsageItem) (NativeUsageItem, error) {
	if a.Harness != b.Harness || a.ItemID != b.ItemID {
		return NativeUsageItem{}, sql.ErrNoRows
	}
	counterWinner := a
	if a.UpdatedTs != b.UpdatedTs {
		if b.UpdatedTs > a.UpdatedTs {
			counterWinner = b
		}
	} else if compareTuples(counterTuple(a), counterTuple(b)) < 0 {
		counterWinner = b
	}
	attribution := earliestAttribution(a, b)
	ts := a.Ts
	if b.Ts < ts {
		ts = b.Ts
	}
	modelConflict := a.ModelConflict || b.ModelConflict ||
		(a.Model != nil && b.Model != nil && *a.Model != *b.Model)
	merged := counterWinner
	merged.SessionID = attribution.SessionID
	merged.ChildID = attribution.ChildID
	merged.ParentID = attribution.ParentID
	merged.IsChild = attribution.IsChild
	merged.Provenance = attribution.Provenance
	merged.Ts = ts
	merged.Day = dayOf(ts)
	if modelConflict {
		merged.Model = nil
	} else if a.Model != nil {
		merged.Model = a.Model
	} else {
		merged.Model = b.Model
	}
	merged.Cwd = mergeCwd(a.Cwd, b.Cwd)
	merged.ModelConflict = modelConflict
	childA, childB := "", ""
	if a.ChildID != nil {
		childA = *a.ChildID
	}
	if b.ChildID != nil {
		childB = *b.ChildID
	}
	merged.IdentityConflict = a.IdentityConflict || b.IdentityConflict ||
		a.SessionID != b.SessionID || childA != childB || a.IsChild != b.IsChild
	return merged, nil
}
