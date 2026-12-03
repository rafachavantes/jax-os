package httpapi

import (
	"sync"
)

// RuleFileApplier serializes writes per target path. The rest of the rules
// filesystem engine grows here in the rules task.
type RuleFileApplier struct {
	mu      sync.Mutex
	busy    map[string]struct{}
	randHex func() (string, error)
	rename  func(oldpath, newpath string) error
}

func newRuleFileApplier() *RuleFileApplier {
	return &RuleFileApplier{busy: make(map[string]struct{})}
}
