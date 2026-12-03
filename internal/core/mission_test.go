package core

import (
	"errors"
	"strings"
	"testing"
)

func TestValidMissionText(t *testing.T) {
	cases := []struct {
		name string
		text string
		max  int
		want bool
	}{
		{"empty", "", 80, false},
		{"leading space", " abc", 80, false},
		{"trailing space", "abc ", 80, false},
		{"leading BOM", "\uFEFFabc", 80, false},
		{"newline", "a\nb", 80, false},
		{"tab", "a\tb", 80, false},
		{"us control", "a\x1fb", 80, false},
		{"del", "a\x7fb", 80, false},
		{"over cap emoji", "ab😀", 3, false},
		{"NEL is not JS whitespace", "\u0085abc", 80, true},
		{"plain", "Build API", 80, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ValidMissionText(tc.text, tc.max); got != tc.want {
				t.Fatalf("got %v want %v", got, tc.want)
			}
		})
	}
}

func TestValidateMilestones(t *testing.T) {
	if err := ValidateMilestones(nil); !errors.Is(err, ErrMalformedMilestone) {
		t.Fatalf("empty: %v", err)
	}
	if err := ValidateMilestones([]string{"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m"}); !errors.Is(err, ErrTooManyMilestones) {
		t.Fatalf("13 items: %v", err)
	}
	for _, numeric := range []string{"1", "12"} {
		if err := ValidateMilestones([]string{numeric}); !errors.Is(err, ErrMalformedMilestone) {
			t.Fatalf("numeric %q: %v", numeric, err)
		}
	}
	if err := ValidateMilestones([]string{"Build\u00a0\u00a0API", "build api"}); !errors.Is(err, ErrMalformedMilestone) {
		t.Fatalf("duplicate: %v", err)
	}
	valid := make([]string, 12)
	for i := range valid {
		valid[i] = string(rune('A' + i))
	}
	if err := ValidateMilestones(valid); err != nil {
		t.Fatalf("valid: %v", err)
	}
}

func TestResolveMilestoneIndex(t *testing.T) {
	milestones := []MissionMilestone{{Title: "Build", State: MilestonePending}, {Title: "Ship", State: MilestoneDone}}
	if got := ResolveMilestoneIndex(milestones, "1"); got != 0 {
		t.Fatalf("numeric 1 = %d", got)
	}
	if got := ResolveMilestoneIndex(milestones, "0"); got != -1 {
		t.Fatalf("numeric 0 = %d", got)
	}
	if got := ResolveMilestoneIndex(milestones, "3"); got != -1 {
		t.Fatalf("out of bounds = %d", got)
	}
	if got := ResolveMilestoneIndex(milestones, "Ship"); got != 1 {
		t.Fatalf("title = %d", got)
	}
	if got := ResolveMilestoneIndex(milestones, "ship"); got != -1 {
		t.Fatalf("wrong case = %d", got)
	}
}

func TestValidateForwardTypes(t *testing.T) {
	if err := ValidateForwardTypes([]string{"question", "mission-finished"}); err != nil {
		t.Fatalf("valid: %v", err)
	}
	if err := ValidateForwardTypes([]string{"question", "question"}); !errors.Is(err, ErrDuplicateForwardType) {
		t.Fatalf("duplicate: %v", err)
	}
	if err := ValidateForwardTypes([]string{"nope"}); !errors.Is(err, ErrUnknownForwardType) {
		t.Fatalf("unknown: %v", err)
	}
}

func TestValidBasename(t *testing.T) {
	for _, bad := range []string{"", "/", "..", "a/b", "a\x00b", strings.Repeat("x", 256)} {
		if ValidBasename(bad) {
			t.Fatalf("expected invalid %q", bad)
		}
	}
	for _, good := range []string{"jax-os", strings.Repeat("x", 255)} {
		if !ValidBasename(good) {
			t.Fatalf("expected valid %q", good)
		}
	}
}
