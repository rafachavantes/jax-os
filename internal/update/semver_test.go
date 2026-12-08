package update

import "testing"

func TestParseSemVerStrict(t *testing.T) {
	valid := map[string]string{
		"0.1.0":              "0.1.0",
		"v1.2.3":             "1.2.3",
		"v0.2.0-rc.1":        "0.2.0-rc.1",
		"1.2.3-alpha.1":      "1.2.3-alpha.1",
		"1.2.3+build.5":      "1.2.3",
		"v0.2.0-rc.1+b.4":    "0.2.0-rc.1",
		"10.20.30":           "10.20.30",
		"1.0.0-x-y.0a":       "1.0.0-x-y.0a",
		"999999999.0.0":      "999999999.0.0",
		"1.2.3-0":            "1.2.3-0",
		"1.2.3-0.3.7":        "1.2.3-0.3.7",
		"1.2.3-x.7.z.92":     "1.2.3-x.7.z.92",
		"1.2.3+201303131447": "1.2.3",
	}
	for raw, want := range valid {
		got, ok := ParseSemVer(raw)
		if !ok {
			t.Fatalf("ParseSemVer(%q) rejected a valid version", raw)
		}
		if got.Normalized() != want {
			t.Fatalf("ParseSemVer(%q).Normalized() = %q, want %q", raw, got.Normalized(), want)
		}
	}
	invalid := []string{
		"01.2.3", "1.02.3", "1.2.03", "1.2.3foo", "1.2.3-", "1.2.3-01",
		"1.2.3..4", "v1.2.3+", "+1.2.3", "", "dev", "1.2", "1.2.3-+build",
		"1.2.3-alpha..1", "1.2.3+build..1", " v1.2.3", "1.2.3 ",
	}
	for _, raw := range invalid {
		if _, ok := ParseSemVer(raw); ok {
			t.Fatalf("ParseSemVer(%q) accepted an invalid version", raw)
		}
	}
}

func TestIsValidReleaseTag(t *testing.T) {
	for _, tag := range []string{"v0.1.0", "v1.2.3-rc.1", "v0.0.0", "v10.20.30"} {
		if !IsValidReleaseTag(tag) {
			t.Fatalf("IsValidReleaseTag(%q) = false", tag)
		}
	}
	for _, tag := range []string{"0.1.0", "v01.0.0", "v1.2.3+meta", "v1.2.3-", "v1.2.3foo", "v1.2", "V1.2.3"} {
		if IsValidReleaseTag(tag) {
			t.Fatalf("IsValidReleaseTag(%q) = true", tag)
		}
	}
}

func TestExtractCLIVersion(t *testing.T) {
	cases := map[string]string{
		"2.1.339 (Claude Code)":     "2.1.339",
		"codex-cli 0.174.0":         "0.174.0",
		"1.18.34":                   "1.18.34",
		"1.5.25":                    "1.5.25",
		"v0.2.0-rc.1+build.4":       "0.2.0-rc.1",
		"\n\n  opencode 1.2.3  \n":  "1.2.3",
		"agy version v0.9.1 (beta)": "0.9.1",
	}
	for raw, want := range cases {
		got, ok := ExtractCLIVersion(raw)
		if !ok {
			t.Fatalf("ExtractCLIVersion(%q) rejected", raw)
		}
		if got.Normalized() != want {
			t.Fatalf("ExtractCLIVersion(%q) = %q, want %q", raw, got.Normalized(), want)
		}
	}
	for _, raw := range []string{"", "dev", "1.2.3foo", "version 01.2.3", "codex-cli 1.2.3-01"} {
		if _, ok := ExtractCLIVersion(raw); ok {
			t.Fatalf("ExtractCLIVersion(%q) accepted", raw)
		}
	}
}

func TestCompareSemVer(t *testing.T) {
	less := [][2]string{
		{"0.2.0-rc.1", "0.2.0"},
		{"0.2.0-rc.2", "0.2.0-rc.10"},
		{"0.2.0-1", "0.2.0-alpha"},
		{"0.2.0-alpha", "0.2.0-alpha.1"},
		{"2.1.337", "2.1.339"},
		{"1.0.0", "1.0.1"},
		{"1.0.0", "1.1.0"},
		{"1.0.0", "2.0.0"},
		{"1.0.0-alpha", "1.0.0-alpha.beta"},
		{"1.0.0-alpha.beta", "1.0.0-beta"},
		{"1.0.0-beta", "1.0.0-beta.2"},
		{"1.0.0-beta.2", "1.0.0-beta.11"},
		{"1.0.0-beta.11", "1.0.0-rc.1"},
		{"999999999999999999999.0.0", "1000000000000000000000.0.0"},
	}
	for _, pair := range less {
		a, okA := ParseSemVer(pair[0])
		b, okB := ParseSemVer(pair[1])
		if !okA || !okB {
			t.Fatalf("parse failed: %v", pair)
		}
		if CompareSemVer(a, b) >= 0 {
			t.Fatalf("%s should be < %s", pair[0], pair[1])
		}
		if CompareSemVer(b, a) <= 0 {
			t.Fatalf("%s should be > %s", pair[1], pair[0])
		}
	}
	a, _ := ParseSemVer("1.2.3+build.9")
	b, _ := ParseSemVer("1.2.3+other")
	if CompareSemVer(a, b) != 0 {
		t.Fatalf("build metadata must be ignored")
	}
}
