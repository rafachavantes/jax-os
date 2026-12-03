package host

import (
	"regexp"
	"strings"
	"time"
)

// PackageRow is one upgradable package from `apt list --upgradable`.
type PackageRow struct {
	Name        string `json:"name"`
	Arch        string `json:"arch"`
	Key         string `json:"key"`
	FromVersion string `json:"fromVersion"`
	ToVersion   string `json:"toVersion"`
	Security    bool   `json:"security"`
}

// PackageNameArch is a name/arch policy fact.
type PackageNameArch struct {
	Name string
	Arch *string
}

// PackageSimulationFact is one `apt-get --simulate upgrade` Inst fact.
type PackageSimulationFact struct {
	Name    string
	Arch    *string
	Version *string
}

type PackageWarning string

const (
	WarningPackageQueryFailed      PackageWarning = "package-query-failed"
	WarningCandidatesUnrecognized  PackageWarning = "candidates-unrecognized"
	WarningHoldUnavailable         PackageWarning = "hold-unavailable"
	WarningSimulationUnavailable   PackageWarning = "simulation-unavailable"
	WarningArchitectureUnavailable PackageWarning = "architecture-unavailable"
)

// PackageChildFacts records one probe's success and last-good observation.
type PackageChildFacts struct {
	OK         bool
	ObservedAt time.Time
	LastGoodAt *time.Time
}

// PackageChildren groups the four Debian probe facts.
type PackageChildren struct {
	Candidates   PackageChildFacts
	Holds        PackageChildFacts
	Simulation   PackageChildFacts
	Architecture PackageChildFacts
}

// PackageObservation is the shared observation behind alerts and the
// Environment packages section.
type PackageObservation struct {
	Rows         []PackageRow
	Holds        []PackageNameArch
	Simulation   []PackageSimulationFact
	NativeArch   *string
	State        string
	ObservedAt   time.Time
	LastGoodAt   *time.Time
	Stale        bool
	Error        string
	Warnings     []PackageWarning
	Children     PackageChildren
	ToolsMissing bool
}

const (
	debNamePattern = `^[a-z0-9][a-z0-9+.-]+$`
	debArchPattern = `^(all|[a-z0-9][a-z0-9-]*)$`
	archPattern    = `^[a-z0-9-]{1,32}$`
)

var (
	debNameRe       = regexp.MustCompile(debNamePattern)
	debArchRe       = regexp.MustCompile(debArchPattern)
	archRe          = regexp.MustCompile(archPattern)
	packageLineRe   = regexp.MustCompile(`^([^/\s]+)/(\S+)\s+(\S+)\s+(\S+)\s+\[upgradable from:\s*([^\]]+)\]`)
	nameArchTokenRe = regexp.MustCompile(`^[a-z0-9][a-z0-9+.-]*(?::[a-z0-9][a-z0-9-]*)?$`)
)

func validPackageName(name string) bool { return debNameRe.MatchString(name) }
func validPackageArch(arch string) bool { return debArchRe.MatchString(arch) }

func packageKey(name string, arch *string, nativeArch *string) string {
	resolved := "unknown"
	if arch != nil && *arch != "" {
		resolved = *arch
	} else if nativeArch != nil && *nativeArch != "" {
		resolved = *nativeArch
	}
	return name + ":" + resolved
}

func splitNameArch(token string) (string, *string, bool) {
	if !nameArchTokenRe.MatchString(token) {
		return "", nil, false
	}
	at := strings.LastIndex(token, ":")
	if at <= 0 {
		if !validPackageName(token) {
			return "", nil, false
		}
		return token, nil, true
	}
	name := token[:at]
	arch := token[at+1:]
	if !validPackageName(name) || !validPackageArch(arch) {
		return "", nil, false
	}
	return name, &arch, true
}

// ParsePackageListing parses `apt list --upgradable`; recognized is false for
// any unrecognized non-empty line, so partial output is never proof of zero.
func ParsePackageListing(aptOut string) ([]PackageRow, bool) {
	rows := make([]PackageRow, 0)
	recognized := true
	for _, line := range splitAdjustedLines(aptOut) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || trimmed == "Listing..." {
			continue
		}
		m := packageLineRe.FindStringSubmatch(line)
		if m == nil {
			recognized = false
			continue
		}
		name, suite, toVersion, arch := m[1], m[2], m[3], m[4]
		if !validPackageName(name) || !validPackageArch(arch) {
			recognized = false
			continue
		}
		archCopy := arch
		rows = append(rows, PackageRow{
			Name: name, Arch: arch, Key: packageKey(name, &archCopy, nil),
			FromVersion: strings.TrimSpace(m[5]), ToVersion: toVersion, Security: strings.Contains(suite, "-security"),
		})
	}
	return rows, recognized
}

// ParseHoldListing parses `apt-mark showhold`; empty output is a valid zero.
func ParseHoldListing(out string) ([]PackageNameArch, bool) {
	rows := make([]PackageNameArch, 0)
	recognized := true
	for _, line := range splitAdjustedLines(out) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		name, arch, ok := splitNameArch(trimmed)
		if !ok {
			recognized = false
			continue
		}
		rows = append(rows, PackageNameArch{Name: name, Arch: arch})
	}
	return rows, recognized
}

var (
	instRe         = regexp.MustCompile(`^Inst\s+(\S+)\s+\[([^\]]*)\]\s+\((.*)\)(?:\s+\[\])?\s*$`)
	simSummaryRe   = regexp.MustCompile(`^\d+ upgraded, \d+ newly installed, \d+ to remove and \d+ not upgraded\.$`)
	simPreambleRes = []*regexp.Regexp{
		regexp.MustCompile(`^NOTE: This is only a simulation!$`),
		regexp.MustCompile(`^\s+apt-get needs root privileges for real execution\.$`),
		regexp.MustCompile(`^\s+Keep also in mind that locking is deactivated,$`),
		regexp.MustCompile(`^\s+so don't depend on the relevance to the real current situation!$`),
		regexp.MustCompile(`^Reading package lists\.\.\.$`),
		regexp.MustCompile(`^Building dependency tree\.\.\.$`),
		regexp.MustCompile(`^Reading state information\.\.\.$`),
		regexp.MustCompile(`^Calculating upgrade\.\.\.$`),
		regexp.MustCompile(`^The following packages will be upgraded:$`),
		regexp.MustCompile(`^The following packages have been kept back:$`),
		regexp.MustCompile(`^The following upgrades have been deferred due to phasing:$`),
		regexp.MustCompile(`^(?:Need to get|After this operation|Fetched) `),
		regexp.MustCompile(`^\s{2,}[a-z0-9][a-z0-9+.:-]*(?:\s+[a-z0-9][a-z0-9+.:-]*)*$`),
	}
	bracketArchRe = regexp.MustCompile(`\[([^\]]+)\]\s*$`)
	versionStart  = regexp.MustCompile(`^[0-9]`)
)

// ParseSimulationListing parses `apt-get --simulate upgrade`; a recognized
// summary is valid proof of zero, arbitrary prose is not.
func ParseSimulationListing(out string) ([]PackageSimulationFact, bool) {
	rows := make([]PackageSimulationFact, 0)
	recognized := true
	sawProof := false
	for _, line := range splitAdjustedLines(out) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		if strings.HasPrefix(trimmed, "Conf ") {
			sawProof = true
			continue
		}
		if m := instRe.FindStringSubmatch(trimmed); m != nil {
			name, arch, ok := splitNameArch(m[1])
			if !ok {
				recognized = false
				continue
			}
			bracket := bracketArchRe.FindStringSubmatch(m[3])
			var bracketArch *string
			if bracket != nil && validPackageArch(bracket[1]) {
				value := bracket[1]
				bracketArch = &value
			}
			var version *string
			for _, token := range strings.Fields(strings.TrimSpace(m[3])) {
				if versionStart.MatchString(token) {
					value := token
					version = &value
					break
				}
			}
			if arch == nil {
				arch = bracketArch
			}
			rows = append(rows, PackageSimulationFact{Name: name, Arch: arch, Version: version})
			sawProof = true
			continue
		}
		if simSummaryRe.MatchString(trimmed) {
			sawProof = true
			continue
		}
		matched := false
		for _, re := range simPreambleRes {
			if re.MatchString(line) || re.MatchString(trimmed) {
				matched = true
				break
			}
		}
		if matched {
			continue
		}
		recognized = false
	}
	return rows, recognized && sawProof
}

// PackageCandidateReason explains why a candidate is or is not selected now.
