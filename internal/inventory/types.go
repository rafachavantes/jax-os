// Package inventory implements the native tools/inventory discovery,
// projection, managed toggles and quarantine surface.
package inventory

import (
	"path/filepath"
)

// Executor is one supported agent runtime.
type Executor string

const (
	ExecutorClaude   Executor = "claude"
	ExecutorCodex    Executor = "codex"
	ExecutorOpenCode Executor = "opencode"
	ExecutorAgy      Executor = "agy"
)

// Kind is the inventory item kind.
type Kind string

const (
	KindPlugin Kind = "plugin"
	KindSkill  Kind = "skill"
	KindAgent  Kind = "agent"
)

// Change is one finite action.
type Change string

const (
	ChangeDisable            Change = "disable"
	ChangeEnable             Change = "enable"
	ChangeRemoveRegistration Change = "remove-registration"
	ChangeRemoveInstallation Change = "remove-installation"
)

// Changes is the closed change enum.
var Changes = []Change{ChangeDisable, ChangeEnable, ChangeRemoveRegistration, ChangeRemoveInstallation}

// Capability is one supported inverse/action contract.
type Capability struct {
	Available bool    `json:"available"`
	Reason    *string `json:"reason"`
}

func available() Capability { return Capability{Available: true} }

func unavailable(reason string) Capability {
	return Capability{Available: false, Reason: &reason}
}

func capReason(value any) string {
	obj, ok := value.(map[string]any)
	if !ok {
		return ""
	}
	text, _ := obj["reason"].(string)
	return text
}

// ItemOperation is the reload-recovery binding on an item.
type ItemOperation struct {
	OperationID string  `json:"operationId"`
	Change      string  `json:"change"`
	Stage       string  `json:"stage"`
	Effect      *string `json:"effect"`
	Executor    *string `json:"executor,omitempty"`
	Unavailable bool    `json:"unavailable"`
}

// Item is one discovered plugin, skill or agent.
type Item struct {
	ID               string                `json:"id"`
	Executor         Executor              `json:"executor"`
	Kind             Kind                  `json:"kind"`
	Registration     string                `json:"registration"`
	Name             string                `json:"name"`
	Description      string                `json:"description"`
	Path             string                `json:"path"`
	Scope            string                `json:"scope"`
	Origin           string                `json:"origin"`
	Parent           *string               `json:"parent"`
	CanonicalTarget  *string               `json:"canonicalTarget"`
	State            string                `json:"state"`
	Capabilities     map[string]Capability `json:"capabilities"`
	InstalledVersion *string               `json:"installedVersion,omitempty"`
	CachePath        *string               `json:"cachePath,omitempty"`
	Operation        *ItemOperation        `json:"operation,omitempty"`
}

// Recovery is an unresolved operation whose item is absent.
type Recovery struct {
	ItemOperation
	ItemID string `json:"itemId"`
}

// Bucket is one executor's discovery result.
type Bucket struct {
	OK             bool     `json:"ok"`
	Error          *string  `json:"error,omitempty"`
	Items          []Item   `json:"items"`
	LoadingSources []string `json:"loadingSources,omitempty"`
	Unsupported    []string `json:"unsupported,omitempty"`
}

// Data is the full inventory snapshot.
type Data struct {
	Executors map[string]Bucket `json:"executors"`
	Recovery  []Recovery        `json:"recovery,omitempty"`
}

// RevisionPair is one settings/sources revision pair.
type RevisionPair struct {
	Settings string            `json:"settings"`
	Sources  map[string]string `json:"sources"`
}

// Readback is the current native state of one item.
type Readback struct {
	Revision string        `json:"revision"`
	Settings *RevisionPair `json:"settings"`
}

// Preparation is the checked pre-effect fact set.
type Preparation struct {
	ItemID            string        `json:"itemId"`
	Change            Change        `json:"change"`
	BeforeDigest      string        `json:"beforeDigest"`
	CandidateDigest   string        `json:"candidateDigest"`
	Provenance        any           `json:"provenance"`
	SettingsExpected  *RevisionPair `json:"settingsExpected"`
	SettingsCandidate *RevisionPair `json:"settingsCandidate"`
	Executor          Executor      `json:"executor"`
	Selector          string        `json:"selector"`
	Target            string        `json:"target"`
}

// PreviewData is the user-visible effect preview.
type PreviewData struct {
	ItemID             string   `json:"itemId"`
	Change             Change   `json:"change"`
	Revision           string   `json:"revision"`
	Targets            []string `json:"targets"`
	Effect             *string  `json:"effect"`
	Recovery           *string  `json:"recovery"`
	RequiresNewSession bool     `json:"requiresNewSession"`
	Restoration        any      `json:"restoration"`
}

// Roots are the fixed managed directories.
type Roots struct {
	ClaudeDir   string
	CodexDir    string
	OpenCodeDir string
	JaxOS       string
	AgyDir      string
	AgentsDir   string
}

// DefaultRoots derives every managed root.
func DefaultRoots(userHome, jaxosHome string) Roots {
	return Roots{
		ClaudeDir:   filepath.Join(userHome, ".claude"),
		CodexDir:    filepath.Join(userHome, ".codex"),
		OpenCodeDir: filepath.Join(userHome, ".config", "opencode"),
		JaxOS:       jaxosHome,
		AgyDir:      filepath.Join(userHome, ".gemini", "config"),
		AgentsDir:   filepath.Join(userHome, ".agents"),
	}
}
