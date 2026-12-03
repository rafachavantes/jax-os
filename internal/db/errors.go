package db

import "errors"

var (
	ErrUnsupportedSchemaVersion = errors.New("unsupported-schema-version")
	ErrNotFound                 = errors.New("not-found")
	ErrRuleDocsUninitialized    = errors.New("rule-docs-uninitialized")
	ErrStaleRevision            = errors.New("stale-revision")
	ErrMissionActive            = errors.New("mission-active")
	ErrNoActiveMission          = errors.New("no-active-mission")
	ErrUnknownMilestone         = errors.New("unknown-milestone")
	ErrSettingsAuditUnavailable = errors.New("settings-audit-unavailable")
	ErrSettingsAuditFailed      = errors.New("settings-audit-failed")
	ErrCorruptData              = errors.New("corrupt-data")
	ErrValidation               = errors.New("validation")
)
