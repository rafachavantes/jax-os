package core

// OKResponse and ErrResponse are separate concrete structs so `"data": null`,
// `"data": []`, `"data": false`, or `"data": 0` are never accidentally omitted
// by `omitempty` on success responses, and `"data"` is absent on errors.
type OKResponse[T any] struct {
	OK   bool `json:"ok"`
	Data T    `json:"data"`
}

type ErrResponse struct {
	OK    bool   `json:"ok"`
	Error string `json:"error"`
}

func OkEnvelope[T any](data T) OKResponse[T] { return OKResponse[T]{OK: true, Data: data} }
func ErrEnvelope(msg string) ErrResponse     { return ErrResponse{OK: false, Error: msg} }

type MutationFailureCode string

const (
	MutationFailureAuditUnavailable      MutationFailureCode = "audit-unavailable"
	MutationFailureRejected              MutationFailureCode = "mutation-rejected"
	MutationFailureUnconfirmed           MutationFailureCode = "mutation-unconfirmed"
	MutationFailureAuditFinalizationFail MutationFailureCode = "audit-finalization-failed"
)

type MutationEffect string

const (
	MutationEffectNotApplied  MutationEffect = "not-applied"
	MutationEffectUnconfirmed MutationEffect = "unconfirmed"
	MutationEffectApplied     MutationEffect = "applied"
)

type MutationAuditState string

const (
	MutationAuditUnavailable MutationAuditState = "unavailable"
	MutationAuditRecorded    MutationAuditState = "recorded"
	MutationAuditPending     MutationAuditState = "pending"
)

// MutationFailure mirrors src/lib/mutationOutcome.ts: the wire shape returned
// by RunMutation when the audited write did not fully succeed.
type MutationFailure struct {
	OK     bool                `json:"ok"`
	Code   MutationFailureCode `json:"code"`
	Effect MutationEffect      `json:"effect"`
	Audit  MutationAuditState  `json:"audit"`
	Error  string              `json:"error"`
}
