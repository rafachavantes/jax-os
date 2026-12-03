package core

import (
	"encoding/json"
	"testing"
)

func TestOkEnvelope(t *testing.T) {
	got, err := json.Marshal(OkEnvelope(42))
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if string(got) != `{"ok":true,"data":42}` {
		t.Fatalf("got %s", got)
	}
}

func TestOkEnvelopePreservesEmptyValues(t *testing.T) {
	for _, tc := range []struct {
		name string
		val  any
		want string
	}{
		{"nil", nil, `{"ok":true,"data":null}`},
		{"empty slice", []int{}, `{"ok":true,"data":[]}`},
		{"false", false, `{"ok":true,"data":false}`},
		{"zero", 0, `{"ok":true,"data":0}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, _ := json.Marshal(OkEnvelope(tc.val))
			if string(got) != tc.want {
				t.Fatalf("got %s want %s", got, tc.want)
			}
		})
	}
}

func TestErrEnvelope(t *testing.T) {
	got, err := json.Marshal(ErrEnvelope("boom"))
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if string(got) != `{"ok":false,"error":"boom"}` {
		t.Fatalf("got %s", got)
	}
}

func TestMutationFailureMarshalsKebabCase(t *testing.T) {
	f := MutationFailure{
		OK:     false,
		Code:   MutationFailureAuditFinalizationFail,
		Effect: MutationEffectApplied,
		Audit:  MutationAuditPending,
		Error:  "action applied but audit recording failed",
	}
	got, _ := json.Marshal(f)
	want := `{"ok":false,"code":"audit-finalization-failed","effect":"applied","audit":"pending","error":"action applied but audit recording failed"}`
	if string(got) != want {
		t.Fatalf("got %s", got)
	}
	for code, want := range map[MutationFailureCode]string{
		MutationFailureAuditUnavailable:      "audit-unavailable",
		MutationFailureRejected:              "mutation-rejected",
		MutationFailureUnconfirmed:           "mutation-unconfirmed",
		MutationFailureAuditFinalizationFail: "audit-finalization-failed",
	} {
		if string(code) != want {
			t.Fatalf("code %q != %q", code, want)
		}
	}
	for effect, want := range map[MutationEffect]string{
		MutationEffectNotApplied:  "not-applied",
		MutationEffectUnconfirmed: "unconfirmed",
		MutationEffectApplied:     "applied",
	} {
		if string(effect) != want {
			t.Fatalf("effect %q != %q", effect, want)
		}
	}
	for audit, want := range map[MutationAuditState]string{
		MutationAuditUnavailable: "unavailable",
		MutationAuditRecorded:    "recorded",
		MutationAuditPending:     "pending",
	} {
		if string(audit) != want {
			t.Fatalf("audit %q != %q", audit, want)
		}
	}
}
