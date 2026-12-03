package core

import "testing"

func TestNorm(t *testing.T) {
	cases := map[string]string{
		"a":         "a\n",
		"a\n":       "a\n",
		"a\n\n":     "a\n",
		"a\r\n":     "a\n",
		"a\r\n\r\n": "a\n",
		"":          "\n",
		"a\nb\n":    "a\nb\n",
	}
	for in, want := range cases {
		if got := Norm(in); got != want {
			t.Fatalf("Norm(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestCompose(t *testing.T) {
	if got := Compose("", "g\n"); got != "g\n" {
		t.Fatalf("empty exception = %q", got)
	}
	if got := Compose("e\n", "g"); got != "e\n\n\ng\n" {
		t.Fatalf("compose = %q", got)
	}
}

func TestComputeStatus(t *testing.T) {
	expected := "a\n"
	if got := ComputeStatus(nil, expected); got != RuleMissing {
		t.Fatalf("missing = %v", got)
	}
	disk := "a\r\n\r\n"
	if got := ComputeStatus(&disk, expected); got != RuleSynced {
		t.Fatalf("synced = %v", got)
	}
	other := "b\n"
	if got := ComputeStatus(&other, expected); got != RuleDrifted {
		t.Fatalf("drifted = %v", got)
	}
}

func TestSHAHelpers(t *testing.T) {
	const abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
	if got := SHA256Hex([]byte("abc")); got != abc {
		t.Fatalf("hash = %s", got)
	}
	if !IsHex64(abc) || !IsHex64("ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef0123456789") {
		t.Fatal("expected valid hex64")
	}
	for _, bad := range []string{"", "abc", abc + "0", "g" + abc[1:]} {
		if IsHex64(bad) {
			t.Fatalf("expected invalid %q", bad)
		}
	}
}
