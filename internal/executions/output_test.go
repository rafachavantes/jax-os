package executions

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestOutputRedactHashStable(t *testing.T) {
	got := sha256Hex16("my-unprefixed-secret-part-id")
	if len(got) != 16 {
		t.Fatalf("hash len = %d, want 16", len(got))
	}
	for _, c := range got {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			t.Fatalf("hash %q is not lowercase hex", got)
		}
	}
	if got != sha256Hex16("my-unprefixed-secret-part-id") {
		t.Fatal("hash is not deterministic")
	}
	if got == sha256Hex16("other") {
		t.Fatal("hash collision on distinct input")
	}
}

func TestOutputRedactJSONStrict(t *testing.T) {
	if _, ok := decodeJSONStrict(`{"a":1} trailing`); ok {
		t.Fatal("accepted trailing garbage")
	}
	if _, ok := decodeJSONStrict(`"just a string"`); ok {
		t.Fatal("accepted a primitive")
	}
	if _, ok := decodeJSONStrict(`{"a":1`); ok {
		t.Fatal("accepted truncated JSON")
	}
	val, ok := decodeJSONStrict(`{"a":1e400}`)
	if !ok {
		t.Fatal("rejected oversized number JSON")
	}
	obj := val.(map[string]any)
	if _, isNum := obj["a"].(json.Number); !isNum {
		t.Fatalf("expected json.Number, got %T", obj["a"])
	}
	if _, ok := decodeJSONStrict(`[{"a":1}]`); !ok {
		t.Fatal("rejected top-level array")
	}
}

func TestOutputRedactJSONKeys(t *testing.T) {
	raw := `{"api_key":"a","apiKey":"b","access_token":"c","accessToken":"d","clientSecret":"e","dbPassword":"f","privateKey":"g","credentials":{"x":"h"},"set-cookie":["i"],"session_id":"j","sessionID":"k","sid":"l","api\u005fkey":"m","OAuthToken":"n","tokens":7,"input_tokens":8,"output_tokens":9,"cached_input_tokens":10,"cache_write_input_tokens":11,"reasoning_output_tokens":12,"total_tokens":13,"inputTokens":14,"outputTokens":15,"outside":"ok","inside":"ok","consider":"ok","nested":{"token":"secret","accessToken":"abc"},"num":{"secret":123}}`
	val, ok := decodeJSONStrict(raw)
	if !ok {
		t.Fatal("decode failed")
	}
	scrubbed := redactJSONValue(val)
	b, err := json.Marshal(scrubbed)
	if err != nil {
		t.Fatal(err)
	}
	out := string(b)
	for _, secret := range []string{`"a"`, `"b"`, `"c"`, `"d"`, `"e"`, `"f"`, `"g"`, `"h"`, `"i"`, `"j"`, `"k"`, `"l"`, `"m"`, `"n"`, `:"secret"`, `:"abc"`} {
		if strings.Contains(out, secret) {
			t.Fatalf("secret %s leaked: %s", secret, out)
		}
	}
	for _, benign := range []string{`"outside":"ok"`, `"tokens":7`, `"input_tokens":8`, `"output_tokens":9`, `"inputTokens":14`, `"outputTokens":15`} {
		if !strings.Contains(out, benign) {
			t.Fatalf("benign key lost from %s", out)
		}
	}
	if !strings.Contains(out, `"num":{"secret":"[REDACTED]"}`) {
		t.Fatalf("numeric secret not redacted: %s", out)
	}
}

func TestOutputRedactEmbeddedJSONAndPEMStateless(t *testing.T) {
	inner := `{"api_key":"plain-secret","ok":true}`
	got := redactStatelessString(inner)
	if strings.Contains(got, "plain-secret") {
		t.Fatalf("embedded JSON secret leaked: %s", got)
	}
	pem := "prefix " + testPEM("RSA", "body") + " suffix"
	got = redactStatelessString(pem)
	if strings.Contains(got, "body") {
		t.Fatalf("inline PEM leaked: %s", got)
	}
}

func TestOutputRedactTextStateless(t *testing.T) {
	multi := "{\"api_key\":\"plain-secret\"}\nline2"
	got := redactTextStateless(multi)
	if strings.Contains(got, "plain-secret") {
		t.Fatalf("per-line JSON secret leaked: %s", got)
	}
	canonical := "api_key=sk-supersecretvalue"
	got = redactTextStateless(canonical)
	if strings.Contains(got, "sk-supersecretvalue") {
		t.Fatalf("canonical pattern leaked: %s", got)
	}
}

func testPEM(label, body string) string {
	return "-----BEGIN " + label + " PRIVATE KEY-----\n" + body + "\n-----END " + label + " PRIVATE KEY-----"
}

func TestOutputRedactPEM(t *testing.T) {
	t.Run("single-line", func(t *testing.T) {
		var st pemState
		out, withheld := redactPEM("before "+testPEM("RSA", "keybody")+" after", &st)
		if withheld {
			t.Fatal("unexpected withhold")
		}
		if strings.Contains(out, "keybody") || strings.Contains(out, "BEGIN RSA") {
			t.Fatalf("PEM leaked: %s", out)
		}
		if st.inPrivateKey() || st.inPrivateKeyUncertain {
			t.Fatalf("state not clean: %+v", st)
		}
	})
	t.Run("two-pems-one-line", func(t *testing.T) {
		var st pemState
		out, _ := redactPEM(testPEM("RSA", "one")+" mid "+testPEM("EC", "two"), &st)
		if strings.Contains(out, "one") || strings.Contains(out, "two") {
			t.Fatalf("PEM bodies leaked: %s", out)
		}
	})
	t.Run("unclosed-cross-record", func(t *testing.T) {
		var st pemState
		out, _ := redactPEM("-----BEGIN RSA PRIVATE KEY-----\nMIIEbodypart1", &st)
		if !strings.Contains(out, outputRedactedLiteral) || strings.Contains(out, "MIIEbodypart1") {
			t.Fatalf("unclosed PEM not redacted: %s", out)
		}
		if !st.inPrivateKey() {
			t.Fatal("state should remain in private key")
		}
		bodyOnly, _ := redactPEM("MIIEbodypart2", &st)
		if bodyOnly != outputRedactedLiteral {
			t.Fatalf("body-only record = %q", bodyOnly)
		}
		out, _ = redactPEM("still-body\n-----END RSA PRIVATE KEY-----\ntrailing", &st)
		if strings.Contains(out, "still-body") {
			t.Fatalf("body leaked: %s", out)
		}
		if st.inPrivateKey() {
			t.Fatal("state should be closed")
		}
		if !strings.Contains(out, "trailing") {
			t.Fatalf("trailing text lost: %s", out)
		}
	})
	t.Run("nested-distinct-labels", func(t *testing.T) {
		var st pemState
		s := "-----BEGIN RSA PRIVATE KEY-----\nBEGINBODY-----BEGIN EC PRIVATE KEY-----\nECBODY-----END EC PRIVATE KEY-----\nRSABODY-----END RSA PRIVATE KEY-----\ntail"
		out, _ := redactPEM(s, &st)
		if strings.Contains(out, "BEGINBODY") || strings.Contains(out, "ECBODY") || strings.Contains(out, "RSABODY") {
			t.Fatalf("nested PEM leaked: %s", out)
		}
		if !st.inPrivateKeyUncertain {
			t.Fatal("nested PEM must leave state uncertain")
		}
	})
	t.Run("interleaved-mismatch", func(t *testing.T) {
		var st pemState
		s := "-----BEGIN RSA PRIVATE KEY----- x -----BEGIN EC PRIVATE KEY----- y -----END RSA PRIVATE KEY----- z"
		out, _ := redactPEM(s, &st)
		if strings.Contains(out, " x ") || strings.Contains(out, " y ") || strings.Contains(out, " z") {
			t.Fatalf("mismatched PEM leaked: %s", out)
		}
		if !st.inPrivateKeyUncertain {
			t.Fatal("mismatch must leave state uncertain")
		}
	})
	t.Run("triple-nested-identical", func(t *testing.T) {
		var st pemState
		s := "-----BEGIN RSA PRIVATE KEY-----a-----BEGIN RSA PRIVATE KEY-----b-----BEGIN RSA PRIVATE KEY-----c-----END RSA PRIVATE KEY-----stillredacted-----END RSA PRIVATE KEY-----stillredacted2-----END RSA PRIVATE KEY-----tail"
		out, _ := redactPEM(s, &st)
		if strings.Contains(out, "stillredacted") || strings.Contains(out, "stillredacted2") {
			t.Fatalf("triple-nested leak: %s", out)
		}
		if !st.inPrivateKeyUncertain {
			t.Fatal("triple-nested should be uncertain")
		}
	})
	t.Run("depth-overflow-fail-closed", func(t *testing.T) {
		var st pemState
		s := strings.Repeat("-----BEGIN RSA PRIVATE KEY-----", 20) + "body"
		out, _ := redactPEM(s, &st)
		if strings.Contains(out, "body") {
			t.Fatalf("overflow leaked: %s", out)
		}
		if !st.depthOverflowed || !st.inPrivateKey() {
			t.Fatalf("depth overflow state: %+v", st)
		}
		for i := 0; i < 5; i++ {
			out, _ = redactPEM("-----END RSA PRIVATE KEY-----still", &st)
			if !st.inPrivateKey() || strings.Contains(out, "still") {
				t.Fatalf("overflow not fail-closed: %q %+v", out, st)
			}
		}
	})
	t.Run("post-gap-withhold-and-leading-end", func(t *testing.T) {
		var st pemState
		st.inPrivateKeyUncertain = true
		out, withheld := redactPEM("plain text", &st)
		if !withheld || out != outputWithheldAfterGapText {
			t.Fatalf("post-gap text = %q withheld=%v", out, withheld)
		}
		if !st.inPrivateKeyUncertain {
			t.Fatal("uncertainty cleared incorrectly")
		}
		out, withheld = redactPEM("-----END RSA PRIVATE KEY-----resumed", &st)
		if withheld {
			t.Fatal("unexpected withhold after leading END")
		}
		if strings.Contains(out, "resumed") == false {
			t.Fatalf("resumed text lost: %s", out)
		}
		if st.inPrivateKeyUncertain {
			t.Fatal("leading END must clear uncertainty")
		}
	})
	t.Run("post-gap-self-contained-begin-end-keeps-uncertain", func(t *testing.T) {
		var st pemState
		st.inPrivateKeyUncertain = true
		out, withheld := redactPEM("prefix "+testPEM("EC", "selfbody")+" suffix", &st)
		if !withheld || out != outputWithheldAfterGapText {
			t.Fatalf("self-contained post-gap string = %q withheld=%v", out, withheld)
		}
		if z := st; !z.inPrivateKeyUncertain {
			t.Fatal("self-contained BEGIN..END must not clear uncertainty")
		}
		out, _ = redactPEM("-----END EC PRIVATE KEY-----clean", &st)
		if !strings.Contains(out, "clean") || st.inPrivateKeyUncertain {
			t.Fatalf("unmatched leading END did not clear: %q %+v", out, st)
		}
	})
	t.Run("unclosed-nested-no-end-then-redact", func(t *testing.T) {
		var st pemState
		s := "-----BEGIN RSA PRIVATE KEY-----a-----BEGIN EC PRIVATE KEY-----b-----END EC PRIVATE KEY-----rsabody"
		stateless := redactStatelessString(s)
		out, withheld := redactPEM(stateless, &st)
		if strings.Contains(out, "rsabody") || strings.Contains(out, "EC PRIVATE") {
			t.Fatalf("nested unclosed leak: %s", out)
		}
		if !st.inPrivateKeyUncertain {
			t.Fatal("nested unclosed should leave uncertain")
		}
		if !withheld && !strings.Contains(out, outputRedactedLiteral) {
			t.Fatalf("unexpected output: %q", out)
		}
	})
	t.Run("linear-time-many-begins", func(t *testing.T) {
		s := strings.Repeat("-----BEGIN RSA PRIVATE KEY-----", 14_000)
		start := time.Now()
		_ = redactStatelessString(s)
		var st pemState
		_, _ = redactPEM(s, &st)
		advancePEMOverflowChunk(s, 0, &st)
		if elapsed := time.Since(start); elapsed > 2*time.Second {
			t.Fatalf("redaction too slow: %s", elapsed)
		}
	})
}

func TestOutputRedactOverflowChunk(t *testing.T) {
	var st pemState
	st.inPrivateKeyUncertain = true
	advancePEMOverflowChunk("-----END RSA PRIVATE KEY-----", 0, &st)
	if !st.inPrivateKeyUncertain {
		t.Fatal("overflow chunk must never clear uncertainty")
	}
	var st2 pemState
	advancePEMOverflowChunk("-----BEGIN RSA PRIVATE KEY-----body-----END RSA PRIVATE KEY-----tail", 30, &st2)
	if st2.inPrivateKey() {
		t.Fatal("chunk scan should close the span")
	}
	// Marker split across chunks is processed exactly once: first chunk sees BEGIN only.
	var st3 pemState
	advancePEMOverflowChunk("-----BEGIN RSA PRIVATE KEY-----", 0, &st3)
	if !st3.inPrivateKey() {
		t.Fatal("first chunk should open")
	}
	advancePEMOverflowChunk("-----BEGIN RSA PRIVATE KEY-----body---", 34, &st3)
	if len(st3.activeLabels) != 1 {
		t.Fatalf("duplicate BEGIN reprocessed: %+v", st3)
	}
}

func TestOutputRedactOmissionMarkers(t *testing.T) {
	if !endsWithOmissionMarker("[jaxflow: 4096 bytes omitted]", true) {
		t.Fatal("intact marker at EOL not detected")
	}
	if !endsWithOmissionMarker("x[jaxflow: 4096 bytes omitted]\r", true) {
		t.Fatal("marker with trailing CR not detected")
	}
	if endsWithOmissionMarker(`{"t":"[jaxflow: 4096 bytes omitted] and more"}`, true) {
		t.Fatal("mid-line marker wrongly detected")
	}
	if endsWithOmissionMarker("[REDACTED] 4096 bytes omitted]", true) {
		t.Fatal("damaged marker detected while running")
	}
	if !endsWithOmissionMarker("[REDACTED] 4096 bytes omitted]", false) {
		t.Fatal("damaged marker not detected when finalized")
	}
	start, end, matched, ok := findOmissionMarker("aaa [REDACTED] 10 bytes omitted] [jaxflow: 20 bytes omitted]", false)
	if !ok || !strings.HasPrefix(matched, "[REDACTED]") {
		t.Fatalf("earliest marker not chosen: %q", matched)
	}
	if start != 4 || end != start+len(matched) {
		t.Fatalf("bad coords: %d %d %q", start, end, matched)
	}
	start, _, _, ok = findOmissionMarker("plain [jaxflow: 10 bytes omitted] tail", true)
	if !ok || start != 6 {
		t.Fatalf("intact marker coords: %d", start)
	}
}

func TestOutputRedactCanonicalAssignTail(t *testing.T) {
	for _, line := range []string{"api_key=", "Authorization: Bearer", "client_secret:", "token =", "secret_token="} {
		if !endsWithCanonicalAssign(line) {
			t.Fatalf("%q should match", line)
		}
	}
	for _, line := range []string{"normal prose", "api_key=realvalue", ""} {
		if endsWithCanonicalAssign(line) {
			t.Fatalf("%q should not match", line)
		}
	}
}

func TestOutputRedactJSONValuePurity(t *testing.T) {
	original := map[string]any{"a": "1", "nested": map[string]any{"token": "x"}}
	clone, _ := json.Marshal(original)
	_ = redactJSONValue(original)
	after, _ := json.Marshal(original)
	if !reflect.DeepEqual(clone, after) {
		t.Fatal("redactJSONValue mutated its input")
	}
}
