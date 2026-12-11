package executions

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/rafachavantes/jax-os/internal/core"
	"github.com/rafachavantes/jax-os/internal/db"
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

func lineOffsetAt(lines []string, idx int) int64 {
	var off int64
	for i := 0; i < idx; i++ {
		off += int64(len(lines[i])) + 1
	}
	return off
}

func feedParser(p *outputStreamParser, lines ...string) {
	var offset int64
	for i, line := range lines {
		p.processLine(line, offset, int64(i), true)
		offset += int64(len(line)) + 1
	}
	p.flushRaw()
}

func parserEventsJSON(t *testing.T, p *outputStreamParser) string {
	t.Helper()
	b, err := json.Marshal(p.events())
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestOutputParserOpenCode(t *testing.T) {
	p := newOutputStreamParser(true)
	lines := []string{
		`{"type":"step_start","timestamp":1700000000000,"part":{"id":"p1","type":"step-start"}}`,
		`{"type":"reasoning","timestamp":1700000000001,"part":{"id":"p2","type":"reasoning","text":"thinking hard","time":{"start":1,"end":51}}}`,
		`{"type":"tool_use","timestamp":1700000000002,"part":{"id":"p3","type":"tool","tool":"bash","state":{"status":"completed","input":{"command":"echo hi"},"output":"hi\n","time":{"start":10,"end":20},"metadata":{"exit":0}}}}`,
		`{"type":"tool_use","timestamp":1700000000003,"part":{"id":"p4","type":"tool","tool":"bash","state":{"status":"completed","input":{"command":"false"},"metadata":{"exit":1}}}}`,
		`{"type":"text","timestamp":1700000000004,"part":{"id":"p5","type":"text","text":"hello world"}}`,
		`{"type":"step_finish","timestamp":1700000000005,"part":{"id":"p6","type":"step-finish","reason":"tool-calls","tokens":{"input":100,"output":50,"reasoning":5,"cache":{"read":7,"write":3}},"cost":0.05}}`,
		`{"type":"error","timestamp":1700000000006,"error":{"name":"Boom","data":{"message":"bad thing"}}}`,
	}
	feedParser(p, lines...)
	events := p.events()
	if len(events) != 7 {
		t.Fatalf("events = %d, want 7: %s", len(events), parserEventsJSON(t, p))
	}
	if p.totalEventsParsed != 7 || !p.sawStructured || p.format("present") != "structured" {
		t.Fatalf("parser totals: parsed=%d structured=%v", p.totalEventsParsed, p.sawStructured)
	}
	want := RunOutputSummary{ToolCalls: 2, ToolErrors: 1, Messages: 1, Thinking: 1, Errors: 1, Steps: 1,
		Tokens: OutputTokens{Input: 100, Output: 50, Reasoning: 5, CacheRead: 7, CacheWrite: 3}, TotalCostUSD: 0.05}
	if !reflect.DeepEqual(p.summary, want) {
		t.Fatalf("summary = %+v, want %+v", p.summary, want)
	}
	tool := events[2]
	if tool.Kind != "tool" || tool.Title != "echo hi" || tool.Input != "echo hi" || tool.Output != "hi\n" || tool.Status != "completed" {
		t.Fatalf("unexpected bash event: %+v", tool)
	}
	if tool.ID != "oc-"+sha256Hex16("p3")+"-o"+strconv.FormatInt(lineOffsetAt(lines, 2), 10) {
		t.Fatalf("bad tool id: %s", tool.ID)
	}
	if tool.DurationMs == nil || *tool.DurationMs != 10 {
		t.Fatalf("duration = %v", tool.DurationMs)
	}
	if events[3].Status != "error" || events[3].Title != "false" {
		t.Fatalf("exit-code error event: %+v", events[3])
	}
	if events[4].Kind != "message" || events[4].Text != "hello world" {
		t.Fatalf("message event: %+v", events[4])
	}
	if events[1].Kind != "thinking" || events[1].DurationMs == nil || *events[1].DurationMs != 50 {
		t.Fatalf("thinking event: %+v", events[1])
	}
	if events[6].Kind != "error" || events[6].Title != "Boom" || events[6].Text != "bad thing" {
		t.Fatalf("error event: %+v", events[6])
	}
}

func TestOutputParserCodexPairing(t *testing.T) {
	p := newOutputStreamParser(true)
	lines := []string{
		`{"type":"thread.started","thread_id":"t1"}`,
		`{"type":"turn.started"}`,
		`{"type":"item.started","item":{"id":"i1","type":"command_execution","command":"ls","status":"in_progress"}}`,
		`{"type":"item.completed","item":{"id":"i1","type":"command_execution","command":"ls","status":"completed","exit_code":0,"aggregated_output":"a\n"}}`,
		`{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":20,"reasoning_output_tokens":3,"cached_input_tokens":4,"cache_write_input_tokens":5}}`,
	}
	feedParser(p, lines...)
	events := p.events()
	if len(events) != 4 {
		t.Fatalf("events = %d, want 4: %s", len(events), parserEventsJSON(t, p))
	}
	if p.totalEventsParsed != 4 {
		t.Fatalf("totalEventsParsed = %d, want 4 (completion must not double count)", p.totalEventsParsed)
	}
	if p.summary.ToolCalls != 1 || p.summary.ToolErrors != 0 || p.summary.Steps != 1 {
		t.Fatalf("summary = %+v", p.summary)
	}
	tool := events[2]
	wantID := "cx-" + sha256Hex16("i1") + "-o" + strconv.FormatInt(lineOffsetAt(lines, 2), 10)
	if tool.ID != wantID {
		t.Fatalf("paired id = %s, want %s", tool.ID, wantID)
	}
	if tool.Status != "completed" || tool.Output != "a\n" || tool.Title != "ls" {
		t.Fatalf("paired event = %+v", tool)
	}
	if events[3].Tokens == nil || events[3].Tokens.Input != 10 || events[3].Tokens.CacheWrite != 5 {
		t.Fatalf("turn tokens = %+v", events[3].Tokens)
	}
}

func TestOutputParserCodexFIFOSharedID(t *testing.T) {
	p := newOutputStreamParser(true)
	feedParser(p,
		`{"type":"item.started","item":{"id":"shared","type":"command_execution","command":"one","status":"in_progress"}}`,
		`{"type":"item.started","item":{"id":"shared","type":"command_execution","command":"two","status":"in_progress"}}`,
		`{"type":"item.completed","item":{"id":"shared","type":"command_execution","command":"one","status":"completed","exit_code":0,"aggregated_output":"out-one"}}`,
		`{"type":"item.completed","item":{"id":"shared","type":"command_execution","command":"two","status":"completed","exit_code":0,"aggregated_output":"out-two"}}`,
	)
	events := p.events()
	if len(events) != 2 {
		t.Fatalf("events = %d, want 2: %s", len(events), parserEventsJSON(t, p))
	}
	if events[0].Input != "one" || events[0].Output != "out-one" || events[1].Input != "two" || events[1].Output != "out-two" {
		t.Fatalf("FIFO pairing wrong: %+v / %+v", events[0], events[1])
	}
	if events[0].ID == events[1].ID {
		t.Fatal("start offsets must give distinct IDs")
	}
	if p.summary.ToolCalls != 2 || p.totalEventsParsed != 2 {
		t.Fatalf("totals: %+v parsed=%d", p.summary, p.totalEventsParsed)
	}
}

func TestOutputParserCodexEvictedStartAndStrayCompletion(t *testing.T) {
	p := newOutputStreamParser(true)
	p.processLine(`{"type":"item.started","item":{"id":"evicted","type":"command_execution","command":"x","status":"in_progress"}}`, 0, 0, true)
	for i := 0; i < outputMaxEvents; i++ {
		p.processLine(`{"type":"turn.started"}`, int64(50+i*30), int64(1+i), true)
	}
	p.processLine(`{"type":"item.completed","item":{"id":"evicted","type":"command_execution","command":"x","status":"completed","exit_code":0,"aggregated_output":"done"}}`, 100_000, int64(1+outputMaxEvents), true)
	p.processLine(`{"type":"item.completed","item":{"id":"stray","type":"command_execution","command":"s","status":"completed","exit_code":0,"aggregated_output":"stray-out"}}`, 200_000, int64(2+outputMaxEvents), true)
	events := p.events()
	if len(events) != outputMaxEvents || !p.eventsTruncated {
		t.Fatalf("ring bounds: len=%d truncated=%v", len(events), p.eventsTruncated)
	}
	last := events[len(events)-1]
	if last.ID != "cx-"+sha256Hex16("stray")+"-o200000" || last.Output != "stray-out" {
		t.Fatalf("stray completion = %+v", last)
	}
	found := false
	for _, ev := range events {
		if ev.ID == "cx-"+sha256Hex16("evicted")+"-o0" {
			if ev.Output != "done" || ev.Status != "completed" {
				t.Fatalf("evicted-start completion = %+v", ev)
			}
			found = true
		}
	}
	if !found {
		t.Fatalf("evicted-start completion missing: %s", parserEventsJSON(t, p))
	}
	if p.summary.ToolCalls != 2 || p.totalEventsParsed != outputMaxEvents+2 {
		t.Fatalf("totals: %+v parsed=%d", p.summary, p.totalEventsParsed)
	}
}

func TestOutputParserCodexPreTailPairing(t *testing.T) {
	p := newOutputStreamParser(true)
	p.processLine(`{"type":"item.started","item":{"id":"pre","type":"command_execution","command":"precmd","status":"in_progress"}}`, 0, 0, false)
	p.processLine(`{"type":"item.completed","item":{"id":"pre","type":"command_execution","command":"precmd","status":"completed","exit_code":0,"aggregated_output":"preout"}}`, 80, 1, true)
	events := p.events()
	if len(events) != 1 {
		t.Fatalf("events = %d, want 1: %s", len(events), parserEventsJSON(t, p))
	}
	if events[0].ID != "cx-"+sha256Hex16("pre")+"-o0" || events[0].Output != "preout" {
		t.Fatalf("pre-tail pairing = %+v", events[0])
	}
	if p.totalEventsParsed != 1 || p.summary.ToolCalls != 1 {
		t.Fatalf("pre-tail totals: %+v parsed=%d", p.summary, p.totalEventsParsed)
	}
}

func TestOutputParserCodexItemKinds(t *testing.T) {
	p := newOutputStreamParser(true)
	feedParser(p,
		`{"type":"item.started","item":{"id":"r1","type":"reasoning","text":"pondering"}}`,
		`{"type":"item.completed","item":{"id":"m1","type":"mcp_tool_call","server":"srv","tool":"do","status":"completed","arguments":{"a":1},"result":{"b":2}}}`,
		`{"type":"item.completed","item":{"id":"f1","type":"file_change","status":"completed","changes":[{"path":"a.txt","kind":"edit"}]}}`,
		`{"type":"item.completed","item":{"id":"e1","type":"error","message":"bad"}}`,
		`{"type":"turn.failed","error":{"message":"turn broke"}}`,
		`{"type":"error","message":"top broke"}`,
	)
	events := p.events()
	if len(events) != 6 {
		t.Fatalf("events = %d: %s", len(events), parserEventsJSON(t, p))
	}
	if events[0].Kind != "thinking" || events[0].Text != "pondering" {
		t.Fatalf("reasoning = %+v", events[0])
	}
	if events[1].Kind != "tool" || events[1].Tool != "mcp" || events[1].Title != "srv/do" {
		t.Fatalf("mcp = %+v", events[1])
	}
	if !strings.Contains(events[1].Input, `"a":1`) || !strings.Contains(events[1].Output, `"b":2`) {
		t.Fatalf("mcp input/output = %+v", events[1])
	}
	if events[2].Tool != "file_change" || !strings.Contains(events[2].Input, "a.txt") {
		t.Fatalf("file_change = %+v", events[2])
	}
	if events[3].Kind != "error" || events[3].Text != "bad" {
		t.Fatalf("item error = %+v", events[3])
	}
	if events[4].Kind != "error" || events[4].Text != "turn broke" || events[5].Text != "top broke" {
		t.Fatalf("turn/top errors = %+v / %+v", events[4], events[5])
	}
	if p.summary.Thinking != 1 || p.summary.ToolCalls != 2 || p.summary.Errors != 3 {
		t.Fatalf("summary = %+v", p.summary)
	}
}

func TestOutputParserOmissionMarkers(t *testing.T) {
	p := newOutputStreamParser(true)
	feedParser(p, `[jaxflow: 4096 bytes omitted]`)
	if !p.jaxflowOmitted || !p.pem.inPrivateKeyUncertain {
		t.Fatal("standalone marker must set omission + uncertainty")
	}
	events := p.events()
	if len(events) != 1 || events[0].Kind != "omitted" || events[0].ID != "omit-0" || events[0].Text != "[jaxflow: 4096 bytes omitted]" {
		t.Fatalf("omitted event = %+v", events)
	}

	p2 := newOutputStreamParser(true)
	feedParser(p2, `{"type":"text","part":{"text":"sk-partial-secret[jaxflow: 4096 bytes omitted]`)
	if !p2.jaxflowOmitted {
		t.Fatal("inline marker must set omission")
	}
	if events := p2.events(); len(events) != 1 || events[0].Kind != "omitted" ||
		!strings.Contains(events[0].Text, "[REDACTED: partial line before capture omission]") {
		t.Fatalf("inline omitted event = %+v", events)
	}
	if strings.Contains(parserEventsJSON(t, p2), "sk-partial-secret") {
		t.Fatal("partial prefix leaked")
	}

	p3 := newOutputStreamParser(true)
	feedParser(p3, `{"type":"text","timestamp":1,"part":{"text":"quotes [jaxflow: 4096 bytes omitted] inside"}}`)
	if p3.jaxflowOmitted {
		t.Fatal("valid NDJSON quoting the marker must not set omission")
	}
	if events := p3.events(); len(events) != 1 || events[0].Kind != "message" || !strings.Contains(events[0].Text, "[jaxflow: 4096 bytes omitted]") {
		t.Fatalf("quoted marker event = %+v", events)
	}

	p4 := newOutputStreamParser(true)
	feedParser(p4, `pre[jaxflow: 5 bytes omitted]-----END RSA PRIVATE KEY-----tail[jaxflow: 6 bytes omitted]trailing`)
	var omitted []OutputEvent
	for _, ev := range p4.events() {
		if ev.Kind == "omitted" {
			omitted = append(omitted, ev)
		}
	}
	if len(omitted) != 2 {
		t.Fatalf("omitted events = %d: %s", len(omitted), parserEventsJSON(t, p4))
	}
	if omitted[0].ID >= omitted[1].ID {
		t.Fatalf("source order wrong: %s vs %s", omitted[0].ID, omitted[1].ID)
	}
	if !p4.jaxflowOmitted || !p4.pem.inPrivateKeyUncertain {
		t.Fatal("second marker must re-arm uncertainty")
	}
	js := parserEventsJSON(t, p4)
	if strings.Contains(js, "trailing") || strings.Contains(js, "tail") {
		t.Fatalf("post-marker trailing bytes leaked: %s", js)
	}
}

func TestOutputParserRawBucketsAndAssignmentContinuation(t *testing.T) {
	p := newOutputStreamParser(true)
	feedParser(p, "api_key=", "plain-value")
	events := p.events()
	if len(events) != 1 || events[0].Kind != "raw" {
		t.Fatalf("events = %+v", events)
	}
	if strings.Contains(events[0].Text, "plain-value") || !strings.Contains(events[0].Text, "api_key=") {
		t.Fatalf("cross-newline assignment not redacted: %q", events[0].Text)
	}

	p2 := newOutputStreamParser(true)
	feedParser(p2, "api_key=", "secret_token=", "plain-secret-value")
	if js := parserEventsJSON(t, p2); strings.Contains(js, "plain-secret-value") {
		t.Fatalf("consecutive headers leaked: %s", js)
	}

	p3 := newOutputStreamParser(true)
	feedParser(p3, "first-a", "first-b", `{"type":"step_start","timestamp":1,"part":{"id":"x","type":"step-start"}}`, "second-a")
	raws := make([]OutputEvent, 0)
	for _, ev := range p3.events() {
		if ev.Kind == "raw" {
			raws = append(raws, ev)
		}
	}
	if len(raws) != 2 {
		t.Fatalf("raw blocks = %d: %s", len(raws), parserEventsJSON(t, p3))
	}
	if raws[0].Text != "first-a\nfirst-b" || raws[1].Text != "second-a" {
		t.Fatalf("raw split wrong: %q / %q", raws[0].Text, raws[1].Text)
	}
	if raws[0].ID != "raw-0-0" || raws[1].ID != "raw-0-3" {
		t.Fatalf("raw ids: %s / %s", raws[0].ID, raws[1].ID)
	}

	p4 := newOutputStreamParser(true)
	feedParser(p4,
		`{"api_key":"plain-secret"}`,
		`[{"api\u005fkey":"plain-array-secret"}]`,
		`{"huge":1e400,"api\u005fkey":"plain-huge-num-secret"}`,
	)
	js := parserEventsJSON(t, p4)
	for _, secret := range []string{"plain-secret", "plain-array-secret", "plain-huge-num-secret"} {
		if strings.Contains(js, secret) {
			t.Fatalf("non-runtime JSON secret leaked: %s", js)
		}
	}
	if p4.jaxflowOmitted {
		t.Fatal("non-runtime JSON must never trigger omission detection")
	}
	if !strings.Contains(js, `"kind":"raw"`) {
		t.Fatalf("non-runtime JSON should render raw: %s", js)
	}
}

func TestOutputParserWithheldCoalescingAndTailSpan(t *testing.T) {
	p := newOutputStreamParser(true)
	feedParser(p,
		"-----BEGIN RSA PRIVATE KEY-----",
		"body-1",
		"body-2",
		"-----END RSA PRIVATE KEY-----",
	)
	events := p.events()
	if len(events) != 1 || events[0].Kind != "raw" {
		t.Fatalf("events = %+v", events)
	}
	text := events[0].Text
	if strings.Count(text, outputRedactedLiteral) != 4 {
		t.Fatalf("in-key lines must each redact: %q", text)
	}
	if strings.Contains(text, "body-1") || strings.Contains(text, "body-2") {
		t.Fatalf("PEM body leaked: %q", text)
	}

	p2 := newOutputStreamParser(true)
	feedParser(p2, "[jaxflow: 4096 bytes omitted]", "gap-body-1", "gap-body-2", "-----END RSA PRIVATE KEY-----resumed")
	var raws []OutputEvent
	for _, ev := range p2.events() {
		if ev.Kind == "raw" {
			raws = append(raws, ev)
		}
	}
	if len(raws) != 1 || strings.Count(raws[0].Text, outputWithheldAfterGapText) != 1 {
		t.Fatalf("post-gap withheld span = %+v", raws)
	}
	if !strings.Contains(raws[0].Text, "resumed") {
		t.Fatalf("resumed text lost: %q", raws[0].Text)
	}

	p3 := newOutputStreamParser(true)
	p3.processLine("[jaxflow: 4096 bytes omitted]", 0, 0, false)
	p3.processLine("pre-tail-body", 40, 1, false)
	p3.processLine("tail-body", 60, 2, true)
	p3.flushRaw()
	events = p3.events()
	if len(events) != 1 || events[0].Kind != "raw" || events[0].Text != outputWithheldAfterGapText {
		t.Fatalf("pre-tail withheld span = %+v", events)
	}
	if events[0].ID != "raw-0-1" {
		t.Fatalf("raw span id = %s", events[0].ID)
	}
}

func TestOutputParserPreTailRawSpanStart(t *testing.T) {
	p := newOutputStreamParser(true)
	var offset int64
	for i := 0; i < 56; i++ {
		line := "preline"
		p.processLine(line, offset, int64(i), false)
		offset += int64(len(line)) + 1
	}
	p.processLine("tail-line", offset, 56, true)
	p.flushRaw()
	events := p.events()
	if len(events) != 1 || events[0].ID != "raw-1-40" || events[0].Text != "tail-line" {
		t.Fatalf("pre-tail span = %+v", events)
	}
}

func TestOutputParserRawBucketsAt40Lines(t *testing.T) {
	lines := make([]string, 120)
	for i := range lines {
		lines[i] = "stderr-" + strings.Repeat("x", 4)
	}
	p2 := newOutputStreamParser(true)
	var offset int64
	for i, line := range lines {
		emit := i >= 56
		p2.processLine(line, offset, int64(i), emit)
		offset += int64(len(line)) + 1
	}
	p2.flushRaw()
	var raws []OutputEvent
	for _, ev := range p2.events() {
		if ev.Kind == "raw" {
			raws = append(raws, ev)
		}
	}
	if len(raws) != 2 || raws[0].ID != "raw-1-40" || raws[1].ID != "raw-2-80" {
		t.Fatalf("bucket ids = %+v", raws)
	}
}

func TestOutputParserScrubsAllFieldsAndOpaqueIDs(t *testing.T) {
	p := newOutputStreamParser(true)
	feedParser(p,
		`{"type":"tool_use","timestamp":1,"part":{"id":"my-unprefixed-secret-part-id","tool":"bash","state":{"status":"completed","title":"t","input":{"api_key":"my-plain-value","nested":{"token":"xyz","accessToken":"abc"},"command":"curl"},"output":"{\"api_key\":\"plain-secret\"}","metadata":{"exit":0}}}}`,
		`{"type":"tool_use","timestamp":2,"part":{"id":"pem-tool","tool":"MIIEvQIBADAN","state":{"status":"completed","input":{"command":"-----BEGIN RSA PRIVATE KEY-----\nbody"},"metadata":{"exit":0}}}}`,
		`{"type":"step_finish","timestamp":3,"part":{"reason":"tool-calls"}}`,
		`{"type":"step_finish","timestamp":3,"part":{"reason":"MIIEvQIBADAN"}}`,
	)
	js := parserEventsJSON(t, p)
	for _, leaked := range []string{"my-unprefixed-secret-part-id", "my-plain-value", `"xyz"`, `"abc"`, "plain-secret", "MIIEvQIBADAN", "body\""} {
		if strings.Contains(js, leaked) {
			t.Fatalf("%s leaked: %s", leaked, js)
		}
	}
	events := p.events()
	if !strings.HasPrefix(events[0].ID, "oc-"+sha256Hex16("my-unprefixed-secret-part-id")+"-o") {
		t.Fatalf("opaque id = %s", events[0].ID)
	}
	if events[1].Tool != outputRedactedLiteral {
		t.Fatalf("tool during active PEM must be withheld: %+v", events[1])
	}
	if p.pem.inPrivateKey() == false {
		t.Fatal("unclosed PEM should stay open")
	}
}

func TestOutputParserBounds(t *testing.T) {
	p := newOutputStreamParser(true)
	for i := 0; i < 600; i++ {
		p.processLine(`{"type":"text","timestamp":1,"part":{"text":"msg"}}`, int64(i*40), int64(i), true)
	}
	p.flushRaw()
	if len(p.events()) != outputMaxEvents || !p.eventsTruncated {
		t.Fatalf("ring bounds: len=%d truncated=%v", len(p.events()), p.eventsTruncated)
	}
	if p.totalEventsParsed != 600 || p.summary.Messages != 600 {
		t.Fatalf("totals: parsed=%d summary=%+v", p.totalEventsParsed, p.summary)
	}

	big := strings.Repeat("a", 20<<10)
	p2 := newOutputStreamParser(true)
	feedParser(p2, big)
	events := p2.events()
	if len(events) != 1 || !events[0].Truncated || len(events[0].Text) != outputEventFieldMaxBytes {
		t.Fatalf("16 KiB truncation: len=%d truncated=%v", len(events[0].Text), events[0].Truncated)
	}

	budgetEvents := make([]OutputEvent, 40)
	for i := range budgetEvents {
		budgetEvents[i] = OutputEvent{ID: "e", Text: strings.Repeat("b", outputEventFieldMaxBytes)}
	}
	applyBodyBudget(budgetEvents, outputTotalBodyBudgetBytes)
	kept := 0
	for _, ev := range budgetEvents {
		if ev.Text != "" {
			kept++
		}
		if ev.Text == "" && !ev.DetailOmitted {
			t.Fatal("trimmed detail must set DetailOmitted")
		}
	}
	if kept != outputTotalBodyBudgetBytes/outputEventFieldMaxBytes {
		t.Fatalf("kept %d events", kept)
	}
}

func TestOutputParserFormatAndCoverageHint(t *testing.T) {
	p := newOutputStreamParser(true)
	if p.format("empty") != "empty" || p.format("missing") != "empty" {
		t.Fatal("empty states must report empty format")
	}
	feedParser(p, "plain one", "plain two")
	if p.format("present") != "plain-text" {
		t.Fatalf("format = %s", p.format("present"))
	}
	if coverageHintFor("claude", "reviewer") != "stderr-only" ||
		coverageHintFor("opencode-builder", "builder") != "structured" ||
		coverageHintFor("codex", "builder") != "structured" ||
		coverageHintFor("claude", "builder") != "plain-text" {
		t.Fatal("coverage hints wrong")
	}
}

func getRunState(runID, project, outcome string, terminal bool) db.CurrentExecutionState {
	row := &db.ExecutionRow{
		Destination: project,
		RunID:       runID,
		Outcome:     outcome,
		Terminal:    terminal,
	}
	return db.CurrentExecutionState{Destination: project, RunID: runID, Row: row}
}

func outputFixture(t *testing.T) (root, repo, runID string) {
	t.Helper()
	root = t.TempDir()
	repo = filepath.Join(root, "demo")
	if err := os.MkdirAll(filepath.Join(repo, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	return root, repo, "111111111111"
}

func shortOutputFixture(t *testing.T) (root, repo string) {
	t.Helper()
	root, err := os.MkdirTemp("", "jaxout-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(root) })
	repo = filepath.Join(root, "demo")
	if err := os.MkdirAll(filepath.Join(repo, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	return root, repo
}

func writeOutputLauncher(t *testing.T, root string) string {
	t.Helper()
	launcher := filepath.Join(root, "bin", "jaxos")
	writeFile(t, launcher, "#!/bin/sh\n")
	if err := os.Chmod(launcher, 0o755); err != nil {
		t.Fatal(err)
	}
	return launcher
}

func writeOutputManifest(t *testing.T, repo, runID, project, extra string) {
	t.Helper()
	manifest := `{"run_id":"` + runID + `","project":"` + project + `","repo":"` + repo + `","kind":"build","role":"builder","runtime":"opencode-builder","session":"sess-1"` + extra + `}`
	writeFile(t, filepath.Join(repo, ".local", "runs", runID, "manifest.json"), manifest)
}

func writeOutputChildLog(t *testing.T, repo, runID, content string) {
	t.Helper()
	writeFile(t, filepath.Join(repo, ".local", "runs", runID, "child.log"), content)
}

func terminalOutputDeps(root, runID string) OutputDeps {
	state := getRunState(runID, "demo", "success", true)
	return OutputDeps{
		ReposRoot: root,
		Now:       time.Now,
		GetRunStates: func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
			return []db.CurrentExecutionState{state}, nil
		},
	}
}

func TestGetRunOutputValidationAndContainment(t *testing.T) {
	root, _, runID := outputFixture(t)
	for _, q := range []OutputQuery{
		{Project: "", RunID: runID},
		{Project: "demo", RunID: "../secret"},
		{Project: "demo", RunID: "nothex"},
		{Project: strings.Repeat("x", 65), RunID: runID},
	} {
		if _, err := GetRunOutput(context.Background(), q, OutputDeps{ReposRoot: root}); err == nil || err.Error() != "invalid-params" {
			t.Fatalf("query %+v err = %v, want invalid-params", q, err)
		}
	}
	if _, err := GetRunOutput(context.Background(), OutputQuery{Project: "../secret", RunID: runID}, OutputDeps{ReposRoot: root}); err == nil || err.Error() != "unknown-project" {
		t.Fatalf("traversal err = %v, want unknown-project", err)
	}

	padRoot := t.TempDir()
	padRepo := filepath.Join(padRoot, " demo ")
	if err := os.MkdirAll(filepath.Join(padRepo, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeOutputManifest(t, padRepo, runID, " demo ", "")
	writeOutputChildLog(t, padRepo, runID, "hello\n")
	resp, err := GetRunOutput(context.Background(), OutputQuery{Project: " demo ", RunID: runID}, OutputDeps{
		ReposRoot: padRoot,
		GetRunStates: func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
			return []db.CurrentExecutionState{getRunState(runID, " demo ", "success", true)}, nil
		},
	})
	if err != nil {
		t.Fatalf("space-padded project: %v", err)
	}
	if resp.Project != " demo " || resp.OutputState != "present" {
		t.Fatalf("space-padded response: %+v", resp)
	}

	zeroRoot, zeroRepo, zeroRun := outputFixture(t)
	writeOutputManifest(t, zeroRepo, zeroRun, "demo", "")
	writeOutputChildLog(t, zeroRepo, zeroRun, "zero valued deps\n")
	resp, err = GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: zeroRun}, terminalOutputDeps(zeroRoot, zeroRun))
	if err != nil || resp.OutputState != "present" {
		t.Fatalf("zero-valued defaults: %+v err=%v", resp, err)
	}
}

func TestGetRunOutputManifestErrorMapping(t *testing.T) {
	runID := "111111111111"
	cases := []struct {
		name  string
		setup func(t *testing.T, repo string)
		want  string
	}{
		{"missing", func(t *testing.T, repo string) {}, "run-not-found"},
		{"symlink", func(t *testing.T, repo string) {
			target := filepath.Join(repo, ".local", "runs", runID, "real.json")
			writeFile(t, target, `{"run_id":"`+runID+`"}`)
			if err := os.Symlink(target, filepath.Join(repo, ".local", "runs", runID, "manifest.json")); err != nil {
				t.Fatal(err)
			}
		}, "outside-allowlist"},
		{"fifo", func(t *testing.T, repo string) {
			if err := unix.Mkfifo(filepath.Join(repo, ".local", "runs", runID, "manifest.json"), 0o600); err != nil {
				t.Fatal(err)
			}
		}, "invalid-manifest"},
		{"socket", func(t *testing.T, repo string) {
			ln, err := net.Listen("unix", filepath.Join(repo, ".local", "runs", runID, "manifest.json"))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = ln.Close() })
		}, "invalid-manifest"},
		{"oversized", func(t *testing.T, repo string) {
			writeFile(t, filepath.Join(repo, ".local", "runs", runID, "manifest.json"), strings.Repeat("a", 65<<10))
		}, "invalid-manifest"},
		{"invalid-json", func(t *testing.T, repo string) {
			writeFile(t, filepath.Join(repo, ".local", "runs", runID, "manifest.json"), "{not json")
		}, "invalid-manifest"},
		{"identity-mismatch", func(t *testing.T, repo string) {
			writeOutputManifest(t, repo, runID, "other-project", "")
		}, "invalid-manifest"},
		{"repo-mismatch", func(t *testing.T, repo string) {
			other := filepath.Join(filepath.Dir(repo), "other")
			writeFile(t, filepath.Join(repo, ".local", "runs", runID, "manifest.json"),
				`{"run_id":"`+runID+`","project":"demo","repo":"`+other+`","kind":"build","role":"builder"}`)
		}, "invalid-manifest"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := ""
			var repo string
			if tc.name == "socket" {
				root, repo = shortOutputFixture(t)
			} else {
				root, repo, _ = outputFixture(t)
			}
			if err := os.MkdirAll(filepath.Join(repo, ".local", "runs", runID), 0o755); err != nil {
				t.Fatal(err)
			}
			tc.setup(t, repo)
			_, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
			if err == nil || err.Error() != tc.want {
				t.Fatalf("err = %v, want %s", err, tc.want)
			}
		})
	}
	if os.Geteuid() != 0 {
		t.Run("unreadable", func(t *testing.T) {
			root, repo, _ := outputFixture(t)
			writeOutputManifest(t, repo, runID, "demo", "")
			path := filepath.Join(repo, ".local", "runs", runID, "manifest.json")
			if err := os.Chmod(path, 0o000); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = os.Chmod(path, 0o600) })
			_, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
			if err == nil || err.Error() != "output-read-failed" {
				t.Fatalf("err = %v, want output-read-failed", err)
			}
		})
	}
}

func TestGetRunOutputChildLogContainment(t *testing.T) {
	runID := "111111111111"
	symlinkCases := []struct {
		name    string
		prepare func(t *testing.T, repo string)
	}{
		{"local-dir", func(t *testing.T, repo string) {
			target := filepath.Join(filepath.Dir(repo), "outside-local")
			if err := os.MkdirAll(target, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(target, filepath.Join(repo, ".local")); err != nil {
				t.Fatal(err)
			}
		}},
		{"runs-dir", func(t *testing.T, repo string) {
			if err := os.MkdirAll(filepath.Join(repo, ".local"), 0o755); err != nil {
				t.Fatal(err)
			}
			target := filepath.Join(filepath.Dir(repo), "outside-runs")
			if err := os.MkdirAll(target, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(target, filepath.Join(repo, ".local", "runs")); err != nil {
				t.Fatal(err)
			}
		}},
		{"run-dir", func(t *testing.T, repo string) {
			if err := os.MkdirAll(filepath.Join(repo, ".local", "runs"), 0o755); err != nil {
				t.Fatal(err)
			}
			target := filepath.Join(filepath.Dir(repo), "outside-run")
			if err := os.MkdirAll(target, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(target, filepath.Join(repo, ".local", "runs", runID)); err != nil {
				t.Fatal(err)
			}
		}},
		{"child-log", func(t *testing.T, repo string) {
			if err := os.MkdirAll(filepath.Join(repo, ".local", "runs", runID), 0o755); err != nil {
				t.Fatal(err)
			}
			target := filepath.Join(filepath.Dir(repo), "outside.log")
			writeFile(t, target, "outside\n")
			if err := os.Symlink(target, filepath.Join(repo, ".local", "runs", runID, "child.log")); err != nil {
				t.Fatal(err)
			}
		}},
	}
	for _, tc := range symlinkCases {
		t.Run(tc.name, func(t *testing.T) {
			root, repo, _ := outputFixture(t)
			tc.prepare(t, repo)
			writeOutputManifest(t, repo, runID, "demo", "")
			_, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
			if err == nil || err.Error() != "outside-allowlist" {
				t.Fatalf("err = %v, want outside-allowlist", err)
			}
		})
	}
	t.Run("fifo", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		if err := unix.Mkfifo(filepath.Join(repo, ".local", "runs", runID, "child.log"), 0o600); err != nil {
			t.Fatal(err)
		}
		_, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
		if err == nil || err.Error() != "outside-allowlist" {
			t.Fatalf("err = %v, want outside-allowlist", err)
		}
	})
	t.Run("socket", func(t *testing.T) {
		root, repo := shortOutputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		ln, err := net.Listen("unix", filepath.Join(repo, ".local", "runs", runID, "child.log"))
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = ln.Close() }()
		_, err = GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
		if err == nil || err.Error() != "outside-allowlist" {
			t.Fatalf("err = %v, want outside-allowlist", err)
		}
	})
}

func TestGetRunOutputSnapshotBoundary(t *testing.T) {
	runID := "111111111111"
	t.Run("append-after-stat", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "snapshot-line\n")
		outputAfterStatHook = func(got string) {
			f, err := os.OpenFile(got, os.O_APPEND|os.O_WRONLY, 0o600)
			if err != nil {
				t.Errorf("append: %v", err)
				return
			}
			_, _ = f.WriteString("post-stat-line\n")
			_ = f.Close()
			_ = os.Chtimes(got, time.Now().Add(time.Hour), time.Now().Add(time.Hour))
		}
		t.Cleanup(func() { outputAfterStatHook = nil })
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
		outputAfterStatHook = nil
		if err != nil {
			t.Fatal(err)
		}
		if resp.FileBytes != int64(len("snapshot-line\n")) {
			t.Fatalf("fileBytes = %d", resp.FileBytes)
		}
		if resp.OutputState != "present" || len(resp.Events) != 1 || strings.Contains(resp.Events[0].Text, "post-stat-line") {
			t.Fatalf("snapshot not respected: %+v", resp.Events)
		}
		if resp.LastOutputAt == "" {
			t.Fatal("lastOutputAt should come from the snapshot")
		}
	})
	t.Run("truncate-to-zero", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "line\n")
		outputAfterStatHook = func(got string) { _ = os.Truncate(got, 0) }
		t.Cleanup(func() { outputAfterStatHook = nil })
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
		outputAfterStatHook = nil
		if err != nil {
			t.Fatal(err)
		}
		if resp.OutputState != "empty" || resp.Format != "empty" || resp.FileBytes != 0 || resp.ReadBytes != 0 || resp.LastOutputAt != "" || len(resp.Events) != 0 {
			t.Fatalf("truncate-to-zero: %+v", resp)
		}
	})
	t.Run("truncate-mid-file", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "line1\nline2\n")
		outputAfterStatHook = func(got string) { _ = os.Truncate(got, 3) }
		t.Cleanup(func() { outputAfterStatHook = nil })
		_, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
		outputAfterStatHook = nil
		if err == nil || err.Error() != "output-read-failed" {
			t.Fatalf("err = %v, want output-read-failed", err)
		}
	})
	t.Run("non-eof-read-error", func(t *testing.T) {
		faulty := &faultReader{err: errors.New("io failure")}
		if _, err := streamChildLog(faulty, 100, "mtime", true, true, outputCaptureHeadCap); err == nil || err.Error() != "output-read-failed" {
			t.Fatalf("err = %v, want output-read-failed", err)
		}
		syscallErr := &faultReader{err: unix.EIO}
		if _, err := streamChildLog(syscallErr, 100, "mtime", true, true, outputCaptureHeadCap); err == nil || err.Error() != "output-read-failed" {
			t.Fatalf("err = %v, want output-read-failed", err)
		}
	})
}

type faultReader struct {
	err error
}

func (f *faultReader) Read([]byte) (int, error) { return 0, f.err }

func TestGetRunOutputWithholdsIncompleteTrailingRecord(t *testing.T) {
	partial := `{"type":"text","timestamp":1,"part":{"text":"partial-message"}}`
	result, err := streamChildLog(strings.NewReader(partial), int64(len(partial)), "mtime", false, false, outputCaptureHeadCap)
	if err != nil {
		t.Fatal(err)
	}
	if result.FileBytes != int64(len(partial)) || result.ReadBytes != 0 || len(result.Events) != 0 || result.OutputState != "empty" {
		t.Fatalf("incomplete record not withheld: %+v", result)
	}
	complete := partial + "\n"
	result, err = streamChildLog(strings.NewReader(complete), int64(len(complete)), "mtime", false, false, outputCaptureHeadCap)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Events) != 1 || result.Events[0].Text != "partial-message" {
		t.Fatalf("complete record not emitted: %+v", result.Events)
	}

	root, repo, _ := outputFixture(t)
	writeOutputManifest(t, repo, "111111111111", "demo", "")
	writeOutputChildLog(t, repo, "111111111111", partial)
	deps := OutputDeps{
		ReposRoot: root,
		Now:       time.Now,
		Tmux:      func(context.Context) (string, error) { return "", errors.New("no tmux") },
		Proc:      fakeProc{},
		GetRunStates: func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
			return []db.CurrentExecutionState{getRunState("111111111111", "demo", "open", false)}, nil
		},
	}
	resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: "111111111111"}, deps)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Terminal || len(resp.Events) != 0 || resp.ReadBytes != 0 {
		t.Fatalf("non-terminal response must withhold: %+v", resp)
	}
}

func TestGetRunOutputMissingEmptyAndCoverage(t *testing.T) {
	runID := "111111111111"
	t.Run("missing", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
		if err != nil {
			t.Fatal(err)
		}
		if resp.OutputState != "missing" || resp.Format != "empty" {
			t.Fatalf("missing response: %+v", resp)
		}
	})
	t.Run("claude-reviewer-empty", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeFile(t, filepath.Join(repo, ".local", "runs", runID, "manifest.json"),
			`{"run_id":"`+runID+`","project":"demo","repo":"`+repo+`","kind":"spec","role":"reviewer","runtime":"claude"}`)
		writeOutputChildLog(t, repo, runID, "")
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
		if err != nil {
			t.Fatal(err)
		}
		if resp.OutputState != "empty" || resp.CoverageHint != "stderr-only" || resp.LastOutputAt != "" || !resp.NonInteractive {
			t.Fatalf("claude reviewer: %+v", resp)
		}
	})
}

func TestReadChildLogLiveCaptureCap(t *testing.T) {
	_, repo, runID := outputFixture(t)
	writeOutputChildLog(t, repo, runID, "0123456789ABCDEF\n")
	result, err := readChildLogBounded(repo, runID, true, false, 1<<20, 10)
	if err != nil {
		t.Fatal(err)
	}
	if !result.LiveCaptureCapped {
		t.Fatalf("expected liveCaptureCapped: %+v", result)
	}
	result, err = readChildLogBounded(repo, runID, false, true, 1<<20, 10)
	if err != nil {
		t.Fatal(err)
	}
	if result.LiveCaptureCapped {
		t.Fatal("terminal run must not report liveCaptureCapped")
	}
}

func TestGetRunOutputScanCeiling(t *testing.T) {
	runID := "111111111111"
	root, repo, _ := outputFixture(t)
	writeOutputManifest(t, repo, runID, "demo", "")
	writeOutputChildLog(t, repo, runID, strings.Repeat("a", 200))
	deps := terminalOutputDeps(root, runID)
	deps.MaxScanBytes = 100
	if _, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, deps); err == nil || err.Error() != "output-read-failed" {
		t.Fatalf("err = %v, want output-read-failed", err)
	}
	deps.MaxScanBytes = 1 << 20
	resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, deps)
	if err != nil {
		t.Fatalf("under custom cap should pass: %v", err)
	}
	if resp.OutputState != "present" {
		t.Fatalf("state = %s", resp.OutputState)
	}
	if outputMaxScanBytes != 128<<20 || outputCaptureHeadCap != 40<<20 || outputReadMaxBytes != 2<<20 {
		t.Fatal("scan/read/capture constants drifted")
	}
}

func TestStreamChildLogPEMAndOverflow(t *testing.T) {
	content := "preface\n-----BEGIN RSA PRIVATE KEY-----\nSECRETKEYBODY\n-----END RSA PRIVATE KEY-----\nafter\n"
	result, err := streamChildLog(strings.NewReader(content), int64(len(content)), "mtime", false, true, outputCaptureHeadCap)
	if err != nil {
		t.Fatal(err)
	}
	serialized, _ := json.Marshal(result.Events)
	if strings.Contains(string(serialized), "SECRETKEYBODY") {
		t.Fatalf("PEM body leaked: %s", serialized)
	}
	if !strings.Contains(string(serialized), "after") {
		t.Fatalf("post-PEM text lost: %s", serialized)
	}

	body := strings.Repeat("Z", 2<<20+100)
	tail := "-----BEGIN RSA PRIVATE KEY-----\n" + body
	result, err = streamChildLog(strings.NewReader(tail), int64(len(tail)), "mtime", false, true, outputCaptureHeadCap)
	if err != nil {
		t.Fatal(err)
	}
	serialized, _ = json.Marshal(result.Events)
	if strings.Contains(string(serialized), "ZZZZZZZZ") {
		t.Fatal("large PEM tail leaked body bytes")
	}

	overflow := strings.Repeat("y", 2<<20+10) + "\n"
	result, err = streamChildLog(strings.NewReader(overflow), int64(len(overflow)), "mtime", false, true, outputCaptureHeadCap)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Events) != 1 || result.Events[0].ID != "raw-0-0" ||
		result.Events[0].Text != "[REDACTED: single line exceeds 2 MiB display window]" {
		t.Fatalf("overflow-with-newline event = %+v", result.Events)
	}
	noNewline := strings.Repeat("z", 2<<20+10)
	result, err = streamChildLog(strings.NewReader(noNewline), int64(len(noNewline)), "mtime", false, true, outputCaptureHeadCap)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Events) != 1 || result.Events[0].ID != "raw-0-0" {
		t.Fatalf("overflow-without-newline event = %+v", result.Events)
	}

	exact := strings.Repeat("q", 2<<20) + "\nafter-exact\n"
	result, err = streamChildLog(strings.NewReader(exact), int64(len(exact)), "mtime", false, true, outputCaptureHeadCap)
	if err != nil {
		t.Fatal(err)
	}
	serialized, _ = json.Marshal(result.Events)
	if !strings.Contains(string(serialized), "after-exact") {
		t.Fatalf("exact 2 MiB line must not enter overflow mode: %s", serialized)
	}
	over := strings.Repeat("q", 2<<20+1) + "\nafter-over\n"
	result, err = streamChildLog(strings.NewReader(over), int64(len(over)), "mtime", false, true, outputCaptureHeadCap)
	if err != nil {
		t.Fatal(err)
	}
	serialized, _ = json.Marshal(result.Events)
	if strings.Contains(string(serialized), "after-over") {
		t.Fatalf("2 MiB+1 line must enter overflow mode and withhold: %s", serialized)
	}
}

func TestStreamChildLogOversizedLineOmissionMarker(t *testing.T) {
	marker := "[jaxflow: 4096 bytes omitted]"
	content := strings.Repeat("a", 2<<20) + marker + "\n" + "post-line\n"
	result, err := streamChildLog(strings.NewReader(content), int64(len(content)), "mtime", false, true, outputCaptureHeadCap)
	if err != nil {
		t.Fatal(err)
	}
	if !result.JaxflowOmitted {
		t.Fatal("oversized capture cut must set jaxflowOmitted")
	}
	serialized, _ := json.Marshal(result.Events)
	if strings.Contains(string(serialized), "post-line") {
		t.Fatalf("post-overflow line must stay withheld: %s", serialized)
	}
}

func TestGetRunOutputDBAndLiveness(t *testing.T) {
	runID := "111111111111"
	t.Run("observed", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		launcher := filepath.Join(root, "bin", "jaxos")
		writeFile(t, launcher, "#!/bin/sh\n")
		if err := os.Chmod(launcher, 0o755); err != nil {
			t.Fatal(err)
		}
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "live line\n")
		manifestPath := filepath.Join(repo, ".local", "runs", runID, "manifest.json")
		old := time.Now().Add(-5 * time.Minute).UTC().Format("2006-01-02T15:04:05.000Z")
		state := getRunState(runID, "demo", "open", false)
		state.Row.AttemptStartedAt = &old
		state.AttemptStartedAt = &old
		proc := fakeProc{
			stats:    map[int]string{100: fakeStat(100, "777"), 200: fakeStat(200, "888")},
			children: map[int][]int{100: {200}},
			cmdline: map[int][]string{
				100: {"/bin/sh"},
				200: {launcher, "flow", "--run-worker", manifestPath},
			},
			cwd: map[int]string{200: repo},
			exe: map[int]string{200: launcher},
		}
		deps := OutputDeps{
			ReposRoot:    root,
			Now:          time.Now,
			Tmux:         func(context.Context) (string, error) { return "%1 100 sess-1\n", nil },
			Proc:         proc,
			LauncherPath: launcher,
			GetRunStates: func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
				return []db.CurrentExecutionState{state}, nil
			},
		}
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, deps)
		if err != nil {
			t.Fatal(err)
		}
		if !resp.Running || resp.WorkerObservation != "observed" || resp.Terminal {
			t.Fatalf("observed run: %+v", resp)
		}
	})
	t.Run("completion-race-recheck", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "done line\n")
		old := "2020-01-01T00:00:00Z"
		openState := getRunState(runID, "demo", "open", false)
		openState.Row.AttemptStartedAt = &old
		openState.AttemptStartedAt = &old
		terminalState := getRunState(runID, "demo", "success", true)
		calls := 0
		deps := OutputDeps{
			ReposRoot:    root,
			Now:          time.Now,
			Tmux:         func(context.Context) (string, error) { return "", nil },
			Proc:         fakeProc{},
			LauncherPath: writeOutputLauncher(t, root),
			GetRunStates: func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
				calls++
				if calls == 1 {
					return []db.CurrentExecutionState{openState}, nil
				}
				return []db.CurrentExecutionState{terminalState}, nil
			},
		}
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, deps)
		if err != nil {
			t.Fatal(err)
		}
		if !resp.Terminal || resp.Running || resp.Outcome != "success" || resp.WorkerObservation != "" {
			t.Fatalf("completion race not adopted: %+v", resp)
		}
		for _, warning := range resp.Warnings {
			if warning == "worker-not-observed" {
				t.Fatalf("race adoption must not warn: %+v", resp.Warnings)
			}
		}
		if calls != 2 {
			t.Fatalf("recheck calls = %d", calls)
		}
	})
	t.Run("stale-open", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "x\n")
		old := "2020-01-01T00:00:00Z"
		state := getRunState(runID, "demo", "open", false)
		state.Row.AttemptStartedAt = &old
		state.AttemptStartedAt = &old
		deps := OutputDeps{
			ReposRoot:    root,
			Now:          time.Now,
			Tmux:         func(context.Context) (string, error) { return "", nil },
			Proc:         fakeProc{},
			LauncherPath: writeOutputLauncher(t, root),
			GetRunStates: func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
				return []db.CurrentExecutionState{state}, nil
			},
		}
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, deps)
		if err != nil {
			t.Fatal(err)
		}
		if resp.Running || resp.WorkerObservation != "no-worker-observed" {
			t.Fatalf("stale open: %+v", resp)
		}
		found := false
		for _, warning := range resp.Warnings {
			found = found || warning == "worker-not-observed"
		}
		if !found {
			t.Fatalf("missing worker-not-observed: %+v", resp.Warnings)
		}
	})
	t.Run("unknown", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "x\n")
		state := getRunState(runID, "demo", "open", false)
		deps := OutputDeps{
			ReposRoot: root,
			Now:       time.Now,
			Tmux:      func(context.Context) (string, error) { return "", errors.New("tmux boom") },
			Proc:      fakeProc{},
			GetRunStates: func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
				return []db.CurrentExecutionState{state}, nil
			},
		}
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, deps)
		if err != nil {
			t.Fatal(err)
		}
		if resp.Running || resp.WorkerObservation != "unknown" {
			t.Fatalf("unknown observation: %+v", resp)
		}
		found := false
		for _, warning := range resp.Warnings {
			found = found || warning == "worker-status-unconfirmed"
		}
		if !found {
			t.Fatalf("missing worker-status-unconfirmed: %+v", resp.Warnings)
		}
	})
	t.Run("terminal-skips-worker", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "x\n")
		deps := terminalOutputDeps(root, runID)
		deps.Tmux = func(context.Context) (string, error) {
			t.Fatal("InspectWorkers must not run for terminal rows")
			return "", nil
		}
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, deps)
		if err != nil {
			t.Fatal(err)
		}
		if resp.Running || resp.WorkerObservation != "" {
			t.Fatalf("terminal response: %+v", resp)
		}
	})
	t.Run("no-db-row", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "x\n")
		deps := OutputDeps{
			ReposRoot: root,
			Now:       time.Now,
			Tmux: func(context.Context) (string, error) {
				t.Fatal("InspectWorkers must not run without a DB row")
				return "", nil
			},
			GetRunStates: func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
				return []db.CurrentExecutionState{{Destination: "demo", RunID: runID}}, nil
			},
		}
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, deps)
		if err != nil {
			t.Fatal(err)
		}
		if resp.Outcome != "unknown" || resp.Terminal || resp.Running {
			t.Fatalf("no-row response: %+v", resp)
		}
	})
	t.Run("db-error", func(t *testing.T) {
		root, repo, _ := outputFixture(t)
		writeOutputManifest(t, repo, runID, "demo", "")
		writeOutputChildLog(t, repo, runID, "x\n")
		deps := OutputDeps{
			ReposRoot: root,
			Now:       time.Now,
			Tmux: func(context.Context) (string, error) {
				t.Fatal("InspectWorkers must not run on DB error")
				return "", nil
			},
			GetRunStates: func(context.Context, []db.ExecutionSelector) ([]db.CurrentExecutionState, error) {
				return nil, errors.New("db down")
			},
		}
		resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, deps)
		if err != nil {
			t.Fatal(err)
		}
		found := false
		for _, warning := range resp.Warnings {
			found = found || warning == "status-unavailable"
		}
		if !found || resp.Running {
			t.Fatalf("db error response: %+v", resp)
		}
	})
}

func TestFinalizedLogDamagedLineFallsBackToRaw(t *testing.T) {
	runID := "111111111111"
	root, repo, _ := outputFixture(t)
	writeOutputManifest(t, repo, runID, "demo", "")
	raw := `{"type":"text","timestamp":1,"part":{"text":"one"}}` + "\n" +
		`{"type":"tool_use","timestamp":2,"part":{"id":"d","tool":"bash","state":{"status":"completed","input":{"command":"api_key=cutoff` + "[jaxflow: 4096 bytes omitted]" + `","metadata":{"exit":0}}}}` + "\n" +
		`{"type":"text","timestamp":3,"part":{"text":"three"}}` + "\n"
	finalized := coreRedactForTest(raw)
	writeOutputChildLog(t, repo, runID, finalized)
	resp, err := GetRunOutput(context.Background(), OutputQuery{Project: "demo", RunID: runID}, terminalOutputDeps(root, runID))
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Events) < 2 {
		t.Fatalf("surrounding events missing: %+v", resp.Events)
	}
	if resp.Events[0].Kind != "message" || resp.Events[0].Text != "one" {
		t.Fatalf("first event = %+v", resp.Events[0])
	}
	omitted := false
	for _, ev := range resp.Events {
		if ev.Kind == "omitted" || ev.Kind == "raw" {
			omitted = true
		}
		if ev.Kind == "tool" {
			t.Fatalf("damaged NDJSON must not parse as a tool event: %+v", ev)
		}
	}
	if !omitted {
		t.Fatalf("damaged line should fall back to raw/omitted: %+v", resp.Events)
	}
}

func TestEnforceOutputWireCeiling(t *testing.T) {
	resp := RunOutputResponse{}
	for i := 0; i < 60; i++ {
		resp.Events = append(resp.Events, OutputEvent{
			ID:     "evt",
			Kind:   "raw",
			Input:  strings.Repeat("\x00", outputEventFieldMaxBytes),
			Output: strings.Repeat("\x1b", outputEventFieldMaxBytes),
			Text:   strings.Repeat("\x00", outputEventFieldMaxBytes),
		})
	}
	if err := enforceOutputWireCeiling(&resp); err != nil {
		t.Fatal(err)
	}
	encoded, err := json.Marshal(struct {
		OK   bool              `json:"ok"`
		Data RunOutputResponse `json:"data"`
	}{true, resp})
	if err != nil {
		t.Fatal(err)
	}
	if len(encoded) > outputMaxResponseJSONBytes {
		t.Fatalf("wire size = %d", len(encoded))
	}
	if len(resp.Events) == 0 {
		t.Fatal("stage 1 must not drop events")
	}
	trimmed := false
	for _, ev := range resp.Events {
		if ev.DetailOmitted && ev.Input == "" && ev.Output == "" && ev.Text == "" {
			trimmed = true
		}
	}
	if !trimmed {
		t.Fatal("stage 1 should strip detail")
	}

	stage2 := RunOutputResponse{}
	for i := 0; i < 3000; i++ {
		stage2.Events = append(stage2.Events, OutputEvent{ID: strings.Repeat("a", outputEventIDMaxBytes), Kind: "step", Title: strings.Repeat("t", outputEventTitleMaxBytes)})
	}
	if err := enforceOutputWireCeiling(&stage2); err != nil {
		t.Fatal(err)
	}
	if !stage2.EventsTruncated || len(stage2.Events) >= 3000 {
		t.Fatalf("stage 2 did not evict: len=%d truncated=%v", len(stage2.Events), stage2.EventsTruncated)
	}
}

func coreRedactForTest(s string) string {
	// Mirrors capture.finalize() applying core.RedactSecrets over the whole capture.
	return core.RedactSecrets(s)
}
