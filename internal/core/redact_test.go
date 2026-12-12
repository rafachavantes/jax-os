package core

import "testing"

func TestRedactSecrets(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "PEM block first",
			in:   "-----BEGIN RSA PRIVATE KEY-----\ntoken=abc\n-----END RSA PRIVATE KEY-----",
			want: "[REDACTED]",
		},
		{
			name: "secret assignments",
			in:   "api_key=supersecret",
			want: "api_key=[REDACTED]",
		},
		{
			name: "token assignment",
			in:   "my_token: xyz123",
			want: "my_token:[REDACTED]",
		},
		{
			name: "password assignment",
			in:   "password=p@ss",
			want: "password=[REDACTED]",
		},
		{
			name: "unicode whitespace around delimiter",
			in:   "token\u00a0=\u00a0canary-value",
			want: "token=[REDACTED]",
		},
		{
			name: "bearer token",
			in:   "Authorization: Bearer eyJabc",
			want: "Authorization: Bearer [REDACTED]",
		},
		{
			name: "bearer with unicode whitespace",
			in:   "Authorization:\u00a0Bearer\u00a0secret123",
			want: "Authorization:\u00a0Bearer\u00a0[REDACTED]",
		},
		{
			name: "cookie session pair",
			in:   "Cookie: session=abc123; sid=def456",
			want: "Cookie: session=[REDACTED]; sid=[REDACTED]",
		},
		{
			name: "google api key",
			in:   "AIza" + "SyD-1234567890123456789012345678901",
			want: "[REDACTED]",
		},
		{
			name: "sk key",
			in:   "sk-12345678901234567890",
			want: "[REDACTED]",
		},
		{
			name: "jwt",
			in:   "eyJ0123456789.eyJ0123456789.sig0123456789",
			want: "[REDACTED]",
		},
		{
			name: "credential url",
			in:   "https://user:pass@example.com/path",
			want: "[REDACTED@]example.com/path",
		},
		{
			name: "provider tokens",
			in:   "ghp_1234567890abcd github_pat_1234567890 xoxb-1234567890 AKIAIOSFODNN7EXAMPLE npm_1234567890",
			want: "[REDACTED] [REDACTED] [REDACTED] [REDACTED] [REDACTED]",
		},
		{
			name: "unicode adjacency ghp",
			in:   "éghp_1234567890abcd",
			want: "é[REDACTED]",
		},
		{
			name: "unicode adjacency akia",
			in:   "çAKIAIOSFODNN7EXAMPLE",
			want: "ç[REDACTED]",
		},
		{
			name: "generic key 8 utf16 units",
			in:   "stripe_key=12345678",
			want: "stripe_key=[REDACTED]",
		},
		{
			name: "generic credential emoji counts two units",
			in:   "service_credential=abcd😀😀",
			want: "service_credential=[REDACTED]",
		},
		{
			name: "generic key shorter than 8 untouched",
			in:   "foo_key=short",
			want: "foo_key=short",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := RedactSecrets(tc.in); got != tc.want {
				t.Fatalf("RedactSecrets(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func TestHasRecognizedSecret(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want bool
	}{
		{"bare keyword", "return token", false},
		{"call reference", "token = read_token()", false},
		{"typed annotation", "password: str", false},
		{"complete private key", "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----", true},
		{"raw provider key", "sk-" + "abcdefghijklmnopqrst", true},
		{"jwt", "eyJ0123456789.eyJ0123456789.sig0123456789", true},
		{"authenticated url", "https://user:pass@example.com/path", true},
		{"provider token", "ghp_" + "abcdefghijklmnopqrst", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := HasRecognizedSecret(tc.in); got != tc.want {
				t.Fatalf("HasRecognizedSecret(%s) = %v, want %v", tc.name, got, tc.want)
			}
		})
	}
}

func TestJSWhitespaceHelpers(t *testing.T) {
	if !IsJSWhitespace('\ufeff') || !IsJSWhitespace('\u00a0') || !IsJSWhitespace('\u2007') {
		t.Fatal("expected JS whitespace runes")
	}
	if IsJSWhitespace('\u0085') || IsJSWhitespace('a') {
		t.Fatal("unexpected JS whitespace rune")
	}
	if got := TrimJSWhitespace("\u00a0\uFEFF hi \u3000"); got != "hi" {
		t.Fatalf("trim = %q", got)
	}
	if got := UTF16Len("a😀"); got != 3 {
		t.Fatalf("utf16 len = %d", got)
	}
}
