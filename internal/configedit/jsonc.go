// Package configedit implements the native, lossless JSONC/TOML editors and
// the protected lock/atomic-publication sequence used by the agent settings and
// inventory surfaces. It has no net/http or database/sql dependency.
package configedit

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

const (
	// SourceCap is the maximum accepted native config source size (1 MiB).
	SourceCap = 1024 * 1024
	// MaxEdits mirrors the helper's edit-count ceiling.
	MaxEdits = 64
)

// RefusalError carries one of the stable wire refusal codes shared by the
// settings and inventory helpers.
type RefusalError struct{ Code string }

func (e *RefusalError) Error() string { return e.Code }

// Refuse builds a coded refusal error.
func Refuse(code string) error { return &RefusalError{Code: code} }

// CodeOf extracts a stable refusal code from err.
func CodeOf(err error) (string, bool) {
	var refusal *RefusalError
	if errors.As(err, &refusal) {
		return refusal.Code, true
	}
	return "", false
}

// Object is an insertion-ordered JSON object used where key order is
// semantically meaningful (OpenCode permission maps).
type Object []ObjectEntry

// ObjectEntry is one ordered object member.
type ObjectEntry struct {
	Key   string
	Value any
}

// JSONEdit is one surgical modification: set Path to Value, or remove Path.
type JSONEdit struct {
	Path   []string
	Value  any
	Remove bool
}

type jsonKind int

const (
	kindObject jsonKind = iota
	kindArray
	kindString
	kindNumber
	kindLiteral
)

type jsonMemberNode struct {
	key        string
	keyStart   int
	keyEnd     int
	value      *jsonNode
	memberEnd  int
	commaAfter int // offset of the member's trailing comma, or -1
}

type jsonNode struct {
	kind    jsonKind
	start   int
	end     int
	members []jsonMemberNode
	elems   []*jsonNode
	str     string
	num     float64
	isInt   bool
	literal string
}

type jsonParser struct {
	src   string
	i     int
	jsonc bool
}

func (p *jsonParser) fail() error { return Refuse("native-config-malformed") }

func (p *jsonParser) skip() error {
	for p.i < len(p.src) {
		switch p.src[p.i] {
		case ' ', '\t', '\n', '\r':
			p.i++
		case '/':
			if !p.jsonc {
				return p.fail()
			}
			if p.i+1 >= len(p.src) {
				return p.fail()
			}
			switch p.src[p.i+1] {
			case '/':
				p.i += 2
				for p.i < len(p.src) && p.src[p.i] != '\n' {
					p.i++
				}
			case '*':
				end := strings.Index(p.src[p.i+2:], "*/")
				if end < 0 {
					return p.fail()
				}
				p.i += 2 + end + 2
			default:
				return p.fail()
			}
		default:
			return nil
		}
	}
	return nil
}

func (p *jsonParser) parseString() (string, int, error) {
	start := p.i
	if p.i >= len(p.src) || p.src[p.i] != '"' {
		return "", 0, p.fail()
	}
	p.i++
	for p.i < len(p.src) {
		c := p.src[p.i]
		if c == '\\' {
			p.i += 2
			continue
		}
		if c == '"' {
			p.i++
			var out string
			if err := json.Unmarshal([]byte(p.src[start:p.i]), &out); err != nil {
				return "", 0, p.fail()
			}
			return out, p.i, nil
		}
		if c < 0x20 {
			return "", 0, p.fail()
		}
		p.i++
	}
	return "", 0, p.fail()
}

func (p *jsonParser) parseNumber() (*jsonNode, error) {
	start := p.i
	if p.i < len(p.src) && p.src[p.i] == '-' {
		p.i++
	}
	numStartDigits := p.i
	if p.i >= len(p.src) {
		return nil, p.fail()
	}
	if p.src[p.i] == '0' {
		p.i++
	} else if p.src[p.i] >= '1' && p.src[p.i] <= '9' {
		for p.i < len(p.src) && p.src[p.i] >= '0' && p.src[p.i] <= '9' {
			p.i++
		}
	} else {
		return nil, p.fail()
	}
	if p.i == numStartDigits {
		return nil, p.fail()
	}
	isInt := true
	if p.i < len(p.src) && p.src[p.i] == '.' {
		isInt = false
		p.i++
		digits := p.i
		for p.i < len(p.src) && p.src[p.i] >= '0' && p.src[p.i] <= '9' {
			p.i++
		}
		if p.i == digits {
			return nil, p.fail()
		}
	}
	if p.i < len(p.src) && (p.src[p.i] == 'e' || p.src[p.i] == 'E') {
		isInt = false
		p.i++
		if p.i < len(p.src) && (p.src[p.i] == '+' || p.src[p.i] == '-') {
			p.i++
		}
		digits := p.i
		for p.i < len(p.src) && p.src[p.i] >= '0' && p.src[p.i] <= '9' {
			p.i++
		}
		if p.i == digits {
			return nil, p.fail()
		}
	}
	f, err := strconv.ParseFloat(p.src[start:p.i], 64)
	if err != nil || math.IsInf(f, 0) || math.IsNaN(f) {
		return nil, p.fail()
	}
	return &jsonNode{kind: kindNumber, start: start, end: p.i, num: f, isInt: isInt}, nil
}

func (p *jsonParser) parseValue(depth int) (*jsonNode, error) {
	if depth > 64 {
		return nil, p.fail()
	}
	if err := p.skip(); err != nil {
		return nil, err
	}
	if p.i >= len(p.src) {
		return nil, p.fail()
	}
	switch p.src[p.i] {
	case '{':
		return p.parseObject(depth + 1)
	case '[':
		return p.parseArray(depth + 1)
	case '"':
		start := p.i
		value, end, err := p.parseString()
		if err != nil {
			return nil, err
		}
		return &jsonNode{kind: kindString, start: start, end: end, str: value}, nil
	case 't':
		return p.parseLiteral("true")
	case 'f':
		return p.parseLiteral("false")
	case 'n':
		return p.parseLiteral("null")
	default:
		if p.src[p.i] == '-' || (p.src[p.i] >= '0' && p.src[p.i] <= '9') {
			return p.parseNumber()
		}
		return nil, p.fail()
	}
}

func (p *jsonParser) parseLiteral(lit string) (*jsonNode, error) {
	start := p.i
	if !strings.HasPrefix(p.src[p.i:], lit) {
		return nil, p.fail()
	}
	p.i += len(lit)
	return &jsonNode{kind: kindLiteral, start: start, end: p.i, literal: lit}, nil
}

func (p *jsonParser) parseObject(depth int) (*jsonNode, error) {
	node := &jsonNode{kind: kindObject, start: p.i}
	p.i++
	seen := map[string]struct{}{}
	if err := p.skip(); err != nil {
		return nil, err
	}
	if p.i < len(p.src) && p.src[p.i] == '}' {
		p.i++
		node.end = p.i
		return node, nil
	}
	for {
		if err := p.skip(); err != nil {
			return nil, err
		}
		keyStart := p.i
		key, keyEnd, err := p.parseString()
		if err != nil {
			return nil, err
		}
		if _, dup := seen[key]; dup {
			return nil, p.fail()
		}
		seen[key] = struct{}{}
		if err := p.skip(); err != nil {
			return nil, err
		}
		if p.i >= len(p.src) || p.src[p.i] != ':' {
			return nil, p.fail()
		}
		p.i++
		value, err := p.parseValue(depth)
		if err != nil {
			return nil, err
		}
		node.members = append(node.members, jsonMemberNode{
			key: key, keyStart: keyStart, keyEnd: keyEnd, value: value, memberEnd: value.end, commaAfter: -1,
		})
		if err := p.skip(); err != nil {
			return nil, err
		}
		if p.i >= len(p.src) {
			return nil, p.fail()
		}
		if p.src[p.i] == '}' {
			p.i++
			node.end = p.i
			return node, nil
		}
		if p.src[p.i] != ',' {
			return nil, p.fail()
		}
		node.members[len(node.members)-1].commaAfter = p.i
		p.i++
		if err := p.skip(); err != nil {
			return nil, err
		}
		if p.i < len(p.src) && p.src[p.i] == '}' {
			if !p.jsonc {
				return nil, p.fail()
			}
			p.i++
			node.end = p.i
			return node, nil
		}
	}
}

func (p *jsonParser) parseArray(depth int) (*jsonNode, error) {
	node := &jsonNode{kind: kindArray, start: p.i}
	p.i++
	if err := p.skip(); err != nil {
		return nil, err
	}
	if p.i < len(p.src) && p.src[p.i] == ']' {
		p.i++
		node.end = p.i
		return node, nil
	}
	for {
		value, err := p.parseValue(depth)
		if err != nil {
			return nil, err
		}
		node.elems = append(node.elems, value)
		if err := p.skip(); err != nil {
			return nil, err
		}
		if p.i >= len(p.src) {
			return nil, p.fail()
		}
		if p.src[p.i] == ']' {
			p.i++
			node.end = p.i
			return node, nil
		}
		if p.src[p.i] != ',' {
			return nil, p.fail()
		}
		p.i++
		if err := p.skip(); err != nil {
			return nil, err
		}
		if p.i < len(p.src) && p.src[p.i] == ']' {
			if !p.jsonc {
				return nil, p.fail()
			}
			p.i++
			node.end = p.i
			return node, nil
		}
	}
}

func parseSource(source string, jsonc bool) (*jsonNode, error) {
	if len(source) > SourceCap {
		return nil, Refuse("agent-settings-too-large")
	}
	if !utf8.ValidString(source) {
		return nil, Refuse("native-config-malformed")
	}
	p := &jsonParser{src: source, jsonc: jsonc}
	root, err := p.parseValue(0)
	if err != nil {
		return nil, err
	}
	if err := p.skip(); err != nil {
		return nil, err
	}
	if p.i != len(source) || root.kind != kindObject {
		return nil, Refuse("native-config-malformed")
	}
	return root, nil
}

func nodeValue(node *jsonNode) any {
	switch node.kind {
	case kindObject:
		out := make(map[string]any, len(node.members))
		for _, member := range node.members {
			out[member.key] = nodeValue(member.value)
		}
		return out
	case kindArray:
		out := make([]any, 0, len(node.elems))
		for _, elem := range node.elems {
			out = append(out, nodeValue(elem))
		}
		return out
	case kindString:
		return node.str
	case kindNumber:
		if node.isInt && math.Abs(node.num) <= 1<<53 && node.num == math.Trunc(node.num) {
			return int64(node.num)
		}
		return node.num
	case kindLiteral:
		switch node.literal {
		case "true":
			return true
		case "false":
			return false
		}
		return nil
	}
	return nil
}

// ParseJSONObject parses a strict JSON (jsonc=false) or JSONC (jsonc=true)
// document whose root must be an object. Duplicate keys are rejected at any
// depth.
func ParseJSONObject(source string, jsonc bool) (map[string]any, error) {
	root, err := parseSource(source, jsonc)
	if err != nil {
		return nil, err
	}
	return nodeValue(root).(map[string]any), nil
}

// MarshalValue serializes a JSON value compactly, preserving Object member
// order and escaping HTML-sensitive characters like the Python helper does.
func MarshalValue(value any) []byte {
	var buf bytes.Buffer
	writeValue(&buf, value)
	return buf.Bytes()
}

func writeValue(buf *bytes.Buffer, value any) {
	switch v := value.(type) {
	case nil:
		buf.WriteString("null")
	case bool:
		if v {
			buf.WriteString("true")
		} else {
			buf.WriteString("false")
		}
	case string:
		writeJSONString(buf, v)
	case int:
		buf.WriteString(strconv.Itoa(v))
	case int32:
		buf.WriteString(strconv.FormatInt(int64(v), 10))
	case int64:
		buf.WriteString(strconv.FormatInt(v, 10))
	case uint64:
		buf.WriteString(strconv.FormatUint(v, 10))
	case float64:
		if math.IsNaN(v) || math.IsInf(v, 0) {
			buf.WriteString("null")
			return
		}
		buf.WriteString(strconv.FormatFloat(v, 'g', -1, 64))
	case json.Number:
		buf.WriteString(string(v))
	case Object:
		buf.WriteByte('{')
		for i, entry := range v {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeJSONString(buf, entry.Key)
			buf.WriteByte(':')
			writeValue(buf, entry.Value)
		}
		buf.WriteByte('}')
	case []ObjectEntry:
		writeValue(buf, Object(v))
	case map[string]any:
		keys := make([]string, 0, len(v))
		for key := range v {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		buf.WriteByte('{')
		for i, key := range keys {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeJSONString(buf, key)
			buf.WriteByte(':')
			writeValue(buf, v[key])
		}
		buf.WriteByte('}')
	case []any:
		buf.WriteByte('[')
		for i, item := range v {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeValue(buf, item)
		}
		buf.WriteByte(']')
	case []string:
		buf.WriteByte('[')
		for i, item := range v {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeJSONString(buf, item)
		}
		buf.WriteByte(']')
	default:
		// Fall back to encoding/json for typed values (numbers from raw
		// decode, nested typed structs), disabling HTML escaping.
		var scratch bytes.Buffer
		enc := json.NewEncoder(&scratch)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(v); err != nil {
			buf.WriteString("null")
			return
		}
		buf.Write(bytes.TrimRight(scratch.Bytes(), "\n"))
	}
}

func writeJSONString(buf *bytes.Buffer, value string) {
	var scratch bytes.Buffer
	enc := json.NewEncoder(&scratch)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(value)
	buf.Write(bytes.TrimRight(scratch.Bytes(), "\n"))
}

func eolOf(source string) string {
	if strings.Contains(source, "\r\n") {
		return "\r\n"
	}
	return "\n"
}

func closingIndent(source string, node *jsonNode) string {
	brace := node.end - 1
	lineStart := strings.LastIndexByte(source[:brace], '\n') + 1
	prefix := source[lineStart:brace]
	for _, r := range prefix {
		if r != ' ' && r != '\t' {
			return ""
		}
	}
	return prefix
}

func findMember(node *jsonNode, key string) int {
	for i := range node.members {
		if node.members[i].key == key {
			return i
		}
	}
	return -1
}

func nestedValue(path []string, value any) any {
	out := value
	for i := len(path) - 1; i >= 0; i-- {
		out = Object{{Key: path[i], Value: out}}
	}
	return out
}

func setAt(source string, node *jsonNode, path []string, value any) (string, error) {
	if len(path) == 0 {
		return "", Refuse("native-config-malformed")
	}
	if node.kind != kindObject {
		return "", Refuse("native-config-malformed")
	}
	idx := findMember(node, path[0])
	if len(path) == 1 {
		payload := string(MarshalValue(value))
		if idx >= 0 {
			member := node.members[idx]
			return source[:member.value.start] + payload + source[member.value.end:], nil
		}
		eol := eolOf(source)
		indent := closingIndent(source, node) + "  "
		text := eol + indent + quoteKey(path[0]) + ": " + payload
		if len(node.members) > 0 {
			last := node.members[len(node.members)-1]
			insertAt := last.memberEnd
			return source[:insertAt] + "," + text + source[insertAt:], nil
		}
		insertAt := node.end - 1
		return source[:insertAt] + text + eol + closingIndent(source, node) + source[insertAt:], nil
	}
	if idx >= 0 {
		member := node.members[idx]
		if member.value.kind == kindObject {
			return setAt(source, member.value, path[1:], value)
		}
		payload := string(MarshalValue(nestedValue(path[1:], value)))
		return source[:member.value.start] + payload + source[member.value.end:], nil
	}
	eol := eolOf(source)
	indent := closingIndent(source, node) + "  "
	payload := string(MarshalValue(nestedValue(path[1:], value)))
	text := eol + indent + quoteKey(path[0]) + ": " + payload
	if len(node.members) > 0 {
		last := node.members[len(node.members)-1]
		insertAt := last.memberEnd
		return source[:insertAt] + "," + text + source[insertAt:], nil
	}
	insertAt := node.end - 1
	return source[:insertAt] + text + eol + closingIndent(source, node) + source[insertAt:], nil
}

func quoteKey(key string) string {
	var scratch bytes.Buffer
	writeJSONString(&scratch, key)
	return scratch.String()
}

func skipHorizontal(source string, i int) int {
	for i < len(source) && (source[i] == ' ' || source[i] == '\t') {
		i++
	}
	return i
}

func removeAt(source string, node *jsonNode, path []string) (string, error) {
	if node.kind != kindObject {
		return "", Refuse("native-config-malformed")
	}
	idx := findMember(node, path[0])
	if idx < 0 {
		return source, nil
	}
	member := node.members[idx]
	if len(path) > 1 {
		if member.value.kind != kindObject {
			return source, nil
		}
		return removeAt(source, member.value, path[1:])
	}
	start := member.keyStart
	end := member.memberEnd
	if idx < len(node.members)-1 {
		// Middle/first member: delete the member together with its trailing
		// comma. The comma span already includes any intervening comment.
		if member.commaAfter >= 0 {
			end = skipHorizontal(source, member.commaAfter+1)
		} else {
			end = skipHorizontal(source, end)
			if end < len(source) && source[end] == ',' {
				end = skipHorizontal(source, end+1)
			}
		}
		for start > 0 && (source[start-1] == ' ' || source[start-1] == '\t') {
			start--
		}
		return source[:start] + source[end:], nil
	}
	// Last member: delete the preceding comma instead, so the object never
	// ends up with a dangling or missing separator.
	if idx > 0 && node.members[idx-1].commaAfter >= 0 {
		start = node.members[idx-1].commaAfter
	}
	for start > 0 && (source[start-1] == ' ' || source[start-1] == '\t') {
		start--
	}
	if member.commaAfter >= 0 {
		end = skipHorizontal(source, member.commaAfter+1)
	}
	return source[:start] + source[end:], nil
}

// ApplyJSONEdits applies up to MaxEdits surgical edits, re-validating the
// document after every edit, and preserves surrounding comments, key order,
// indentation and EOL.
func ApplyJSONEdits(source string, edits []JSONEdit, jsonc bool) (string, map[string]any, error) {
	if len(edits) > MaxEdits {
		return "", nil, Refuse("native-config-malformed")
	}
	if _, err := parseSource(source, jsonc); err != nil {
		return "", nil, err
	}
	text := source
	for _, edit := range edits {
		root, err := parseSource(text, jsonc)
		if err != nil {
			return "", nil, err
		}
		for _, part := range edit.Path {
			if part == "" {
				return "", nil, Refuse("native-config-malformed")
			}
		}
		if edit.Remove {
			text, err = removeAt(text, root, edit.Path)
		} else {
			text, err = setAt(text, root, edit.Path, edit.Value)
		}
		if err != nil {
			return "", nil, err
		}
		if _, err := parseSource(text, jsonc); err != nil {
			return "", nil, err
		}
	}
	root, err := parseSource(text, jsonc)
	if err != nil {
		return "", nil, err
	}
	return text, nodeValue(root).(map[string]any), nil
}

// FormatError is a debugging helper for tests.
func FormatError(err error) string {
	if err == nil {
		return ""
	}
	var refusal *RefusalError
	if errors.As(err, &refusal) {
		return refusal.Code
	}
	return err.Error()
}

func nodeValueOrdered(node *jsonNode) any {
	switch node.kind {
	case kindObject:
		out := make(Object, 0, len(node.members))
		for _, member := range node.members {
			out = append(out, ObjectEntry{Key: member.key, Value: nodeValueOrdered(member.value)})
		}
		return out
	case kindArray:
		out := make([]any, 0, len(node.elems))
		for _, elem := range node.elems {
			out = append(out, nodeValueOrdered(elem))
		}
		return out
	default:
		return nodeValue(node)
	}
}

// ParseJSONObjectOrdered parses like ParseJSONObject but preserves object
// member order recursively (Object entries).
func ParseJSONObjectOrdered(source string, jsonc bool) (Object, error) {
	root, err := parseSource(source, jsonc)
	if err != nil {
		return nil, err
	}
	return nodeValueOrdered(root).(Object), nil
}

// OrderedToMap converts an ordered tree into ordinary maps.
func OrderedToMap(value any) any {
	switch v := value.(type) {
	case Object:
		out := make(map[string]any, len(v))
		for _, entry := range v {
			out[entry.Key] = OrderedToMap(entry.Value)
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i := range v {
			out[i] = OrderedToMap(v[i])
		}
		return out
	default:
		return v
	}
}

// ObjectGet returns one ordered object member.
func ObjectGet(obj Object, key string) (any, bool) {
	for _, entry := range obj {
		if entry.Key == key {
			return entry.Value, true
		}
	}
	return nil, false
}

// SHA256Hex returns the lowercase hex SHA-256 digest of data.
func SHA256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
