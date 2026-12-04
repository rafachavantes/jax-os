package core

import (
	"reflect"
	"testing"
)

func TestParseIndexedReplySingleMultiText(t *testing.T) {
	shapes := []QuestionShape{
		{OptionCount: 2},
		{OptionCount: 3, MultiSelect: true},
		{OptionCount: 2},
	}
	answers, err := ParseIndexedReply("3: ship without deploy\n1: 2\n2: 3,1", shapes)
	if err != nil {
		t.Fatal(err)
	}
	want := []QuestionAnswer{
		{QuestionNumber: 1, Kind: "options", Values: []int{2}},
		{QuestionNumber: 2, Kind: "options", Values: []int{1, 3}},
		{QuestionNumber: 3, Kind: "text", Value: "ship without deploy"},
	}
	if !reflect.DeepEqual(answers, want) {
		t.Fatalf("answers = %#v", answers)
	}
}

func TestParseIndexedReplyErrors(t *testing.T) {
	shapes := []QuestionShape{{OptionCount: 2}, {OptionCount: 2}}
	bad := map[string]string{
		"reply incomplete": "1: 1",
		"reply malformed":  "1: 1\n1: 2",
		"out of range":     "1: 3\n2: 1",
		"missing number":   "1: 1\n2: 2\n3: 1",
		"empty value":      "1: 1\n2: ",
		"duplicate option": "1: 1,1\n2: 1",
	}
	for name, reply := range bad {
		if _, err := ParseIndexedReply(reply, shapes); err == nil {
			t.Fatalf("%s (%q) unexpectedly parsed", name, reply)
		}
	}
	if _, err := ParseIndexedReply("1: 1\n2: 2", []QuestionShape{{OptionCount: 2}, {OptionCount: 2, MultiSelect: true}}); err != nil {
		t.Fatalf("multi-select with one value must parse: %v", err)
	}
}

func TestParseIndexedReplySingleSelectRejectsMultiple(t *testing.T) {
	_, err := ParseIndexedReply("1: 1,2", []QuestionShape{{OptionCount: 2}})
	if err == nil || err.Error() != "reply malformed" {
		t.Fatalf("err = %v", err)
	}
}

func TestParseIndexedReplyRejectsIntegerOverflow(t *testing.T) {
	_, err := ParseIndexedReply("1: 18446744073709551617", []QuestionShape{{OptionCount: 2}})
	if err == nil || err.Error() != "reply malformed" {
		t.Fatalf("overflow err = %v, want reply malformed", err)
	}
	_, err = ParseIndexedReply("1: 0", []QuestionShape{{OptionCount: 2}})
	if err == nil || err.Error() != "reply malformed" {
		t.Fatalf("zero err = %v, want reply malformed", err)
	}
}
