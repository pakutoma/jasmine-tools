package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestPublishReplayKeepsFirstResult(t *testing.T) {
	dir := t.TempDir()
	dest := filepath.Join(dir, "output.jsonl")
	first := filepath.Join(dir, "first.partial")
	second := filepath.Join(dir, "second.partial")
	if err := os.WriteFile(first, []byte("first"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(second, []byte("second"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := publishReplay(first, dest); err != nil {
		t.Fatal(err)
	}
	if err := publishReplay(second, dest); !errors.Is(err, os.ErrExist) {
		t.Fatalf("publish over completed output: got %v, want existing file error", err)
	}
	data, err := os.ReadFile(dest)
	if err != nil || string(data) != "first" {
		t.Fatalf("original output: got %q, %v", data, err)
	}
}

func TestCommitmentSpansCompoundAndParticle(t *testing.T) {
	words := []rawLatticeWord{
		{surf: "東京", lid: 1, kind: kindDictionary},
		{surf: "駅", lid: 2, kind: kindDictionary},
		{surf: "に", lid: 3, kind: kindDictionary},
		{surf: "。", lid: 4, kind: kindDictionary},
	}
	spans := commitmentSpans(words, map[int]bool{1: true, 2: true})
	if len(spans) != 2 || spans[0].s != 0 || spans[0].e != 1 || spans[1].s != 2 || spans[1].e != 2 {
		t.Fatalf("unexpected spans: %+v", spans)
	}
}

func TestContextFreeNameProbeKeepsPureSurnamesSeparate(t *testing.T) {
	words := []rawLatticeWord{
		{surf: "田中", lid: 1, kind: kindDictionary},
		{surf: "駅", lid: 2, kind: kindDictionary},
	}
	names := map[int]string{1: "surname"}
	for _, test := range []struct {
		span sampleRegionSpec
		want string
	}{
		{sampleRegionSpec{s: 0, e: 0, variant: "word"}, "surname"},
		{sampleRegionSpec{s: 0, e: 1, variant: "word"}, "proper"},
		{sampleRegionSpec{s: 1, e: 1, variant: "word"}, ""},
		{sampleRegionSpec{s: 0, e: 0, variant: "natural"}, ""},
	} {
		if got := nameProbe(words, test.span, names); got != test.want {
			t.Fatalf("probe(%+v) = %q, want %q", test.span, got, test.want)
		}
	}
}
