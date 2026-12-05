package main

import (
	"math"
	"testing"
)

func TestEvalBenchMetrics(t *testing.T) {
	if d := levenshteinRunes("漢字変換", "漢字変換"); d != 0 {
		t.Fatalf("expected 0, got %d", d)
	}
	if d := levenshteinRunes("骨董品300点", "骨董品３００点"); d != 3 {
		t.Fatalf("expected 3 (no normalization), got %d", d)
	}
	if calcAcc1([]string{"骨董品３００点"}, "骨董品300点") {
		t.Fatalf("expected false without normalization")
	}
	if !calcAcc1([]string{"骨董品３００点", "骨董品300点"}, "骨董品300点") {
		t.Fatalf("expected true when matching one of references")
	}
	cer := calcMinCER([]string{"あいうえお", "あいうえか"}, "あいうえお")
	if cer != 0 {
		t.Fatalf("expected MinCER=0, got %v", cer)
	}
	cer2 := calcMinCER([]string{"あいうえお", "かきくけこ"}, "あいうえか")
	if math.Abs(cer2-0.2) > 1e-9 {
		t.Fatalf("expected MinCER=0.2, got %v", cer2)
	}
}
