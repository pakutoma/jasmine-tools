package main

import (
	"math"
	"testing"
)

func TestLogQSpecs(t *testing.T) {
	maxC := int64(6_648_299_992)
	cases := []struct {
		mode      string
		exactMax  int64
		maxCode   int
		maxRelErr float64
	}{
		{"log8", 15, 255, 0.07},
		{"log11", 31, 2047, 0.006},
		{"log16", 255, 65535, 0.0005},
	}
	for _, tc := range cases {
		s := makeSpecByMode(tc.mode, maxC)
		if s.roundTrip(0) != 0 {
			t.Fatalf("%s: roundTrip(0) != 0", tc.mode)
		}
		for c := int64(1); c <= tc.exactMax; c++ {
			if got := s.roundTrip(c); got != c {
				t.Fatalf("%s: exact range c=%d got %d", tc.mode, c, got)
			}
		}
		// Monotonicity + relative error check on log-spaced test points
		prev := int64(0)
		for p := 0.0; p <= math.Log(float64(maxC)); p += 0.05 {
			c := int64(math.Round(math.Exp(p)))
			if c < 1 {
				c = 1
			}
			rt := s.roundTrip(c)
			if rt < prev {
				t.Fatalf("%s: non-monotonic c=%d rt=%d < prev=%d", tc.mode, c, rt, prev)
			}
			prev = rt
			if c > tc.exactMax {
				diff := math.Abs(float64(rt - c))
				if diff/float64(c) > tc.maxRelErr+1.0/float64(c) {
					t.Fatalf("%s: rel err too large at c=%d: rt=%d rel=%.6f > %.6f", tc.mode, c, rt, diff/float64(c), tc.maxRelErr+1.0/float64(c))
				}
			}
		}
		if rt := s.roundTrip(maxC); rt != maxC {
			t.Fatalf("%s: maxC=%d rt=%d", tc.mode, maxC, rt)
		}
	}
}

func TestProb8Reconstruct(t *testing.T) {
	// Exact boundary checks
	if got := prob8Reconstruct(0, 1000, 1000); got != 0 {
		t.Fatalf("prob8(0)=%v", got)
	}
	if got := prob8Reconstruct(1000, 1000, 1000); got != 1000 {
		t.Fatalf("prob8(1000/1000)=%v", got)
	}
	// Check relative error on log(P) across P in [1e-7, 1.0]
	parent := 100_000_000.0
	for _, p := range []float64{1e-7, 1e-5, 1e-3, 1e-2, 0.1, 0.5, 0.99} {
		child := math.Round(parent * p)
		hat := prob8Reconstruct(child, parent, parent)
		lpTrue := math.Log(child / parent)
		lpHat := math.Log(hat / parent)
		if math.Abs(lpHat-lpTrue) > 0.06 {
			t.Fatalf("prob8 p=%g: lpTrue=%.4f lpHat=%.4f", p, lpTrue, lpHat)
		}
	}
	// Double-rounding elimination check: even when hatParent has 3% error, hatChild / hatParent matches P_hat!
	hatParent := parent * 1.03
	child := math.Round(parent * 0.01)
	hatChild := prob8Reconstruct(child, parent, hatParent)
	lpTrue := math.Log(child / parent)
	lpRatio := math.Log(hatChild / hatParent)
	if math.Abs(lpRatio-lpTrue) > 0.05 {
		t.Fatalf("prob8 ratio drift: lpTrue=%.4f lpRatio=%.4f", lpTrue, lpRatio)
	}
}

func TestMaxQuantizedCountExcludes1Grams(t *testing.T) {
	keys := []uint64{10, 20, 30}
	cnts := []int64{10_380_517_182, 50_000_000, 12_000}
	unq := map[uint64]bool{10: true}
	if got := maxQuantizedCount(keys, cnts, nil, unq); got != 50_000_000 {
		t.Fatalf("expected 50_000_000, got %d", got)
	}
}
