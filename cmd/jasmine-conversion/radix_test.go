package main

import (
	"math/rand/v2"
	"slices"
	"testing"
)

func TestRadixSort(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, n := range []int{0, 1, 2, 7, 1000, 100000} {
		for _, mask := range []uint64{0xff, 0xffffffffff, ^uint64(0)} {
			k := make([]uint64, n)
			v := make([]uint32, n)
			for i := range k {
				k[i] = r.Uint64() & mask
				v[i] = uint32(k[i] * 7)
			}
			want := slices.Clone(k)
			slices.Sort(want)
			radixSort(k, v)
			if !slices.Equal(k, want) {
				t.Fatalf("keys not sorted n=%d mask=%x", n, mask)
			}
			for i := range k {
				if v[i] != uint32(k[i]*7) {
					t.Fatalf("vals not moved with keys n=%d", n)
				}
			}
		}
	}
}
