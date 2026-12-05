package main

import (
	"bytes"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func TestPEFStreamMatchesInMemory(t *testing.T) {
	rng := rand.New(rand.NewSource(12345))
	cases := [][]uint64{
		{},
		{42},
		{10, 11, 12, 13, 14}, // Full 連続ブロック
	}
	// 128 境界 + 3 モード混在 (Full / Dense / Local EF)
	var mix []uint64
	cur := uint64(5)
	for blk := 0; blk < 40; blk++ {
		for j := 0; j < 128; j++ {
			switch blk % 3 {
			case 0:
				cur += 1
			case 1:
				cur += uint64(1 + rng.Intn(4))
			case 2:
				cur += uint64(1 + rng.Intn(100000))
			}
			mix = append(mix, cur)
		}
	}
	mix = append(mix, cur+7, cur+8, cur+500) // 端数ブロック
	cases = append(cases, mix)

	dir := t.TempDir()
	for ci, vals := range cases {
		want := encodePEF(vals).MarshalBinary()
		sw := newPEFStreamWriter(filepath.Join(dir, "tmp.pef"))
		for _, v := range vals {
			sw.Add(v)
		}
		outP := filepath.Join(dir, "out.pef")
		sw.Finish(outP)
		got, err := os.ReadFile(outP)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(want, got) {
			t.Fatalf("case %d (n=%d): PEFStreamWriter mismatch want=%dB got=%dB", ci, len(vals), len(want), len(got))
		}
	}
}

func TestHuffStreamMatchesInMemory(t *testing.T) {
	rng := rand.New(rand.NewSource(67890))
	dir := t.TempDir()
	for _, alpha := range []int{256, 2048, 4096} {
		for _, n := range []int{0, 1, 63, 64, 65, 5000} {
			codes := make([]uint16, n)
			freqs := make([]uint64, alpha)
			for i := 0; i < n; i++ {
				// 偏り分布
				r := rng.Float64()
				var s int
				if r < 0.5 {
					s = rng.Intn(min(16, alpha))
				} else if r < 0.9 {
					s = rng.Intn(min(128, alpha))
				} else {
					s = rng.Intn(alpha)
				}
				codes[i] = uint16(s)
				freqs[s]++
			}
			want := encodeHuffCount(codes, alpha).MarshalBinary()
			hw := newHuffStreamWriter(filepath.Join(dir, "tmp.huff"), freqs, alpha)
			for _, c := range codes {
				hw.Add(c)
			}
			outP := filepath.Join(dir, "out.huff")
			hw.Finish(outP)
			got, err := os.ReadFile(outP)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(want, got) {
				t.Fatalf("alpha=%d n=%d: HuffStreamWriter mismatch want=%dB got=%dB", alpha, n, len(want), len(got))
			}
		}
	}
}

func TestPackWordTreeStreamMatchesInMemory(t *testing.T) {
	// 旧 packWordTreeV2 は Windows で mmap ハンドルを保持したままになるため、t.TempDir ではなく専用一時フォルダを使う
	dir, err := os.MkdirTemp("", "kkcgo_stream_test_*")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.RemoveAll(dir) }()
	V := 200
	N := int64(1_000_000)
	rng := rand.New(rand.NewSource(99))
	oldToNew := make([]int, V+2)
	perm := rng.Perm(V)
	for i := 0; i < V; i++ {
		oldToNew[i] = perm[i]
	}
	oldToNew[V] = V
	oldToNew[V+1] = V + 1

	biSet := map[uint64]int64{}
	for i := 0; i < 600; i++ {
		a := uint64(rng.Intn(V + 2))
		b := uint64(rng.Intn(V + 2))
		biSet[a<<shift|b] = int64(1 + rng.Intn(50000))
	}
	triSet := map[uint64]int64{}
	for i := 0; i < 1500; i++ {
		a := uint64(rng.Intn(V + 2))
		b := uint64(rng.Intn(V + 2))
		c := uint64(rng.Intn(V + 2))
		triSet[a<<(2*shift)|b<<shift|c] = int64(1 + rng.Intn(10000))
	}

	writeTestNpy := func(p, descr string, data []byte, n int) {
		var buf bytes.Buffer
		buf.Write(npyBytes(descr, []int{n}, data))
		if err := os.WriteFile(p, buf.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeMapNpy := func(kp, cp string, m map[uint64]int64) {
		ks := make([]uint64, 0, len(m))
		for k := range m {
			ks = append(ks, k)
		}
		cs := make([]int64, len(ks))
		for i, k := range ks {
			cs[i] = m[k]
		}
		writeTestNpy(kp, "<u8", toBytes(ks), len(ks))
		writeTestNpy(cp, "<i8", toBytes(cs), len(cs))
	}
	biKP, biCP := filepath.Join(dir, "bi_k.npy"), filepath.Join(dir, "bi_c.npy")
	triKP, triCP := filepath.Join(dir, "tri_k.npy"), filepath.Join(dir, "tri_c.npy")
	writeMapNpy(biKP, biCP, biSet)
	writeMapNpy(triKP, triCP, triSet)

	outA := filepath.Join(dir, "mem")
	outB := filepath.Join(dir, "stream")
	tmpB := filepath.Join(dir, "tmp")
	check(os.MkdirAll(outA, 0o755))
	check(os.MkdirAll(outB, 0o755))

	n2A, n3A, mx2A, mx3A, phA := packWordTreeV2(biKP, biCP, triKP, triCP, outA, "w", V, N, "log8", oldToNew)
	n2B, n3B, mx2B, mx3B, phB := packWordTreeV2Stream(biKP, biCP, triKP, triCP, outB, tmpB, "w", V, N, "log8", oldToNew)

	if n2A != n2B || n3A != n3B || mx2A != mx2B || mx3A != mx3B || len(phA) != len(phB) {
		t.Fatalf("meta mismatch: (%d,%d,%d,%d,%d) != (%d,%d,%d,%d,%d)",
			n2A, n3A, mx2A, mx3A, len(phA), n2B, n3B, mx2B, mx3B, len(phB))
	}
	for _, fn := range []string{"w1.off.ef", "w2.id.pef", "w2.cnt", "w2.child.ef", "w3.base.ef", "w3.id.pef", "w3.cnt"} {
		a, err := os.ReadFile(filepath.Join(outA, fn))
		if err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(filepath.Join(outB, fn))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(a, b) {
			t.Fatalf("file %s differs: mem=%dB stream=%dB", fn, len(a), len(b))
		}
	}
}
