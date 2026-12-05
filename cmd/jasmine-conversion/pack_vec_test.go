package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"testing"
)

func TestPackV2EF(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, n := range []int{1, 2, 17, 255, 256, 257, 1000, 4096} {
		vals := make([]uint64, n)
		var cur uint64
		for i := 0; i < n; i++ {
			cur += uint64(rng.Intn(50))
			vals[i] = cur
		}
		ef := decodeEF(encodeEF(vals).MarshalBinary())
		if int(ef.N) != n {
			t.Fatalf("N=%d != %d", ef.N, n)
		}
		for i, want := range vals {
			if got := ef.Get(uint64(i)); got != want {
				t.Fatalf("n=%d Get(%d)=%d != %d", n, i, got, want)
			}
			if i+1 < n {
				a, b := ef.GetPair(uint64(i))
				if a != want || b != vals[i+1] {
					t.Fatalf("n=%d GetPair(%d)=(%d,%d) != (%d,%d)", n, i, a, b, want, vals[i+1])
				}
			}
		}
	}
}

func TestPackV2PEFAllModes(t *testing.T) {
	// Block 0: Full 連続 (Mode 0)
	// Block 1: Dense Bitmap (Mode 1, 間隔 1..3)
	// Block 2..5: Sparse Local EF (Mode 2, 大間隔)
	vals := make([]uint64, 0, 700)
	for i := 0; i < 128; i++ {
		vals = append(vals, uint64(100+i))
	}
	cur := uint64(5000)
	for i := 0; i < 128; i++ {
		vals = append(vals, cur)
		cur += uint64(1 + (i % 3))
	}
	rng := rand.New(rand.NewSource(7))
	cur = 100000
	for i := 0; i < 400; i++ {
		vals = append(vals, cur)
		cur += uint64(1 + rng.Intn(50000))
	}
	pef := decodePEF(encodePEF(vals).MarshalBinary())
	for i, want := range vals {
		if got := pef.Get(uint64(i)); got != want {
			t.Fatalf("PEF Get(%d)=%d != %d", i, got, want)
		}
		// 全範囲検索 & 狭い範囲検索
		if pos := pef.Find(0, uint64(len(vals)), want); pos != int64(i) {
			t.Fatalf("PEF Find full (%d)=%d != %d", want, pos, i)
		}
		lo := max(0, i-7)
		hi := min(len(vals), i+9)
		if pos := pef.Find(uint64(lo), uint64(hi), want); pos != int64(i) {
			t.Fatalf("PEF Find narrow [%d,%d) (%d)=%d != %d", lo, hi, want, pos, i)
		}
		// 範囲外テスト
		if i > 0 {
			if pos := pef.Find(uint64(i+1), uint64(len(vals)), want); pos != -1 {
				t.Fatalf("PEF Find out-of-range left returned %d", pos)
			}
		}
		// 不在値 (want - 1, want + 1)
		if i == 0 || vals[i-1] < want-1 {
			if pos := pef.Find(0, uint64(len(vals)), want-1); pos != -1 {
				t.Fatalf("PEF Find absent %d returned %d", want-1, pos)
			}
		}
		if i+1 == len(vals) || vals[i+1] > want+1 {
			if pos := pef.Find(0, uint64(len(vals)), want+1); pos != -1 {
				t.Fatalf("PEF Find absent %d returned %d", want+1, pos)
			}
		}
	}
}

func TestPackV2HuffCount(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	n := 5000
	codes := make([]uint16, n)
	for i := range codes {
		// Zipf 風分布 + 稀少コード (maxLen テスト)
		r := rng.Float64()
		switch {
		case r < 0.5:
			codes[i] = uint16(rng.Intn(8))
		case r < 0.9:
			codes[i] = uint16(rng.Intn(128))
		default:
			codes[i] = uint16(rng.Intn(2048))
		}
	}
	codes[0] = 2047
	codes[63] = 0
	codes[64] = 1024
	codes[n-1] = 511
	hc := decodeHuffCount(encodeHuffCount(codes, 2048).MarshalBinary())
	for i, want := range codes {
		if got := hc.Get(uint64(i)); got != want {
			t.Fatalf("HuffCount Get(%d)=%d != %d", i, got, want)
		}
	}
}

func TestPackV2VocabUniBlockSparse(t *testing.T) {
	words := []string{
		"の", "に", "は", "日本", "日本語", "日本語入力", "変換", "変換候補",
		"漢字", "仮名", "0", "000", "Apple", "banana", "😀絵文字", "テスト語",
		"あ", "あい", "あいう", "あいうえ", "あいうえお", "ん",
	}
	vv := decodeVocabV2(encodeVocabV2(words).MarshalBinary())
	for i, w := range words {
		if got := vv.ID(w); got != i {
			t.Fatalf("VocabV2 ID(%q)=%d != %d", w, got, i)
		}
	}
	for _, abs := range []string{"", "未知", "あいうえおか", "zzz"} {
		if got := vv.ID(abs); got != -1 {
			t.Fatalf("VocabV2 absent %q returned %d", abs, got)
		}
	}

	// UniV2 (2 セグメント)
	uni := make([]uint64, 300)
	vecs := 180
	for i := 0; i < vecs; i++ {
		uni[i] = uint64(100000 / (i/3 + 1))
	}
	for i := vecs; i < len(uni); i++ {
		uni[i] = uint64(500 / ((i-vecs)/5 + 1))
	}
	uv := decodeUniV2(encodeUniV2(uni, vecs).MarshalBinary())
	for i, want := range uni {
		if got := uv.Get(i); got != want {
			t.Fatalf("UniV2 Get(%d)=%d != %d", i, got, want)
		}
	}

	// BlockSparseU64 (全 0 ブロック + 疎ブロック + 密ブロック + 64-bit 値)
	sp := make([]uint64, 260)
	sp[0] = 0
	sp[70] = 1
	sp[71] = 1 << 40
	sp[130] = 123456789
	sp[259] = 42
	bs := decodeBlockSparseU64(encodeBlockSparseU64(sp).MarshalBinary())
	for i, want := range sp {
		if got := bs.Get(i); got != want {
			t.Fatalf("BlockSparseU64 Get(%d)=%d != %d", i, got, want)
		}
	}
}

func TestPackV2VectorsSym(t *testing.T) {
	tmp := t.TempDir()
	sDir := filepath.Join(tmp, "stats")
	out := filepath.Join(tmp, "out")
	check(os.MkdirAll(sDir, 0o755))
	check(os.MkdirAll(out, 0o755))

	dim := 128
	sign := make([]float32, dim)
	for i := range sign {
		if i%3 == 0 {
			sign[i] = -1
		} else {
			sign[i] = 1
		}
	}
	writeRaw(filepath.Join(sDir, "w2v_sym_sign.f32"), sign)

	vIn := &Vectors{
		index: map[string]int{"a": 0, "b": 1},
		dim:   dim,
		mat:   make([]float32, 2*dim),
	}
	for i := 0; i < dim; i++ {
		vIn.mat[i] = float32(i-64) * 0.01
		vIn.mat[dim+i] = float32(64-i) * 0.02
	}
	// seg0: newID 0 -> oldID 1 ("b"), newID 1 -> oldID 0 ("a")
	seg0 := []int{1, 0}
	vecRowOld := []int{0, 1}
	sort.Ints([]int{}) // keep sort import
	packVectorsPackV2(sDir, out, vIn, seg0, vecRowOld, "nf4")
	if fileExists(filepath.Join(out, "vec.row")) {
		t.Fatalf("unexpected vec.row")
	}
	if !fileExists(filepath.Join(out, "vec_in.nf4")) || !fileExists(filepath.Join(out, "vec_sym.sign")) {
		t.Fatalf("missing vec_in.nf4 or vec_sym.sign")
	}
}

func TestSvdp5Nf4PackV2(t *testing.T) {
	for _, dim := range []int{256, 384, 512} {
		sDir := t.TempDir()
		out := t.TempDir()
		nv := 4
		mat := make([]float32, nv*dim)
		sign := make([]float32, dim)
		for j := 0; j < dim; j++ {
			if j%2 == 0 {
				sign[j] = 1.0
			} else {
				sign[j] = -1.0
			}
			scale := float32(1.0) / float32(1.0+0.02*float64(j))
			for r := 0; r < nv; r++ {
				if r == 0 {
					mat[r*dim+j] = 0 // ゼロベクトル行テスト
				} else {
					v := float32(((r*31+j*17)%23)-11) * 0.1 * scale
					mat[r*dim+j] = v
				}
			}
		}
		writeRaw(filepath.Join(sDir, "w2v_sym_sign.f32"), sign)
		vIn := &Vectors{dim: dim, index: map[string]int{"w0": 0, "w1": 1, "w2": 2, "w3": 3}, mat: mat}
		seg0 := []int{3, 1, 2, 0}
		vecRowOld := []int{0, 1, 2, 3}
		packVectorsPackV2(sDir, out, vIn, seg0, vecRowOld, "svdp5_nf4")

		if !fileExists(filepath.Join(out, "vec_in.nf4")) ||
			!fileExists(filepath.Join(out, "vec_in.scale")) ||
			!fileExists(filepath.Join(out, "vec_sym.weight")) ||
			!fileExists(filepath.Join(out, "vec_sym.sign")) {
			t.Fatalf("dim=%d: missing svdp5_nf4 artifacts", dim)
		}
		r := &PackV2Reader{V: nv, Vecs: nv, Dim: dim, W2VMode: "svdp5_nf4", W2VWhich: "sym"}
		r.loadVec(out, nil)
		if len(r.SymWeight) != dim || len(r.VecNF4) != nv*(dim/2) || len(r.VecScale) != nv {
			t.Fatalf("dim=%d: unexpected loaded sizes", dim)
		}
		// 復元値が (nf4Levels[code] * amax) * weight[j] と 0-ULP 一致すること
		for nid := 0; nid < nv; nid++ {
			inRaw := r.DecodeVecRaw(nid, false)
			outRaw := r.DecodeVecRaw(nid, true)
			amax := r.VecScale[nid]
			half := dim / 2
			for i := 0; i < half; i++ {
				b := r.VecNF4[nid*half+i]
				w0 := (nf4Levels[b&0xF] * amax) * r.SymWeight[2*i]
				w1 := (nf4Levels[(b>>4)&0xF] * amax) * r.SymWeight[2*i+1]
				if math.Float32bits(inRaw[2*i]) != math.Float32bits(w0) ||
					math.Float32bits(inRaw[2*i+1]) != math.Float32bits(w1) {
					t.Fatalf("dim=%d nid=%d i=%d inRaw mismatch", dim, nid, i)
				}
				if math.Float32bits(outRaw[2*i]) != math.Float32bits(w0*sign[2*i]) ||
					math.Float32bits(outRaw[2*i+1]) != math.Float32bits(w1*sign[2*i+1]) {
					t.Fatalf("dim=%d nid=%d i=%d outRaw mismatch", dim, nid, i)
				}
			}
		}
	}
}

func TestSvdp5Nf4EndToEndPackV2(t *testing.T) {
	exportBase := os.Getenv("KKCGO_EXPORT_SVDP5_DIR")
	words := []string{"の", "日本", "変換", "漢字", "仮名", "テスト", "東京", "大阪", "京都", "札幌"}
	V := len(words)
	nv := 7
	uni := make([]int64, V)
	df := make([]int64, V)
	for i := 0; i < V; i++ {
		uni[i] = int64(1000 - i*70)
		df[i] = int64(500 - i*30)
	}
	for _, dim := range []int{256, 384, 512} {
		var base string
		if exportBase != "" {
			base = filepath.Join(exportBase, fmt.Sprintf("svdp5_%dd", dim))
			check(os.MkdirAll(base, 0o755))
		} else {
			var err error
			base, err = os.MkdirTemp("", fmt.Sprintf("svdp5_e2e_%dd_*", dim))
			check(err)
			defer func(p string) {
				runtime.GC()
				_ = os.RemoveAll(p)
			}(base)
		}
		inDir := filepath.Join(base, "tables")
		sDir := filepath.Join(base, "stats")
		outDir := filepath.Join(base, "packed")
		vecJson := filepath.Join(base, fmt.Sprintf("go_test_vectors_svdp5_%dd.json", dim))
		check(os.MkdirAll(inDir, 0o755))
		check(os.MkdirAll(sDir, 0o755))

		var uLines []string
		for i, w := range words {
			uLines = append(uLines, fmt.Sprintf("%s\t%d", w, uni[i]))
		}
		check(os.WriteFile(filepath.Join(sDir, "unigram.tsv"), []byte(strings.Join(uLines, "\n")+"\n"), 0o644))
		check(os.WriteFile(filepath.Join(inDir, "summary.txt"), []byte("sentences=10000\n"), 0o644))
		writeNpy(filepath.Join(inDir, "uni.npy"), "<i8", uni)
		writeNpy(filepath.Join(inDir, "df.npy"), "<i8", df)

		sign := make([]float32, dim)
		for j := 0; j < dim; j++ {
			if j%3 == 0 {
				sign[j] = -1.0
			} else {
				sign[j] = 1.0
			}
		}
		writeRaw(filepath.Join(sDir, "w2v_sym_sign.f32"), sign)

		var vLines []string
		for r := 0; r < nv; r++ {
			vals := make([]string, dim)
			for j := 0; j < dim; j++ {
				sc := 1.0 / (1.0 + 0.015*float64(j))
				if r == nv-1 {
					// 極小スケール行の境界テスト (非ゼロ)
					v := float64(((j*19)%15)-7) * 1e-4 * sc
					vals[j] = fmt.Sprintf("%.7f", v)
				} else {
					v := float64(((r*37+j*13)%29)-14) * 0.12 * sc
					vals[j] = fmt.Sprintf("%.6f", v)
				}
			}
			vLines = append(vLines, words[r]+"\t"+strings.Join(vals, " "))
		}
		check(os.WriteFile(filepath.Join(sDir, "vectors.tsv"), []byte(strings.Join(vLines, "\n")+"\n"), 0o644))

		cmdPack([]string{
			"-tables", inDir,
			"-stats", sDir,
			"-out", outDir,
			"-count-mode", "log8",
			"-w2v-mode", "svdp5_nf4",
			"-w2v-which", "sym",
			"-verify=true",
			"-dump-test-vectors", vecJson,
		})
		if !fileExists(vecJson) {
			t.Fatalf("dim=%d: missing test vectors json %s", dim, vecJson)
		}
	}
}
