package main

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unsafe"
)

func TestLgbNodeSize16Bytes(t *testing.T) {
	if sz := unsafe.Sizeof(lgbNode{}); sz != 16 {
		t.Fatalf("lgbNode size = %d, want 16", sz)
	}
}

func TestF64ToMaxLEF32BitExact(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	thrs := []float64{
		0, -0.0, 1e-38, -1e-38, 1e-10, -1e-10, 0.1, 0.3, 1.0, math.Pi, -math.Pi,
		1e10, -1e10, float64(math.MaxFloat32), -float64(math.MaxFloat32),
		float64(math.MaxFloat32) * 2, -float64(math.MaxFloat32) * 2,
		math.Inf(1), math.Inf(-1),
	}
	for i := 0; i < 200; i++ {
		thrs = append(thrs, rng.NormFloat64()*math.Pow(10, rng.Float64()*20-10))
	}
	for _, thr := range thrs {
		tf := f64ToMaxLEF32(thr)
		// 境界近傍およびランダム float32 で 100% 同値性を検証
		cands := []float32{
			0, -1, 1, tf,
			math.Nextafter32(tf, float32(math.Inf(1))),
			math.Nextafter32(tf, float32(math.Inf(-1))),
			math.MaxFloat32, -math.MaxFloat32,
		}
		for _, v := range cands {
			if math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
				continue
			}
			want := float64(v) <= thr
			got := v <= tf
			if want != got {
				t.Fatalf("thr=%.17g tf=%.9g v=%.9g: want=%v got=%v", thr, tf, v, want, got)
			}
		}
	}
}

func TestPredictFastExactAndBench(t *testing.T) {
	modelDir := os.Getenv("JASMINE_TEST_META_MODELS_DIR")
	if modelDir == "" {
		t.Skip("set JASMINE_TEST_META_MODELS_DIR to run predictFast parity test")
	}
	specs := []struct {
		file  string
		names []string
	}{
		{"meta_bigram.txt", bigramFeatNames},
		{"meta_trigram.txt", trigramFeatNames},
		{"meta_cwn2.txt", bigramFeatNames},
		{"meta_cwn3.txt", trigramFeatNames},
		{"meta_pair.txt", pairFeatNames},
		{"meta_char.txt", charFeatNames},
		{"meta_w2v.txt", w2vFeatNames},
	}
	rng := rand.New(rand.NewSource(123))
	for _, sp := range specs {
		p := filepath.Join(modelDir, sp.file)
		if !fileExists(p) {
			t.Skipf("model not present: %s", p)
		}
		m := loadLGBM(p)
		m.remapFeatures(sp.names)
		if !m.canFast {
			t.Fatalf("%s: expected canFast=true", sp.file)
		}
		nf := len(sp.names)
		xs := make([][]float32, 20000)
		for i := range xs {
			x := make([]float32, nf)
			for j := range x {
				switch rng.Intn(5) {
				case 0:
					x[j] = 0
				case 1:
					x[j] = 1
				case 2:
					x[j] = float32(rng.ExpFloat64() * 5)
				case 3:
					x[j] = float32(rng.NormFloat64() * 3)
				default:
					x[j] = float32(rng.Float64() * 15000)
				}
			}
			xs[i] = x
		}
		for i, x := range xs {
			a := m.predict(x)
			b := m.predictFast(x)
			if a != b {
				t.Fatalf("%s row %d: predict=%.17g != predictFast=%.17g", sp.file, i, a, b)
			}
		}
		// マイクロベンチ (meta_trigram のみ速度比を表示)
		if sp.file == "meta_trigram.txt" {
			t0 := time.Now()
			s0 := 0.0
			for rep := 0; rep < 20; rep++ {
				for _, x := range xs {
					s0 += m.predict(x)
				}
			}
			dOld := time.Since(t0)

			t1 := time.Now()
			s1 := 0.0
			for rep := 0; rep < 20; rep++ {
				for _, x := range xs {
					s1 += m.predictFast(x)
				}
			}
			dNew := time.Since(t1)
			if s0 != s1 {
				t.Fatalf("sum mismatch: %g vs %g", s0, s1)
			}
			t.Logf("meta_trigram (trees=%d, 400k evals): old=%v fast=%v speedup=%.2fx",
				len(m.trees), dOld, dNew, float64(dOld)/float64(dNew))
		}
	}
}

func TestFillTrigramParentChildBitExact(t *testing.T) {
	m := &wordPruneMeta{
		V:          4,
		N:          1000,
		tokens:     50000,
		uni:        []int64{10, 0, 500, 3, 1000, 1000},
		df:         []int64{5, 0, 200, 1, 1000, 1000},
		isContent:  []bool{true, false, true, false, false, false},
		runeLen:    []float32{2, 1, 3, 1, 0, 0},
		homophones: []float32{0, 4, 12, 1, 0, 0},
		minCost:    []float32{3000, 5000, 2000, 15000, 15000, 15000},
	}
	m.initPrecomp()

	var f1, f2 [nFeatTrigram]float32
	for _, a := range []int{0, 1, 2, 4} {
		for _, b := range []int{0, 1, 2, 3} {
			for _, cab := range []int64{0, 1, 5, 100} {
				bc, bfc, blc := fillTrigramParent(m, a, b, cab, f2[:])
				for _, w := range []int{0, 1, 2, 3, 5} {
					for _, c := range []int64{1, 5, 20, 200} {
						r1 := fillTrigramFeat(m, a, b, w, c, cab, f1[:])
						r2 := fillTrigramChild(m, w, c, bc, bfc, blc, f2[:])
						if r1 != r2 || f1 != f2 {
							t.Fatalf("mismatch a=%d b=%d w=%d c=%d cab=%d: r=%g/%g f1=%v f2=%v", a, b, w, c, cab, r1, r2, f1, f2)
						}
					}
				}
			}
		}
	}
}
