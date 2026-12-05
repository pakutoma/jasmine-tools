package main

// pack_v2_eval.go: Pack v2 実パックを直接 Stats バックエンドとして読み込み、
// bench / evalset で配布実パックそのままの評価および Android/Kotlin 厳密パリティ照合を行う。

import (
	"fmt"
	"math"
	"time"
)

// DecodeVecRaw: Pack v2 の語 ID (0 <= id < r.Vecs) から非正規化語ベクトルを復元する。
// isOut=true のときは vec_sym.sign を要素積して出力側ベクトルを返す。
func (r *PackV2Reader) DecodeVecRaw(id int, isOut bool) []float32 {
	if !r.HasVec || id < 0 || id >= r.Vecs {
		return nil
	}
	var raw []float32
	switch r.W2VMode {
	case "nf4":
		raw = make([]float32, r.Dim)
		amax := r.VecScale[id]
		half := r.Dim / 2
		base := id * half
		for i := 0; i < half; i++ {
			b := r.VecNF4[base+i]
			raw[2*i] = nf4Levels[b&0xF] * amax
			raw[2*i+1] = nf4Levels[(b>>4)&0xF] * amax
		}
	case "svdp5_nf4":
		raw = make([]float32, r.Dim)
		amax := r.VecScale[id]
		half := r.Dim / 2
		base := id * half
		for i := 0; i < half; i++ {
			b := r.VecNF4[base+i]
			raw[2*i] = (nf4Levels[b&0xF] * amax) * r.SymWeight[2*i]
			raw[2*i+1] = (nf4Levels[(b>>4)&0xF] * amax) * r.SymWeight[2*i+1]
		}
	case "int8":
		raw = make([]float32, r.Dim)
		sc := r.VecScale[id] / 127.0
		base := id * r.Dim
		for i := 0; i < r.Dim; i++ {
			raw[i] = float32(r.VecI8[base+i]) * sc
		}
	default:
		return nil
	}
	if isOut {
		for i := 0; i < r.Dim; i++ {
			raw[i] *= r.SymSign[i]
		}
	}
	return raw
}

// loadStatsFromPackV2: Pack v2 実パックディレクトリから Stats を直接構築する。
func loadStatsFromPackV2(packedDir string) *Stats {
	return loadStatsFromPackV2WithConn(packedDir, loadMatrix())
}

// loadStatsFromPackV2WithConn: 指定の連接行列を使って Pack v2 実パックから Stats を構築する。
func loadStatsFromPackV2WithConn(packedDir string, conn *matrix) *Stats {
	t0 := time.Now()
	r := openPackV2(packedDir)
	st := &Stats{
		V:      r.V,
		BOS:    r.BOS,
		EOS:    r.EOS,
		N:      r.N,
		uni:    make([]int64, r.V),
		df:     make([]int64, r.V),
		own:    map[string][]string{},
		conn:   conn,
		packV2: r,
	}
	var uniTotalInt int64
	for i := 0; i < r.V; i++ {
		u := r.UniAt(i)
		st.uni[i] = u
		st.df[i] = r.DfAt(i)
		uniTotalInt += u
	}
	st.uniTotal = float64(uniTotalInt)
	st.unkCost = -math.Log(0.1 / st.uniTotal)

	if r.HasWng || r.HasChr {
		st.ng = &NGrams{
			st:         st,
			charTotal:  r.CharTotal,
			tokens:     uniTotalInt + r.N,
			ownSurface: map[string]string{},
			wordN:      envInt("KKC_WORD_N", 3),
			charN:      envInt("KKC_CHAR_N", 4),
			wordMaxN:   envInt("KKC_WORD_MAX_N", 3),
		}
	}
	if r.HasCwn {
		st.cwng = &CWordNGrams{
			sentences: r.N,
			total:     r.CwordTotal,
			ownWords:  map[string][]string{},
			ownCache:  map[string]*CWordOwn{},
			packV2:    r,
		}
		st.cwSeg = &cwordSegModel{
			unkCost: st.unkCost,
			st:      st,
		}
	}
	if r.HasVec {
		st.vec = &Vectors{
			dim:     r.Dim,
			packV2:  r,
			packOut: false,
		}
		st.vecOut = &Vectors{
			dim:     r.Dim,
			packV2:  r,
			packOut: true,
		}
	}
	fmt.Printf("[pack-v2:eval] loaded %s (V=%d vecs=%d dim=%d w2v=%s count=%s wng=%v cwn=%v chr=%v) in %.1fs\n",
		packedDir, r.V, r.Vecs, r.Dim, r.W2VMode, r.CountMode, r.HasWng, r.HasCwn, r.HasChr, time.Since(t0).Seconds())
	return st
}
