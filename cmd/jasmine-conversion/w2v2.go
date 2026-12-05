package main

// w2v2.go: 2-vector Word2Vec (vectors.tsv = W_in, vectors_out.tsv = W_out) 追加 +81 列。
// - w2v_out   (27 列): cos(v_out(c), v_out(w))
// - w2v_io    (27 列): cos(v_in(c),  v_out(w))
// - w2v_iodot (27 列): v_in(c) · v_out(w)  (getRaw / meanRaw32 / decayRaw32、重み和除算で文脈長不変)
// vectors_out.tsv が存在しないコーパスでは st.vecOut == nil となり、従来 301 列と完全ビット一致を維持する。

import (
	"math"
	"slices"
	"sort"
)

var w2v2Cols = []string{
	// w2v_out (27)
	"vec_w2vo.cos_mean", "vec_w2vo.cos_max", "vec_w2vo.rcos_mean", "vec_w2vo.rcos_max", "vec_w2vo.cos_prev", "vec_w2vo.cos_next",
	"vec_w2vo.d_cos_mean", "vec_w2vo.d_cos_max", "vec_w2vo.d_rcos_mean", "vec_w2vo.d_rcos_max", "vec_w2vo.d_cos_prev", "vec_w2vo.d_cos_next",
	"ralt.coso_max", "ralt.d_coso_max", "ralt.coso_gain_z",
	"lr.coso_max", "lr.d_coso_max", "lr.coso_top2_sum", "lr.d_coso_top2_sum", "lr.coso_pos_sum", "lr.d_coso_pos_sum",
	"lr.coso_mean", "lr.d_coso_mean", "lr.coso_decay_mean", "lr.d_coso_decay_mean", "lr.coso_near", "lr.d_coso_near",

	// w2v_io (27)
	"vec_w2vio.cos_mean", "vec_w2vio.cos_max", "vec_w2vio.rcos_mean", "vec_w2vio.rcos_max", "vec_w2vio.cos_prev", "vec_w2vio.cos_next",
	"vec_w2vio.d_cos_mean", "vec_w2vio.d_cos_max", "vec_w2vio.d_rcos_mean", "vec_w2vio.d_rcos_max", "vec_w2vio.d_cos_prev", "vec_w2vio.d_cos_next",
	"ralt.cosio_max", "ralt.d_cosio_max", "ralt.cosio_gain_z",
	"lr.cosio_max", "lr.d_cosio_max", "lr.cosio_top2_sum", "lr.d_cosio_top2_sum", "lr.cosio_pos_sum", "lr.d_cosio_pos_sum",
	"lr.cosio_mean", "lr.d_cosio_mean", "lr.cosio_decay_mean", "lr.d_cosio_decay_mean", "lr.cosio_near", "lr.d_cosio_near",

	// w2v_iodot (27)
	"vec_w2vid.dot_mean", "vec_w2vid.dot_max", "vec_w2vid.rdot_mean", "vec_w2vid.rdot_max", "vec_w2vid.dot_prev", "vec_w2vid.dot_next",
	"vec_w2vid.d_dot_mean", "vec_w2vid.d_dot_max", "vec_w2vid.d_rdot_mean", "vec_w2vid.d_rdot_max", "vec_w2vid.d_dot_prev", "vec_w2vid.d_dot_next",
	"ralt.dotio_max", "ralt.d_dotio_max", "ralt.dotio_gain_z",
	"lr.dotio_max", "lr.d_dotio_max", "lr.dotio_top2_sum", "lr.d_dotio_top2_sum", "lr.dotio_pos_sum", "lr.d_dotio_pos_sum",
	"lr.dotio_mean", "lr.d_dotio_mean", "lr.dotio_decay_mean", "lr.d_dotio_decay_mean", "lr.dotio_near", "lr.d_dotio_near",
}

func w2v2FeaturesPlan(
	f *fctx, cands []Cand, d0 int,
	ctxAll, nearLeft []string, rctx [][]string, cvInUnit [][]float32,
	col func() []float64, skip func(int), plan *featPlan,
) {
	st := f.st
	if st.vec == nil || st.vecOut == nil {
		return
	}
	needOut, needIO, needID := true, true, true
	if plan != nil {
		needOut, needIO, needID = plan.needW2VOut, plan.needW2VIO, plan.needW2VID
		if !needOut && !needIO && !needID {
			skip(len(w2v2Cols))
			return
		}
	}
	K := len(cands)

	// 1) lrctx (extraAblFeatures と同じ左右統合プール: top2_sum / pos_sum / max 用)
	lctx := slices.Clone(f.ctx)
	for _, w := range f.prefixCtx {
		if !slices.Contains(lctx, w) {
			lctx = append(lctx, w)
		}
	}
	if len(lctx) > maxContext {
		lctx = lctx[len(lctx)-maxContext:]
	}
	var rctxD0 []string
	for _, w := range cands[d0].rest {
		if isContent(w) && !slices.Contains(rctxD0, w) {
			rctxD0 = append(rctxD0, w)
			if len(rctxD0) == maxContext {
				break
			}
		}
	}
	lrctx := slices.Clone(lctx)
	for _, w := range rctxD0 {
		if !slices.Contains(lrctx, w) {
			lrctx = append(lrctx, w)
		}
	}

	// 2) lrWords + lrW (mitFeatures と同じ距離減衰プール: mean / decay_mean 用)
	leftAll := append(slices.Clone(f.ctx), f.prefixCtx...)
	distMap := map[string]int{}
	var lrWords []string
	lCnt := 0
	for i := len(leftAll) - 1; i >= 0; i-- {
		w := leftAll[i]
		if _, ok := distMap[w]; ok {
			continue
		}
		lCnt++
		distMap[w] = lCnt
		lrWords = append(lrWords, w)
		if lCnt == maxContext {
			break
		}
	}
	seenR := map[string]bool{}
	rCnt := 0
	for _, w := range cands[d0].rest {
		if !isContent(w) || seenR[w] {
			continue
		}
		seenR[w] = true
		rCnt++
		if oldD, ok := distMap[w]; ok {
			if rCnt < oldD {
				distMap[w] = rCnt
			}
			continue
		}
		distMap[w] = rCnt
		lrWords = append(lrWords, w)
		if rCnt == maxContext {
			break
		}
	}
	lrW := make([]float32, len(lrWords))
	for x, w := range lrWords {
		lrW[x] = float32(1.0 / math.Sqrt(float64(distMap[w])))
	}

	// 候補ベクトルを事前取得
	var cvOutUnit, cvInRaw [][]float32
	if needOut {
		cvOutUnit = make([][]float32, K)
		for k, c := range cands {
			cvOutUnit[k] = st.vecOut.get(c.surf)
		}
	}
	if needID {
		cvInRaw = make([][]float32, K)
		for k, c := range cands {
			cvInRaw[k] = st.vec.getRaw(c.surf)
		}
	}

	// 3 ブロック (各 27 列 = 計 81 列)
	if needOut {
		emitW2V2Block(cands, d0, ctxAll, nearLeft, rctx, lrctx, lrWords, lrW, cvOutUnit, st.vecOut, false, col)
	} else {
		skip(27)
	}
	if needIO {
		emitW2V2Block(cands, d0, ctxAll, nearLeft, rctx, lrctx, lrWords, lrW, cvInUnit, st.vecOut, false, col)
	} else {
		skip(27)
	}
	if needID {
		emitW2V2Block(cands, d0, ctxAll, nearLeft, rctx, lrctx, lrWords, lrW, cvInRaw, st.vecOut, true, col)
	} else {
		skip(27)
	}
}

func emitW2V2Block(
	cands []Cand, d0 int,
	ctxAll, nearLeft []string, rctx [][]string,
	lrctx, lrWords []string, lrW []float32,
	candVecs [][]float32, ctxV *Vectors, useRaw bool,
	col func() []float64,
) {
	K := len(cands)
	dim := ctxV.dim

	getCtx := func(w string) []float32 {
		if useRaw {
			return ctxV.getRaw(w)
		}
		return ctxV.get(w)
	}
	aggMean := func(rows [][]float32) []float32 {
		if useRaw {
			return meanRaw32(rows, dim)
		}
		return meanUnit32(rows, dim)
	}
	aggDecay := func(rows [][]float32, ws []float32) []float32 {
		if len(rows) == 0 {
			return nil
		}
		if useRaw {
			return decayRaw32(rows, ws, dim)
		}
		m := make([]float32, dim)
		for idx, r := range rows {
			wt := ws[idx]
			for i, x := range r {
				m[i] += wt * x
			}
		}
		d := max(float32(math.Sqrt(float64(sumSq32(m)))), float32(1e-8))
		for i := range m {
			m[i] /= d
		}
		return m
	}

	emit := func(vals []float64) {
		copy(col(), vals)
	}
	emitPair := func(vals []float64) {
		emit(vals)
		diff := make([]float64, K)
		for k := 0; k < K; k++ {
			diff[k] = vals[k] - vals[d0]
		}
		emit(diff)
	}

	// ---- (A) vec_* 12 列 ----
	var xv [][]float32
	for _, w := range ctxAll {
		if r := getCtx(w); r != nil {
			xv = append(xv, r)
		}
	}
	mLeft := aggMean(xv)

	var pv [][]float32
	for _, w := range nearLeft {
		if r := getCtx(w); r != nil {
			pv = append(pv, r)
		}
	}
	pm := aggMean(pv)

	cmean, cmax, rmean, rmax, cprev, cnext := col(), col(), col(), col(), col(), col()
	for k, c := range cands {
		cmean[k], cmax[k], rmean[k], rmax[k], cprev[k], cnext[k] = math.NaN(), math.NaN(), math.NaN(), math.NaN(), math.NaN(), math.NaN()
		cv := candVecs[k]
		if cv != nil && mLeft != nil {
			cmean[k] = float64(dot32(cv, mLeft))
			best := float32(math.Inf(-1))
			for _, x := range xv {
				best = max(best, dot32(cv, x))
			}
			cmax[k] = float64(best)
		}
		var rv [][]float32
		for _, w := range rctx[k] {
			if r := getCtx(w); r != nil {
				rv = append(rv, r)
			}
		}
		if rm := aggMean(rv); cv != nil && rm != nil {
			rmean[k] = float64(dot32(cv, rm))
			best := float32(math.Inf(-1))
			for _, x := range rv {
				best = max(best, dot32(cv, x))
			}
			rmax[k] = float64(best)
		}
		if len(nearLeft) > 0 && pm != nil && cv != nil {
			cprev[k] = float64(dot32(cv, pm))
		}
		var nv [][]float32
		hasNext := false
		for _, w := range []string{c.next1, c.next2} {
			if w != "" {
				hasNext = true
				if r := getCtx(w); r != nil {
					nv = append(nv, r)
				}
			}
		}
		if hasNext && len(nv) > 0 && cv != nil {
			cnext[k] = float64(dot32(cv, aggMean(nv)))
		}
	}
	dcmean, dcmax, drmean, drmax, dcprev, dcnext := col(), col(), col(), col(), col(), col()
	for k := range cands {
		dcmean[k], dcmax[k] = cmean[k]-cmean[d0], cmax[k]-cmax[d0]
		drmean[k], drmax[k] = rmean[k]-rmean[d0], rmax[k]-rmax[d0]
		dcprev[k], dcnext[k] = cprev[k]-cprev[d0], cnext[k]-cnext[d0]
	}

	// ---- (B) ralt.* 3 列 (max, d_max, gain_z) ----
	raltMax := make([]float64, K)
	raltGainZ := make([]float64, K)
	for k, c := range cands {
		cv := candVecs[k]
		if cv == nil {
			raltMax[k] = math.NaN()
			raltGainZ[k] = math.NaN()
			continue
		}
		if len(c.alts) == 0 {
			raltMax[k] = math.NaN()
			raltGainZ[k] = 0.0
			continue
		}
		scores := make([]float64, len(c.alts))
		for idx, a := range c.alts {
			var av [][]float32
			for _, w := range a {
				if w != "" {
					if r := getCtx(w); r != nil {
						av = append(av, r)
					}
				}
			}
			if len(av) > 0 {
				scores[idx] = float64(dot32(cv, aggMean(av)))
			} else {
				scores[idx] = math.NaN()
			}
		}
		mx := nanMax(scores)
		raltMax[k] = mx
		if len(c.alts) <= 1 || math.IsNaN(mx) {
			raltGainZ[k] = 0.0
		} else if !math.IsNaN(scores[0]) {
			raltGainZ[k] = mx - scores[0]
		} else {
			raltGainZ[k] = max(0.0, mx)
		}
	}
	emitPair(raltMax)
	emit(raltGainZ)

	// ---- (C) lr.* 12 列 (max, top2_sum, pos_sum, mean, decay_mean, near + 各 d_*) ----
	M := len(lrctx)
	lrPoolV := make([][]float32, M)
	nVec := 0
	for x, w := range lrctx {
		lrPoolV[x] = getCtx(w)
		if lrPoolV[x] != nil {
			nVec++
		}
	}
	lrMax, lrTop2, lrPosSum := make([]float64, K), make([]float64, K), make([]float64, K)
	for k := 0; k < K; k++ {
		cv := candVecs[k]
		if nVec == 0 || cv == nil {
			lrMax[k], lrTop2[k], lrPosSum[k] = math.NaN(), math.NaN(), math.NaN()
			continue
		}
		var valid, pos []float64
		for x := 0; x < M; x++ {
			if lrPoolV[x] != nil {
				v := float64(dot32(cv, lrPoolV[x]))
				valid = append(valid, v)
				if v > 0 {
					pos = append(pos, v)
				}
			}
		}
		sort.Slice(valid, func(i, j int) bool { return valid[i] > valid[j] })
		sort.Slice(pos, func(i, j int) bool { return pos[i] > pos[j] })
		if len(valid) >= 1 {
			lrMax[k] = valid[0]
		} else {
			lrMax[k] = math.NaN()
		}
		for idx, v := range pos {
			lrPosSum[k] += v
			if idx < 2 {
				lrTop2[k] += v
			}
		}
	}
	emitPair(lrMax)
	emitPair(lrTop2)
	emitPair(lrPosSum)

	var lrVecs [][]float32
	var lrVecW []float32
	for x, w := range lrWords {
		if r := getCtx(w); r != nil {
			lrVecs = append(lrVecs, r)
			lrVecW = append(lrVecW, lrW[x])
		}
	}
	mMean := aggMean(lrVecs)
	mDecay := aggDecay(lrVecs, lrVecW)

	lrMean, lrDecay, lrNear := make([]float64, K), make([]float64, K), make([]float64, K)
	for k, c := range cands {
		cv := candVecs[k]
		if cv != nil && mMean != nil {
			lrMean[k] = float64(dot32(cv, mMean))
			lrDecay[k] = float64(dot32(cv, mDecay))
		} else {
			lrMean[k] = math.NaN()
			lrDecay[k] = math.NaN()
		}
		var nearVecs [][]float32
		for _, w := range nearLeft {
			if r := getCtx(w); r != nil {
				nearVecs = append(nearVecs, r)
			}
		}
		for _, w := range []string{c.next1, c.next2} {
			if w != "" {
				if r := getCtx(w); r != nil {
					nearVecs = append(nearVecs, r)
				}
			}
		}
		if cv != nil && len(nearVecs) > 0 {
			lrNear[k] = float64(dot32(cv, aggMean(nearVecs)))
		} else {
			lrNear[k] = math.NaN()
		}
	}
	emitPair(lrMean)
	emitPair(lrDecay)
	emitPair(lrNear)
}
