package main

// 右の文脈の特徴量:
//   rfar (案 c): 候補を選んだときに Mozc が選ぶ続きの文末までの内容語と、候補の共起 (PMI)。今の right は続きの 2 語だけ。
//   ralt (案 b): 候補の後ろに来る語を先読みのコストの小さい順に rightAlternatives 通り取り、それぞれ (と、その次の語) を
//               続きにしたときの語の 3-gram・文字の 4-gram・共起のうち一番よいもの。続きが Mozc の 1 通りだけだと、組で決まる
//               同音語 (高級課程 → 講究過程) を取り違えるため。

import (
	"math"
	"slices"
)

func (f *fctx) pmi(ci int, dfc, N float64, w string) (float64, float64) {
	st, own := f.st, f.own
	a := st.idOf(w)
	n := float64(st.pair(ci, a))
	dA := 0.0
	if a >= 0 {
		dA = float64(st.df[a])
		if own.active && own.df[a] {
			dA--
		}
		if own.active && ci >= 0 && ci != a && own.pairs[[2]int{min(ci, a), max(ci, a)}] {
			n--
		}
	}
	n, dA = max(n, 0), max(dA, 0)
	if n > 0 && dfc > 0 && dA > 0 {
		return math.Log(n * N / (dfc * dA)), n
	}
	return math.NaN(), n
}

// pairStats: 回数縮小 c=2.0 付き PPMI (sppmi) と平滑化フロア付き PMI (fpmi, hasW)。
// OOV または自己共起 (ci == a) は hasW=false, fpmi=NaN とし、sppmi は 0.0 を返す。
func (f *fctx) pairStats(ci int, dfc, N float64, w string) (sppmi, fpmi float64, hasW bool) {
	st, own := f.st, f.own
	a := st.idOf(w)
	n := float64(st.pair(ci, a))
	dA := 0.0
	if a >= 0 {
		dA = float64(st.df[a])
		if own.active && own.df[a] {
			dA--
		}
		if own.active && ci >= 0 && ci != a && own.pairs[[2]int{min(ci, a), max(ci, a)}] {
			n--
		}
	}
	n, dA = max(n, 0), max(dA, 0)
	if n > 0 && dfc > 0 && dA > 0 {
		p := math.Log(n * N / (dfc * dA))
		if p > 0 {
			sppmi = (n / (n + 2.0)) * p
		}
	}
	if dfc <= 0 || dA <= 0 || (ci >= 0 && ci == a) {
		return sppmi, math.NaN(), false
	}
	hasW = true
	E := dfc * dA / N
	if n > 0 && n > E {
		fpmi = (n / (n + 2.0)) * math.Log(n/E)
	} else if E > 0.5 {
		fpmi = min(0.0, max(-6.0, math.Log((n+0.5)/E)))
	} else {
		fpmi = 0.0
	}
	return sppmi, fpmi, hasW
}

// rightFeaturesPlan: rfar (11 列) と ralt (9 列 + vec あり時 3 列)。plan により不要ブロックをスキップ可能。
func rightFeaturesPlan(f *fctx, cands []Cand, cid []int, df []float64, N float64, d0 int, rctx [][]string, cv [][]float32, col func() []float64, skip func(int), plan *featPlan) {
	K := len(cands)
	st := f.st
	needRfar, needRalt := true, true
	if plan != nil {
		needRfar, needRalt = plan.needRfar, plan.needRalt
	}
	if !needRfar {
		skip(11)
	} else {
	// rfar: 続きの文末までの内容語 (近い方から maxContext 語まで、cooc.* + mozc.n_left の右鏡像 11 列)
	pmax, pmean, pmax2, npairs, lnmax, nwords := col(), col(), col(), col(), col(), col()
	for k := range cands {
		ws := rctx[k]
		if len(ws) == 0 {
			pmax[k], pmean[k], pmax2[k] = math.NaN(), math.NaN(), math.NaN()
			continue
		}
		ps := make([]float64, len(ws))
		ps2 := make([]float64, len(ws))
		var nmax float64
		cnt := 0.0
		for x, w := range ws {
			p, n := f.pmi(cid[k], df[k], N, w)
			ps[x] = p
			ps2[x] = math.NaN()
			if n >= 2 {
				ps2[x] = p
			}
			if n > 0 {
				cnt++
			}
			nmax = max(nmax, n)
		}
		pmax[k], pmean[k], pmax2[k] = nanMax(ps), nanMean(ps), nanMax(ps2)
		npairs[k] = cnt
		lnmax[k] = math.Log1p(nmax)
		nwords[k] = float64(len(ws))
	}
	dpmax, dpmean, dpmax2, dnpairs, dlnmax := col(), col(), col(), col(), col()
	for k := range cands {
		dpmax[k] = pmax[k] - pmax[d0]
		dpmean[k] = pmean[k] - pmean[d0]
		dpmax2[k] = pmax2[k] - pmax2[d0]
		dnpairs[k] = npairs[k] - npairs[d0]
		dlnmax[k] = lnmax[k] - lnmax[d0]
	}
	}
	if !needRalt {
		if st.vec != nil {
			skip(12)
		} else {
			skip(9)
		}
		return
	}
	// ralt: 後ろに来る語の上位 rightAlternatives 通り (別グループとして独立保持)
	needLp, needClp, needPmi, needCos := true, true, true, (st.vec != nil)
	if plan != nil {
		needLp = plan.needRaltLp
		needClp = plan.needRaltClp
		needPmi = plan.needRaltPmi
		needCos = st.vec != nil && plan.needRaltCos
	}
	ng := st.ng
	WN := ng.wordN
	var chain []int
	t := 0
	if needLp {
		chain = make([]int, 0, WN-1+len(f.leftWords)+len(f.prefix))
		for i := 0; i < WN-1; i++ {
			chain = append(chain, st.BOS)
		}
		for _, w := range f.leftWords {
			chain = append(chain, st.idOf(w))
		}
		for _, w := range f.prefix {
			chain = append(chain, st.idOf(w))
		}
		t = len(chain)
	}
	context := ""
	if needClp {
		context = f.left
		for _, w := range f.prefix {
			context += w
		}
	}
	lpMax, clpMax, apMax := col(), col(), col()
	dlp, dclp, dap := col(), col(), col()
	lpGain, clpGain, pmiGain := col(), col(), col()
	var acosMax, dacos, cosGain []float64
	if st.vec != nil {
		acosMax, dacos, cosGain = col(), col(), col()
	}
	for k, c := range cands {
		lpMax[k], clpMax[k], apMax[k] = math.NaN(), math.NaN(), math.NaN()
		lpGain[k], clpGain[k], pmiGain[k] = math.NaN(), math.NaN(), math.NaN()
		if st.vec != nil {
			acosMax[k], cosGain[k] = math.NaN(), math.NaN()
		}
		if len(c.alts) == 0 {
			continue
		}
		var texts []string
		if needClp {
			texts = make([]string, 1, 1+len(c.alts))
			texts[0] = c.surf + c.next1 + c.next2
		}
		var lps, aps, acos []float64
		for _, a := range c.alts {
			if needLp {
				n1 := st.idOf(a[0])
				n2, n2c := -2, -1
				if a[1] != "" {
					n2 = st.idOf(a[1])
					n2c = n2
				}
				seq := append(slices.Clone(chain), cid[k], n1, n2c)
				l1, _ := ng.wordLogp(seq[t+1-WN+1:t+1], n1, f.ngOwn)
				l2 := math.NaN()
				if n2 != -2 {
					l2, _ = ng.wordLogp(seq[t+2-WN+1:t+2], n2c, f.ngOwn)
				}
				lps = append(lps, nanMean([]float64{l1, l2}))
			}
			if needPmi {
				best := math.NaN()
				for _, w := range a {
					if w != "" && isContent(w) {
						p, _ := f.pmi(cid[k], df[k], N, w)
						best = nanMax([]float64{best, p})
					}
				}
				aps = append(aps, best)
			}
			if needCos {
				v := st.vec
				var av [][]float32
				hasW := false
				for _, w := range a {
					if w != "" {
						hasW = true
						if r := v.get(w); r != nil {
							av = append(av, r)
						}
					}
				}
				cs := math.NaN()
				if hasW && len(av) > 0 && cv[k] != nil {
					cs = float64(dot32(cv[k], meanUnit32(av, v.dim)))
				}
				acos = append(acos, cs)
			}
			if needClp {
				texts = append(texts, c.surf+a[0]+a[1])
			}
		}
		if needLp {
			lpMax[k] = nanMax(lps)
			lpGain[k] = lpMax[k] - lps[0]
		}
		if needClp {
			clp := ng.charLogp(context, texts, f.ngOwn)
			var cms []float64
			for _, x := range clp[1:] {
				cms = append(cms, meanOf(x))
			}
			clpMax[k] = nanMax(cms)
			clpGain[k] = clpMax[k] - meanOf(clp[0])
		}
		if needPmi {
			apMax[k] = nanMax(aps)
			pmiGain[k] = apMax[k] - aps[0]
		}
		if needCos {
			acosMax[k] = nanMax(acos)
			cosGain[k] = acosMax[k] - acos[0]
		}
	}
	for k := 0; k < K; k++ {
		dlp[k] = lpMax[k] - lpMax[d0]
		dclp[k] = clpMax[k] - clpMax[d0]
		dap[k] = apMax[k] - apMax[d0]
		if st.vec != nil {
			dacos[k] = acosMax[k] - acosMax[d0]
		}
	}
}
